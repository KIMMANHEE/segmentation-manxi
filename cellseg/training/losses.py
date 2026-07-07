"""손실 함수 조합기 (기획서 5.3 TRN-10).

CE(클래스 가중) + Dice/Tversky(소결함 불균형 대응) + Boundary loss(경계 정밀도)
가중 합성. OHEM(top-k 픽셀) 옵션. 항목·가중치는 config(loss.*)로 선택한다.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def tversky_loss(logits: torch.Tensor, target: torch.Tensor,
                 alpha: float = 0.5, beta: float = 0.5, eps: float = 1e-6,
                 ignore_index: int = -100) -> torch.Tensor:
    """멀티클래스 Tversky. alpha=beta=0.5 이면 Dice와 동일.

    beta를 키우면 FN에 더 큰 벌점 → 미세결함 미검 억제. ignore_index 픽셀은 제외.
    """
    num_classes = logits.shape[1]
    prob = logits.softmax(dim=1)
    valid = (target != ignore_index)
    t = torch.where(valid, target, torch.zeros_like(target))
    onehot = F.one_hot(t.clamp(min=0), num_classes).permute(0, 3, 1, 2).float()
    vmask = valid.unsqueeze(1).float()
    onehot = onehot * vmask
    prob = prob * vmask               # 무시 픽셀은 tp/fp/fn 모두 0 기여
    dims = (0, 2, 3)
    tp = (prob * onehot).sum(dims)
    fp = (prob * (1 - onehot)).sum(dims)
    fn = ((1 - prob) * onehot).sum(dims)
    tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return (1 - tversky[1:]).mean()  # background 제외 평균


def boundary_loss(logits: torch.Tensor, target: torch.Tensor,
                  ignore_index: int = -100) -> torch.Tensor:
    """경계 가중 CE 근사: GT 경계 픽셀(모폴로지 그래디언트)에 CE를 추가 부과."""
    valid = (target != ignore_index)
    fg = ((target > 0) & valid).float().unsqueeze(1)
    kernel = torch.ones(1, 1, 3, 3, device=target.device)
    dil = (F.conv2d(fg, kernel, padding=1) > 0).float()
    ero = (F.conv2d(1 - fg, kernel, padding=1) == 0).float()
    edge = (dil - ero).clamp(0, 1).squeeze(1) * valid.float()  # 무시 픽셀 제외
    if edge.sum() < 1:
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits, target, reduction="none", ignore_index=ignore_index)
    return (ce * edge).sum() / edge.sum()


class LossCombiner(nn.Module):
    """config 기반 손실 조합. 멀티헤드 출력({roi: logits})도 지원한다."""

    def __init__(self, cfg: dict, class_weights: dict[str, torch.Tensor] | torch.Tensor | None = None):
        super().__init__()
        self.ce_weight = float(cfg.get("ce_weight", 1.0))
        self.dice_weight = float(cfg.get("dice_weight", 1.0))
        self.boundary_weight = float(cfg.get("boundary_weight", 0.0))
        self.alpha = float(cfg.get("tversky_alpha", 0.5))
        self.beta = float(cfg.get("tversky_beta", 0.5))
        self.ohem_topk = float(cfg.get("ohem_topk", 0.0))
        self.ignore_index = int(cfg.get("ignore_index", -100))
        self.class_weights = class_weights

    @staticmethod
    def auto_class_weights(pixel_counts: torch.Tensor, clip: float = 10.0) -> torch.Tensor:
        """빈도 역수(클립) 클래스 가중 (loss.class_weights: auto)."""
        freq = pixel_counts.float() / pixel_counts.sum().clamp(min=1)
        w = 1.0 / freq.clamp(min=1e-6)
        w = (w / w.min().clamp(min=1e-6)).clamp(max=clip)
        return w

    def _ce(self, logits: torch.Tensor, target: torch.Tensor,
            weight: torch.Tensor | None) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=weight, reduction="none",
                             ignore_index=self.ignore_index)  # 무시 픽셀 loss=0
        valid = (target != self.ignore_index)
        if self.ohem_topk > 0:  # OHEM: 손실 상위 k% 픽셀만 학습(무시 픽셀은 0이라 제외됨)
            k = max(1, int(valid.sum().item() * self.ohem_topk))
            flat = ce.flatten()
            ce, _ = flat.topk(min(k, flat.numel()))
            return ce.mean()
        return ce.sum() / valid.sum().clamp(min=1)

    def _single(self, logits: torch.Tensor, target: torch.Tensor,
                weight: torch.Tensor | None) -> dict[str, torch.Tensor]:
        out = {"ce": self._ce(logits, target, weight) * self.ce_weight}
        if self.dice_weight > 0:
            out["dice"] = tversky_loss(logits, target, self.alpha, self.beta,
                                       ignore_index=self.ignore_index) * self.dice_weight
        if self.boundary_weight > 0:
            out["boundary"] = boundary_loss(logits, target,
                                            ignore_index=self.ignore_index) * self.boundary_weight
        out["total"] = sum(out.values())
        return out

    def forward(self, outputs: dict, targets) -> dict[str, torch.Tensor]:
        logits = outputs["logits"]
        if isinstance(logits, dict):
            # 멀티헤드: targets = {roi: (B,H,W)} — 배치에 존재하는 ROI만 손실 계산
            terms: dict[str, torch.Tensor] = {}
            total = None
            for roi, lg in logits.items():
                if roi not in targets:
                    continue
                w = self.class_weights.get(roi) if isinstance(self.class_weights, dict) else None
                if w is not None:
                    w = w.to(lg.device)
                sub = self._single(lg, targets[roi], w)
                for k, v in sub.items():
                    if k != "total":
                        terms[f"{roi}/{k}"] = v
                total = sub["total"] if total is None else total + sub["total"]
            if total is None:
                raise ValueError("targets에 해당하는 head가 없습니다")
            terms["total"] = total
            return terms
        w = self.class_weights.to(logits.device) if isinstance(self.class_weights, torch.Tensor) else None
        return self._single(logits, targets, w)
