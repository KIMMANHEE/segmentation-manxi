"""공통 Trainer 추상화 (기획서 5.3, MDL-02).

데이터 공급·손실 조합·모니터링·체크포인트가 모델과 무관하게 동작한다.
신규 모델은 config의 `model.name`만 교체하면 된다.

- AMP(TRN-11): CUDA에서 FP16 autocast, 기울기 클리핑
- 체크포인트/재개(TRN-13): best(기준 지표 선택 가능) + last, resume
- Early stopping(TRN-14)
- 파인튜닝 모드(TRN-17): init_from 가중치 로드 + LR 저감
- 재현성(TRN-18): 시드 고정, config/git hash/환경 스냅샷은 ExperimentTracker가 기록
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from cellseg.models.base import BaseSegModel
from .experiment import ExperimentTracker
from .losses import LossCombiner


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainState:
    iteration: int = 0
    best_metric: float = -math.inf
    best_iteration: int = 0
    no_improve_evals: int = 0
    history: list[dict] = field(default_factory=list)


class Trainer:
    """단일 GPU/CPU 공통 학습 루프. DDP(TRN-15)는 Phase 2 확장점."""

    def __init__(
        self,
        model: BaseSegModel,
        cfg: dict,
        batch_fn: Callable[[], tuple[torch.Tensor, dict | torch.Tensor]],
        *,
        eval_fn: Callable[[BaseSegModel], dict] | None = None,
        tracker: ExperimentTracker | None = None,
        work_dir: str | Path = "./runs/default",
        device: str | None = None,
        class_weights=None,
        init_from: str | Path | None = None,
        finetune: bool = False,
    ):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.batch_fn = batch_fn
        self.eval_fn = eval_fn
        self.tracker = tracker
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.state = TrainState()

        tcfg = cfg.get("train", {})
        ocfg = cfg.get("optim", {})
        set_seed(int(tcfg.get("seed", 42)))

        if init_from:  # 파인튜닝 모드 (TRN-17)
            ckpt = torch.load(init_from, map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt.get("model", ckpt), strict=False)

        self.max_iters = int(tcfg.get("max_iters", 1000))
        self.eval_interval = int(tcfg.get("eval_interval", cfg.get("eval", {}).get("interval", 500)))
        self.ckpt_interval = int(tcfg.get("ckpt_interval", self.eval_interval))
        self.early_stop_patience = int(tcfg.get("early_stop_patience", 0))
        self.grad_clip = float(ocfg.get("grad_clip", 0.0))
        self.primary_metric = cfg.get("eval", {}).get("primary_metric", "loss_neg")
        self.use_amp = bool(tcfg.get("amp", True)) and self.device == "cuda"

        lr = float(ocfg.get("lr", 1e-3))
        if finetune:
            lr *= float(tcfg.get("finetune_lr_scale", 0.1))  # LR 저감 프리셋
        wd = float(ocfg.get("weight_decay", 1e-4))
        opt_name = str(ocfg.get("optimizer", "adamw")).lower()
        if opt_name == "sgd":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr,
                                             momentum=0.9, weight_decay=wd)
        else:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        self.base_lr = lr
        self.scheduler_type = str(ocfg.get("scheduler", "poly"))
        self.poly_power = float(ocfg.get("poly_power", 0.9))
        self.warmup_iters = int(ocfg.get("warmup_iters", 0))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        loss_fn = LossCombiner(cfg.get("loss", {}), class_weights=class_weights)
        self.model.attach_loss(loss_fn)

    # --- 스케줄 ---
    def _lr_at(self, it: int) -> float:
        if self.warmup_iters and it < self.warmup_iters:
            return self.base_lr * (it + 1) / self.warmup_iters
        t = (it - self.warmup_iters) / max(1, self.max_iters - self.warmup_iters)
        if self.scheduler_type == "cosine":
            return self.base_lr * 0.5 * (1 + math.cos(math.pi * t))
        if self.scheduler_type == "step":
            return self.base_lr * (0.1 ** int(t * 3))
        return self.base_lr * (1 - t) ** self.poly_power  # poly

    # --- 체크포인트 (TRN-13) ---
    def save_checkpoint(self, tag: str) -> Path:
        path = self.work_dir / f"ckpt_{tag}.pt"
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "iteration": self.state.iteration,
            "best_metric": self.state.best_metric,
            "model_name": getattr(self.model, "registry_name", "unknown"),
        }, path)
        return path

    def resume(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.state.iteration = ckpt["iteration"]
        self.state.best_metric = ckpt.get("best_metric", -math.inf)

    # --- 평가 ---
    def _evaluate(self) -> dict:
        self.model.eval()
        metrics = self.eval_fn(self.model) if self.eval_fn else {}
        self.model.train()
        return metrics

    def _primary_value(self, metrics: dict, train_loss: float) -> float:
        if self.primary_metric in metrics:
            return float(metrics[self.primary_metric])
        return -train_loss  # 평가 지표 없으면 손실 감소를 기준으로

    # --- 학습 루프 ---
    def train(self) -> TrainState:
        self.model.train()
        loss_window: list[float] = []
        while self.state.iteration < self.max_iters:
            it = self.state.iteration
            for group in self.optimizer.param_groups:
                group["lr"] = self._lr_at(it)

            images, targets = self.batch_fn()
            images = images.to(self.device)
            if isinstance(targets, dict):
                targets = {k: v.to(self.device) for k, v in targets.items()}
            elif targets is not None:  # None = 비지도 학습 (예: M3 anomaly)
                targets = targets.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(images)
                losses = self.model.get_loss(outputs, targets)
                total = losses["total"]
            self.scaler.scale(total).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            loss_window.append(float(total.detach()))
            if len(loss_window) > 50:
                loss_window.pop(0)
            self.state.iteration += 1
            it = self.state.iteration

            if it % self.eval_interval == 0 or it == self.max_iters:
                avg_loss = sum(loss_window) / len(loss_window)
                metrics = self._evaluate()
                record = {"loss": avg_loss, "lr": self._lr_at(it), **metrics}
                self.state.history.append({"iteration": it, **record})
                if self.tracker:
                    self.tracker.log_metrics(it, record)

                primary = self._primary_value(metrics, avg_loss)
                if primary > self.state.best_metric:
                    self.state.best_metric = primary
                    self.state.best_iteration = it
                    self.state.no_improve_evals = 0
                    self.save_checkpoint("best")
                else:
                    self.state.no_improve_evals += 1
                if (self.early_stop_patience
                        and self.state.no_improve_evals >= self.early_stop_patience):
                    break  # Early stopping (TRN-14)

            if it % self.ckpt_interval == 0:
                self.save_checkpoint("last")

        self.save_checkpoint("last")
        return self.state
