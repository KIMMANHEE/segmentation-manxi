"""M3: Anomaly Detector — 미지/희귀 결함 보완 채널 (기획서 5.1, MDL-10a).

EfficientAD 계열의 student-teacher 구도를 경량화한 구현:
- teacher: 고정(무작위 초기화 후 동결) 특징 추출기 — 정상 데이터로 student가
  teacher 특징을 회귀하도록 학습하면, 학습 분포 밖(미지 결함)에서 두 네트워크의
  특징 불일치가 커진다.
- anomaly map = 채널 평균 제곱 오차 (입력 해상도로 업샘플)

M2와 동일 타일 입력을 쓰며, 출력 anomaly map은 룰 엔진의 추가 입력으로
융합되어 미지 결함을 '재검' 등급으로 안전망 처리한다(설계 원칙: 미검 방지).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MODEL_REGISTRY, BaseSegModel


def _feature_net(in_ch: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, width, 3, 1, 1), nn.ReLU(inplace=True),
        nn.Conv2d(width, width, 3, 2, 1), nn.ReLU(inplace=True),   # 1/2
        nn.Conv2d(width, width * 2, 3, 2, 1), nn.ReLU(inplace=True),  # 1/4
        nn.Conv2d(width * 2, width * 2, 3, 1, 1),
    )


@MODEL_REGISTRY.register("anomaly_st")
class AnomalyST(BaseSegModel):
    """student-teacher anomaly detector.

    forward(x) -> {"logits": anomaly map (B,1,H,W), "aux": {...}}
    get_loss: 정상 crop에 대한 student-teacher 특징 회귀 (targets 불필요)
    """

    def __init__(self, in_channels: int = 1, width: int = 24):
        super().__init__()
        self.in_channels = in_channels
        self.teacher = _feature_net(in_channels, width)
        self.student = _feature_net(in_channels, width)
        for p in self.teacher.parameters():  # teacher 동결
            p.requires_grad_(False)

    def _feats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            t = self.teacher(x)
        s = self.student(x)
        return t, s

    def forward(self, x: torch.Tensor) -> dict:
        t, s = self._feats(x)
        amap = (t - s).pow(2).mean(dim=1, keepdim=True)  # (B,1,h,w)
        amap = F.interpolate(amap, size=x.shape[-2:], mode="bilinear",
                             align_corners=False)
        return {"logits": amap, "aux": {"teacher": t, "student": s}}

    def get_loss(self, outputs: dict, targets=None) -> dict:
        """정상 데이터 회귀 손실 — 라벨 불필요 (양품만으로 학습)."""
        t = outputs["aux"]["teacher"]
        s = outputs["aux"]["student"]
        loss = (t - s).pow(2).mean()
        return {"total": loss, "st_mse": loss}

    @torch.no_grad()
    def calibrate(self, normal_batches: list[torch.Tensor],
                  quantile: float = 0.999, margin: float = 2.0) -> float:
        """양품 배치들로 anomaly score 임계값 산정 (운영점).

        margin: 캘리브레이션 셋에 없는 양품 변동(조명/lot 차이)에 대한 안전
        계수. 최종 임계값 = 분위수 × margin. 운영점은 threshold 스윕(BAT-03)과
        Golden Set으로 확정한다.
        """
        scores = []
        for x in normal_batches:
            amap = self(x)["logits"]
            scores.append(amap.flatten())
        all_scores = torch.cat(scores)
        return float(torch.quantile(all_scores, quantile)) * margin
