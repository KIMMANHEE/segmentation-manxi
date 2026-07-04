"""M2: Defect Segmenter (Stage 2) — 기획서 5.1 설계 지침 구현.

2px 결함 보존을 위해:
  - 첫 블록 stride=1 유지 (스템에서 해상도 손실 없음)
  - 전체 다운샘플 ≤ 1/8
  - skip connection으로 1/1 해상도 복원
  - 채널 수를 줄여 속도 확보, 깊이 대신 dilated conv로 수용영역 확보
ROI별 결함 클래스 수가 다르므로 head를 electrode/insulation/tab으로 분리하고
backbone을 공유한다.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MODEL_REGISTRY, BaseSegModel


class _Block(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1):
        p = dilation
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, 1, p, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, p, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


@MODEL_REGISTRY.register("unet_slim_d8")
class UNetSlimD8(BaseSegModel):
    """얕은 U-Net 변형: stride-1 스템 + 1/8 최대 다운샘플 + dilated bottleneck.

    forward(x) -> {"logits": {roi: (B,C_roi,H,W)}}  — ROI별 멀티헤드 (9.3)
    """

    def __init__(self, in_channels: int = 1,
                 heads: dict[str, int] | None = None, width: int = 32):
        super().__init__()
        self.in_channels = in_channels
        heads = heads or {"electrode": 9, "insulation": 4, "tab": 4}
        w = width
        self.stem = _Block(in_channels, w)                 # 1/1, stride=1 유지
        self.enc1 = _Block(w, w * 2)                       # 1/2
        self.enc2 = _Block(w * 2, w * 4)                   # 1/4
        self.enc3 = _Block(w * 4, w * 4, dilation=2)       # 1/8 + dilation
        self.bottleneck = _Block(w * 4, w * 4, dilation=4) # 1/8, 수용영역 확장
        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.Conv2d(w * 4 + w * 4, w * 4, 1)
        self.dec2 = _Block(w * 4 + w * 4, w * 2)
        self.dec1 = _Block(w * 2 + w * 2, w)
        self.dec0 = _Block(w + w, w)                       # 1/1 복원
        self.heads = nn.ModuleDict({roi: nn.Conv2d(w, c, 1) for roi, c in heads.items()})

    def forward(self, x: torch.Tensor) -> dict:
        s0 = self.stem(x)                    # 1/1
        s1 = self.enc1(self.pool(s0))        # 1/2
        s2 = self.enc2(self.pool(s1))        # 1/4
        s3 = self.enc3(self.pool(s2))        # 1/8
        b = self.bottleneck(s3)              # 1/8

        d3 = self.up3(torch.cat([b, s3], 1))
        d2 = self.dec2(torch.cat([_up(d3, s2), s2], 1))
        d1 = self.dec1(torch.cat([_up(d2, s1), s1], 1))
        d0 = self.dec0(torch.cat([_up(d1, s0), s0], 1))
        return {"logits": {roi: head(d0) for roi, head in self.heads.items()}}

    def expand_head(self, roi: str, new_num_classes: int) -> None:
        """신규 결함 클래스 추가 시 head 출력 채널 확장, 기존 가중치 warm-start (MDL-08)."""
        old = self.heads[roi]
        if new_num_classes <= old.out_channels:
            raise ValueError("확장 채널 수는 기존보다 커야 합니다")
        new = nn.Conv2d(old.in_channels, new_num_classes, 1)
        with torch.no_grad():
            new.weight[: old.out_channels] = old.weight
            new.bias[: old.out_channels] = old.bias
        self.heads[roi] = new


def _up(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
