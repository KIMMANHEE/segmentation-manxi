"""M1: ROI Parser (Stage 1) — 기획서 5.1.

원본 1/4~1/8 축소 이미지를 입력으로 ROI 4클래스(background/electrode/
insulation/tab)를 분할한다. Fast-SCNN 계열 경량 encoder-decoder 구조로,
속도가 최우선이며 픽셀 정밀도는 Stage 2가 담당한다.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MODEL_REGISTRY, BaseSegModel


def _conv_bn_relu(in_ch: int, out_ch: int, k: int = 3, s: int = 1, d: int = 1) -> nn.Sequential:
    p = d * (k - 1) // 2
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, s, p, dilation=d, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class _DSConv(nn.Sequential):
    """depthwise-separable conv (Fast-SCNN 스타일)."""

    def __init__(self, in_ch: int, out_ch: int, s: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, in_ch, 3, s, 1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


@MODEL_REGISTRY.register("roi_parser_fastscnn")
class RoiParserFastSCNN(BaseSegModel):
    """경량 ROI 파서. 입력 (B,1,H,W) → logits (B,num_classes,H,W)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 4, width: int = 24):
        super().__init__()
        self.in_channels = in_channels
        w = width
        # learning-to-downsample: 1/8까지 축소
        self.down = nn.Sequential(
            _conv_bn_relu(in_channels, w, 3, 2),
            _DSConv(w, w * 2, 2),
            _DSConv(w * 2, w * 2, 2),
        )
        # global feature extractor (dilated, 해상도 유지)
        self.features = nn.Sequential(
            _DSConv(w * 2, w * 4, 1),
            _conv_bn_relu(w * 4, w * 4, 3, 1, d=2),
            _conv_bn_relu(w * 4, w * 4, 3, 1, d=4),
        )
        self.classifier = nn.Conv2d(w * 4, num_classes, 1)

    def forward(self, x: torch.Tensor) -> dict:
        size = x.shape[-2:]
        f = self.down(x)
        f = self.features(f)
        logits = self.classifier(f)
        logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        return {"logits": logits}
