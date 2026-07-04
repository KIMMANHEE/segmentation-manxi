"""Blob 분석 (기획서 6.1 [Blob 분석]).

클래스별 확률맵 → threshold → connected component → 인스턴스별
{클래스, 면적, bbox, 중심, 평균/최대 score, 형상 특징(세장비)} 추출.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from scipy import ndimage


@dataclass
class DefectInstance:
    roi: str
    defect_class: str
    class_index: int
    area_px: int
    bbox: tuple[int, int, int, int]      # (y0, x0, y1, x1) 전역 좌표
    centroid: tuple[float, float]
    score_mean: float
    score_max: float
    elongation: float                     # 세장비 (bbox 장변/단변)
    structural: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def extract_instances(
    prob_map: np.ndarray,        # (C, H, W) — 채널 0은 background
    roi: str,
    class_names: list[str],      # 채널 1..C-1의 클래스명
    score_threshold: float = 0.5,
    per_class_threshold: dict[str, float] | None = None,
    offset: tuple[int, int] = (0, 0),
) -> list[DefectInstance]:
    """확률맵에서 결함 인스턴스 목록 추출. offset은 전역 좌표 변환용."""
    per_class_threshold = per_class_threshold or {}
    oy, ox = offset
    instances: list[DefectInstance] = []
    for ci, name in enumerate(class_names, start=1):
        th = per_class_threshold.get(name, score_threshold)
        mask = prob_map[ci] >= th
        if not mask.any():
            continue
        labeled, n = ndimage.label(mask)
        for i in range(1, n + 1):
            comp = labeled == i
            ys, xs = np.where(comp)
            scores = prob_map[ci][comp]
            h = int(ys.max() - ys.min() + 1)
            w = int(xs.max() - xs.min() + 1)
            instances.append(DefectInstance(
                roi=roi,
                defect_class=name,
                class_index=ci,
                area_px=int(comp.sum()),
                bbox=(int(ys.min()) + oy, int(xs.min()) + ox,
                      int(ys.max()) + 1 + oy, int(xs.max()) + 1 + ox),
                centroid=(float(ys.mean()) + oy, float(xs.mean()) + ox),
                score_mean=float(scores.mean()),
                score_max=float(scores.max()),
                elongation=max(h, w) / max(1, min(h, w)),
            ))
    return instances
