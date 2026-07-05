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
        # find_objects로 컴포넌트별 bbox slice를 한 번에 얻어, 전체 캔버스 대신
        # 각 결함의 작은 bbox 안에서만 측정한다(대형 16K 캔버스에서 핵심 최적화).
        slices = ndimage.find_objects(labeled)
        prob_c = prob_map[ci]
        for i, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sub = labeled[sl] == i
            ys, xs = np.where(sub)
            y0, x0 = sl[0].start, sl[1].start
            scores = prob_c[sl][sub]
            h = int(ys.max() - ys.min() + 1)
            w = int(xs.max() - xs.min() + 1)
            instances.append(DefectInstance(
                roi=roi,
                defect_class=name,
                class_index=ci,
                area_px=int(sub.sum()),
                bbox=(int(ys.min()) + y0 + oy, int(xs.min()) + x0 + ox,
                      int(ys.max()) + 1 + y0 + oy, int(xs.max()) + 1 + x0 + ox),
                centroid=(float(ys.mean()) + y0 + oy, float(xs.mean()) + x0 + ox),
                score_mean=float(scores.mean()),
                score_max=float(scores.max()),
                elongation=max(h, w) / max(1, min(h, w)),
            ))
    return instances
