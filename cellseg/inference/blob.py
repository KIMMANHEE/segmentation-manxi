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


def extract_instances_from_labelmap(
    cls_map: np.ndarray,          # (H, W) uint8 — argmax 클래스 인덱스 (0=background)
    score_map: np.ndarray,        # (H, W) float32 — 승자 클래스 확률
    roi: str,
    class_names: list[str],       # 인덱스 1..C-1의 클래스명
    score_threshold: float = 0.5,
    per_class_threshold: dict[str, float] | None = None,
    offset: tuple[int, int] = (0, 0),
) -> list[DefectInstance]:
    """argmax 클래스맵 + score맵에서 결함 인스턴스 추출 (GPU 후처리 압축 경로).

    GPU에서 softmax+argmax를 수행해 채널 수만큼의 확률맵 대신 (cls, score) 2장만
    CPU로 전송하는 실시간 경로에서 사용한다(기획서 6.1 GPU 후처리 취지).
    각 픽셀은 argmax 클래스 하나에 배타 할당되므로 클래스 간 중복 계수가 없다.
    """
    per_class_threshold = per_class_threshold or {}
    oy, ox = offset
    instances: list[DefectInstance] = []
    for ci, name in enumerate(class_names, start=1):
        th = per_class_threshold.get(name, score_threshold)
        mask = (cls_map == ci) & (score_map >= th)
        fy, fx = np.where(mask)
        if fy.size == 0:
            continue
        # 결함 foreground의 bbox로 크롭한 뒤 CCL — 희소 결함에서 전체 캔버스
        # 스캔을 피해 대형 16K 이미지의 후처리 비용을 크게 줄인다.
        ry0, ry1 = int(fy.min()), int(fy.max()) + 1
        rx0, rx1 = int(fx.min()), int(fx.max()) + 1
        sub_mask = mask[ry0:ry1, rx0:rx1]
        sub_score = score_map[ry0:ry1, rx0:rx1]
        labeled, n = ndimage.label(sub_mask)
        for i, sl in enumerate(ndimage.find_objects(labeled), start=1):
            if sl is None:
                continue
            comp = labeled[sl] == i
            ys, xs = np.where(comp)
            y0, x0 = ry0 + sl[0].start, rx0 + sl[1].start
            scores = sub_score[sl][comp]
            h = int(ys.max() - ys.min() + 1)
            w = int(xs.max() - xs.min() + 1)
            instances.append(DefectInstance(
                roi=roi, defect_class=name, class_index=ci,
                area_px=int(comp.sum()),
                bbox=(int(ys.min()) + y0 + oy, int(xs.min()) + x0 + ox,
                      int(ys.max()) + 1 + y0 + oy, int(xs.max()) + 1 + x0 + ox),
                centroid=(float(ys.mean()) + y0 + oy, float(xs.mean()) + x0 + ox),
                score_mean=float(scores.mean()),
                score_max=float(scores.max()),
                elongation=max(h, w) / max(1, min(h, w)),
            ))
    return instances
