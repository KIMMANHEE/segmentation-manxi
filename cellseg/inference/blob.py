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


def merge_instances(instances: list["DefectInstance"], gap_px: int = 0) -> list["DefectInstance"]:
    """겹치거나 gap_px 이내로 인접한 인스턴스를 하나로 병합.

    하나의 물리 결함이 ROI 경계(영역별 개별 검출)나 타일/임계값 경계에서 여러 조각으로
    쪼개져 Rect가 여러 개 보이는 것을 막는다. 병합 결과의 roi/클래스는 최대 면적 조각을
    따르고, bbox는 합집합, area는 합, score는 최대를 취한다. 구조 판정(structural)은
    병합하지 않는다.
    """
    if gap_px < 0 or len(instances) < 2:
        return instances
    idx = [i for i, it in enumerate(instances) if not it.structural]
    parent = {i: i for i in idx}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    def adjacent(a, b):
        ay0, ax0, ay1, ax1 = a.bbox
        by0, bx0, by1, bx1 = b.bbox
        dy = max(0, max(ay0, by0) - min(ay1, by1))
        dx = max(0, max(ax0, bx0) - min(ax1, bx1))
        return dy <= gap_px and dx <= gap_px

    for ii in range(len(idx)):
        for jj in range(ii + 1, len(idx)):
            a, b = idx[ii], idx[jj]
            if adjacent(instances[a], instances[b]):
                parent[find(a)] = find(b)

    groups: dict[int, list[int]] = {}
    for i in idx:
        groups.setdefault(find(i), []).append(i)

    out = [it for i, it in enumerate(instances) if it.structural]
    for members in groups.values():
        if len(members) == 1:
            out.append(instances[members[0]]); continue
        items = [instances[m] for m in members]
        lead = max(items, key=lambda it: it.area_px)   # 대표 = 최대 면적
        ys0 = min(it.bbox[0] for it in items); xs0 = min(it.bbox[1] for it in items)
        ys1 = max(it.bbox[2] for it in items); xs1 = max(it.bbox[3] for it in items)
        area = sum(it.area_px for it in items)
        h, w = ys1 - ys0, xs1 - xs0
        out.append(DefectInstance(
            roi=lead.roi, defect_class=lead.defect_class, class_index=lead.class_index,
            area_px=area, bbox=(ys0, xs0, ys1, xs1),
            centroid=((ys0 + ys1) / 2, (xs0 + xs1) / 2),
            score_mean=max(it.score_mean for it in items),
            score_max=max(it.score_max for it in items),
            elongation=max(h, w) / max(1, min(h, w)),
            extra={"merged_from": len(items)}))
    return out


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

    # 전역 foreground bbox를 한 번만 계산해 크롭한다. per-class 전체 캔버스 스캔을
    # 클래스 수만큼 반복하지 않도록 스캔을 여기서 한 번 상각(boolean 축소로
    # 좌표 materialize 회피). 국소·희소 결함(실제 운영)에선 크롭으로 CCL 영역이
    # 크게 줄고, 전역에 흩어진 경우엔 크롭이 거의 전체라 기존과 동등하다.
    fg = cls_map > 0
    rows = np.any(fg, axis=1)
    if not rows.any():
        return instances
    cols = np.any(fg, axis=0)
    gy0 = int(np.argmax(rows))
    gy1 = len(rows) - int(np.argmax(rows[::-1]))
    gx0 = int(np.argmax(cols))
    gx1 = len(cols) - int(np.argmax(cols[::-1]))
    sub_cls = cls_map[gy0:gy1, gx0:gx1]
    sub_score = score_map[gy0:gy1, gx0:gx1]

    for ci, name in enumerate(class_names, start=1):
        th = per_class_threshold.get(name, score_threshold)
        mask = (sub_cls == ci) & (sub_score >= th)
        if not mask.any():
            continue
        labeled, n = ndimage.label(mask)
        for i, sl in enumerate(ndimage.find_objects(labeled), start=1):
            if sl is None:
                continue
            comp = labeled[sl] == i
            ys, xs = np.where(comp)
            y0, x0 = gy0 + sl[0].start, gx0 + sl[1].start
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
