"""인스턴스 매칭 (기획서 8.1).

예측 blob과 GT blob의 IoU ≥ 0.1 **또는** 중심점 포함 — 미세 결함은 IoU가
무의미하므로 완화 기준을 병용한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class GTInstance:
    class_index: int
    area: int
    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]
    mask_id: int  # 라벨맵 내 컴포넌트 ID


@dataclass
class MatchResult:
    tp: list[tuple[int, int]] = field(default_factory=list)  # (gt_idx, pred_idx)
    fn: list[int] = field(default_factory=list)              # 미검 GT 인덱스
    fp: list[int] = field(default_factory=list)              # 과검 pred 인덱스
    class_pairs: list[tuple[int, int]] = field(default_factory=list)  # 혼동 (gt_cls, pred_cls)


def gt_instances_from_label(label: np.ndarray) -> tuple[list[GTInstance], np.ndarray]:
    """클래스 라벨맵 → GT 인스턴스 목록 + 인스턴스 ID 맵."""
    instances: list[GTInstance] = []
    id_map = np.zeros(label.shape, dtype=np.int32)
    next_id = 1
    for cls in np.unique(label):
        if cls == 0:
            continue
        labeled, n = ndimage.label(label == cls)
        for i in range(1, n + 1):
            comp = labeled == i
            ys, xs = np.where(comp)
            id_map[comp] = next_id
            instances.append(GTInstance(
                class_index=int(cls), area=int(comp.sum()),
                bbox=(int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1),
                centroid=(float(ys.mean()), float(xs.mean())),
                mask_id=next_id))
            next_id += 1
    return instances, id_map


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    y0, x0 = max(a[0], b[0]), max(a[1], b[1])
    y1, x1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y1 - y0) * max(0, x1 - x0)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def match_instances(
    gt: list[GTInstance],
    preds: list,  # DefectInstance 목록 (bbox/centroid 필드 필요)
    iou_threshold: float = 0.1,
    class_agnostic: bool = True,
) -> MatchResult:
    """8.1 기준 매칭: bbox IoU ≥ th 또는 pred 중심점이 GT bbox 내부(또는 그 역).

    class_agnostic=True면 검출 여부(recall) 판단에 클래스 불일치를 허용하고,
    혼동 행렬용 class_pairs에 (gt_cls, pred_cls)를 기록한다.
    """
    result = MatchResult()
    used_pred: set[int] = set()
    for gi, g in enumerate(gt):
        best, best_iou = -1, -1.0
        for pi, p in enumerate(preds):
            if pi in used_pred:
                continue
            if not class_agnostic and p.class_index != g.class_index:
                continue
            iou = _bbox_iou(g.bbox, p.bbox)
            center_in = (g.bbox[0] <= p.centroid[0] < g.bbox[2]
                         and g.bbox[1] <= p.centroid[1] < g.bbox[3])
            gt_center_in = (p.bbox[0] <= g.centroid[0] < p.bbox[2]
                            and p.bbox[1] <= g.centroid[1] < p.bbox[3])
            if iou >= iou_threshold or center_in or gt_center_in:
                score = max(iou, 0.0) + (0.5 if center_in or gt_center_in else 0.0)
                if score > best_iou:
                    best, best_iou = pi, score
        if best >= 0:
            used_pred.add(best)
            result.tp.append((gi, best))
            result.class_pairs.append((g.class_index, preds[best].class_index))
        else:
            result.fn.append(gi)
    result.fp = [pi for pi in range(len(preds)) if pi not in used_pred]
    return result
