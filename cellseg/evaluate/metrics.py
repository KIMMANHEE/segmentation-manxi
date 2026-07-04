"""평가 지표 (기획서 8.1).

주 지표: 크기 구간별(2–10/10–100/100–1000px) 인스턴스 recall, 이미지당 FA 수,
클래스 혼동(인스턴스 단위). 보조: 픽셀 IoU. 속도 지표는 LatencyProfiler가 담당.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from cellseg.config.schema import ClassSchema
from .matching import gt_instances_from_label, match_instances


def pixel_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, num_classes: int) -> dict[int, float]:
    """클래스별 픽셀 IoU (보조 지표)."""
    out = {}
    for c in range(1, num_classes):
        p, g = pred_mask == c, gt_mask == c
        union = (p | g).sum()
        if union == 0:
            continue
        out[c] = float((p & g).sum() / union)
    return out


def evaluate_image(
    gt_label: np.ndarray,          # (H,W) 결함 클래스 인덱스 맵
    pred_instances: list,           # DefectInstance 목록 (전역 좌표)
    schema: ClassSchema,
    roi: str,
    iou_threshold: float = 0.1,
    offset: tuple[int, int] = (0, 0),
) -> dict:
    """이미지 1장 평가: 크기구간별 TP/FN, FP 수, 혼동 pair.

    gt_label 좌표계가 crop이면 offset으로 pred 전역 좌표와 맞춘다.
    """
    gts, _ = gt_instances_from_label(gt_label)
    if offset != (0, 0):
        oy, ox = offset
        for g in gts:
            g.bbox = (g.bbox[0] + oy, g.bbox[1] + ox, g.bbox[2] + oy, g.bbox[3] + ox)
            g.centroid = (g.centroid[0] + oy, g.centroid[1] + ox)
    preds = [p for p in pred_instances if p.roi == roi]
    m = match_instances(gts, preds, iou_threshold=iou_threshold)

    per_bin = defaultdict(lambda: {"tp": 0, "fn": 0})
    for gi, _pi in m.tp:
        b = schema.size_bin_of(gts[gi].area)
        if b:
            per_bin[b]["tp"] += 1
    for gi in m.fn:
        b = schema.size_bin_of(gts[gi].area)
        if b:
            per_bin[b]["fn"] += 1

    confusion = [(schema.defect_name(roi, g), schema.defect_name(roi, p) if p <= len(schema.defect_classes[roi]) else "?")
                 for g, p in m.class_pairs]
    return {
        "roi": roi,
        "num_gt": len(gts),
        "tp": len(m.tp),
        "fn": len(m.fn),
        "fp": len(m.fp),
        "per_bin": {k: dict(v) for k, v in per_bin.items()},
        "confusion_pairs": confusion,
    }


def aggregate_metrics(per_image: list[dict], schema: ClassSchema) -> dict:
    """이미지별 평가를 집계해 KPI 형태로 요약한다."""
    bins = {b.name: {"tp": 0, "fn": 0} for b in schema.size_bins}
    tp = fn = fp = 0
    correct_class = 0
    for r in per_image:
        tp += r["tp"]; fn += r["fn"]; fp += r["fp"]
        for name, v in r["per_bin"].items():
            bins[name]["tp"] += v.get("tp", 0)
            bins[name]["fn"] += v.get("fn", 0)
        correct_class += sum(1 for g, p in r["confusion_pairs"] if g == p)

    def recall(t, f):
        return t / (t + f) if (t + f) else None

    n_images = max(1, len({id(r) for r in per_image}))
    out = {
        "instance_recall": recall(tp, fn),
        "fa_per_image": fp / n_images,
        "class_accuracy": correct_class / tp if tp else None,
        "num_images": len(per_image),
        "totals": {"tp": tp, "fn": fn, "fp": fp},
    }
    for name, v in bins.items():
        key = "recall_" + name.replace("-", "_").replace("px", "px")
        out[key] = recall(v["tp"], v["fn"])
    # trainer의 primary metric 명칭과 일치시키는 별칭
    if "recall_2_10px" in out:
        out["recall_2-10px"] = out["recall_2_10px"]
    return out
