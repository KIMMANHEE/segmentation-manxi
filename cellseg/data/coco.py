"""COCO ↔ 마스크 PNG 상호 변환 (기획서 DST-06).

외부 라벨 외주 대응: 내부 라벨(ROI별 클래스 인덱스 맵)을 COCO instance
segmentation JSON으로 내보내고, COCO를 내부 마스크로 들여온다.
세그멘테이션은 폴리곤 대신 RLE-free 좌표 폴리곤(컨투어 근사) 또는
bbox+마스크 픽셀 인덱스 방식 중 폴리곤을 사용한다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from cellseg.config.schema import ClassSchema


def _component_polygon(comp: np.ndarray) -> list[float]:
    """컴포넌트 마스크 → 단순 폴리곤 (bbox 기반 근사 + 경계 추적 간이판).

    미세결함(수 px)은 폴리곤 근사가 무의미하므로 bbox 사각형 폴리곤을 쓴다.
    """
    ys, xs = np.where(comp)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return [float(x0), float(y0), float(x1), float(y0),
            float(x1), float(y1), float(x0), float(y1)]


def export_coco(
    items: list[tuple[str, tuple[int, int], dict[str, np.ndarray]]],
    schema: ClassSchema,
    out_path: str | Path,
) -> dict:
    """items: [(image_id, (H,W), {roi: 결함 클래스 맵})] → COCO JSON.

    카테고리 ID는 (roi, class) 쌍을 평탄화해 부여하고 name은 "roi/class".
    """
    categories = []
    cat_id_of: dict[tuple[str, str], int] = {}
    next_cat = 1
    for roi, classes in schema.defect_classes.items():
        for name in classes:
            categories.append({"id": next_cat, "name": f"{roi}/{name}",
                               "supercategory": roi})
            cat_id_of[(roi, name)] = next_cat
            next_cat += 1

    images, annotations = [], []
    next_ann = 1
    for idx, (image_id, (h, w), labels) in enumerate(items, start=1):
        images.append({"id": idx, "file_name": f"{image_id}.png",
                       "width": w, "height": h})
        for roi, label in labels.items():
            for cls in np.unique(label):
                if cls == 0:
                    continue
                name = schema.defect_name(roi, int(cls))
                labeled, n = ndimage.label(label == cls)
                for i in range(1, n + 1):
                    comp = labeled == i
                    ys, xs = np.where(comp)
                    bbox = [float(xs.min()), float(ys.min()),
                            float(xs.max() - xs.min() + 1),
                            float(ys.max() - ys.min() + 1)]
                    annotations.append({
                        "id": next_ann, "image_id": idx,
                        "category_id": cat_id_of[(roi, name)],
                        "bbox": bbox, "area": float(comp.sum()),
                        "segmentation": [_component_polygon(comp)],
                        "iscrowd": 0,
                    })
                    next_ann += 1

    coco = {"images": images, "annotations": annotations,
            "categories": categories,
            "info": {"description": "CellSeg Inspector export (DST-06)"}}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    return coco


def import_coco(coco_path: str | Path, schema: ClassSchema,
                ) -> dict[str, dict[str, np.ndarray]]:
    """COCO JSON → {image_id: {roi: 결함 클래스 맵}}.

    카테고리 name 규약 "roi/class"를 역파싱한다. 폴리곤은 채운 사각형
    (bbox 폴리곤 근사)으로 래스터화한다.
    """
    raw = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in raw["categories"]}
    img_meta = {im["id"]: im for im in raw["images"]}

    out: dict[str, dict[str, np.ndarray]] = {}
    for ann in raw["annotations"]:
        im = img_meta[ann["image_id"]]
        image_id = Path(im["file_name"]).stem
        roi, cls_name = cat[ann["category_id"]].split("/", 1)
        if roi not in schema.defect_classes:
            continue
        cls_idx = schema.defect_index(roi, cls_name)
        labels = out.setdefault(image_id, {})
        if roi not in labels:
            labels[roi] = np.zeros((im["height"], im["width"]), np.uint8)
        # 폴리곤 래스터화 (사각 근사): 폴리곤 외접 bbox 채움
        for poly in ann.get("segmentation", []):
            xs = poly[0::2]
            ys = poly[1::2]
            x0, x1 = int(min(xs)), int(max(xs))
            y0, y1 = int(min(ys)), int(max(ys))
            labels[roi][y0:y1 or y0 + 1, x0:x1 or x0 + 1] = cls_idx
    return out
