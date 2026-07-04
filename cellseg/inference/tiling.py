"""동적 타일링 엔진 (기획서 6.1, INF-03).

ROI bounding 영역만 1024×1024 타일로 분할(overlap 64px)하고 배경 타일을
제거해 동적 배치를 구성한다. 전역↔타일 좌표 변환과 overlap-max 스티칭을
제공한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TilePlan:
    y0: int
    x0: int
    y1: int
    x1: int

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0


def roi_bounding_boxes(roi_mask: np.ndarray, roi_indices: list[int]) -> list[tuple[int, int, int, int]]:
    """ROI 마스크에서 관심 ROI들의 bbox (y0,x0,y1,x1) 목록."""
    boxes = []
    for idx in roi_indices:
        ys, xs = np.where(roi_mask == idx)
        if ys.size == 0:
            continue
        boxes.append((int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1))
    return boxes


def plan_tiles(
    image_shape: tuple[int, int],
    roi_mask: np.ndarray | None = None,
    roi_indices: list[int] | None = None,
    tile_size: int = 1024,
    overlap: int = 64,
    roi_mask_scale: int = 1,
    min_roi_pixels: int = 1,
) -> list[TilePlan]:
    """ROI bbox 기반 타일 계획. 배경 전용 타일은 제거한다.

    roi_mask는 Stage 1 축소 해상도일 수 있으며 roi_mask_scale로 원본 좌표로
    환산한다. roi_mask가 없으면 전체 이미지를 타일링한다.
    """
    h, w = image_shape
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError("overlap은 tile_size보다 작아야 합니다")

    if roi_mask is None:
        regions = [(0, 0, h, w)]
    else:
        idx = roi_indices or [int(v) for v in np.unique(roi_mask) if v != 0]
        regions = [
            (y0 * roi_mask_scale, x0 * roi_mask_scale,
             min(h, y1 * roi_mask_scale), min(w, x1 * roi_mask_scale))
            for (y0, x0, y1, x1) in roi_bounding_boxes(roi_mask, idx)
        ]
        if not regions:
            return []

    tiles: dict[tuple[int, int], TilePlan] = {}
    for (ry0, rx0, ry1, rx1) in regions:
        ys = _tile_starts(ry0, ry1, h, tile_size, stride)
        xs = _tile_starts(rx0, rx1, w, tile_size, stride)
        for y0 in ys:
            for x0 in xs:
                t = TilePlan(y0, x0, min(y0 + tile_size, h), min(x0 + tile_size, w))
                tiles[(t.y0, t.x0)] = t

    if roi_mask is not None and min_roi_pixels > 0:
        # 배경 전용 타일 제거: 타일 내 ROI 픽셀 수 확인 (축소 마스크 좌표로)
        kept = []
        s = roi_mask_scale
        for t in tiles.values():
            sub = roi_mask[t.y0 // s: max(t.y0 // s + 1, t.y1 // s),
                           t.x0 // s: max(t.x0 // s + 1, t.x1 // s)]
            if np.count_nonzero(np.isin(sub, roi_indices or sub[sub != 0])) >= min_roi_pixels:
                kept.append(t)
        return sorted(kept, key=lambda t: (t.y0, t.x0))
    return sorted(tiles.values(), key=lambda t: (t.y0, t.x0))


def _tile_starts(r0: int, r1: int, limit: int, tile: int, stride: int) -> list[int]:
    starts = list(range(max(0, r0), max(r0 + 1, r1 - tile + 1), stride))
    last = min(max(0, r1 - tile), max(0, limit - tile))
    if not starts:
        starts = [max(0, min(r0, limit - tile))]
    if starts[-1] < last:
        starts.append(last)
    return [max(0, min(s, limit - tile if limit >= tile else 0)) for s in starts]


def pad_to_batch_profile(n_tiles: int, profiles: list[int]) -> int:
    """동적 배치 프로파일 {4,8,16} 매핑 (INF-04): n개 타일을 수용하는 최소 프로파일."""
    for p in sorted(profiles):
        if n_tiles <= p:
            return p
    return max(profiles)


def stitch_probability_maps(
    tile_probs: list[np.ndarray],  # 각 (C, th, tw)
    tiles: list[TilePlan],
    out_shape: tuple[int, int],
    num_classes: int,
) -> np.ndarray:
    """타일 확률맵 → 전역 좌표 스티칭. overlap 영역은 max (경계 결함 이중검출 병합)."""
    out = np.zeros((num_classes, *out_shape), dtype=np.float32)
    for prob, t in zip(tile_probs, tiles):
        region = out[:, t.y0:t.y1, t.x0:t.x1]
        np.maximum(region, prob[:, : t.height, : t.width], out=region)
    return out
