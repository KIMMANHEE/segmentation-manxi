"""결함 중심 crop 샘플러 + Hard Negative Mining (기획서 5.2 TRN-01/02).

학습 배치의 α%(기본 70%)는 결함 인스턴스 중심 ±지터 crop, 나머지는 무작위
배경 crop. 클래스 인스턴스 수 역비례 가중으로 희귀 클래스를 더 자주 샘플링한다.
직전 평가에서 FP가 발생한 좌표는 negative crop 풀에 등록되어 샘플링 확률이
상향된다(TRN-02).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class DefectInstanceRef:
    image_id: str
    class_index: int
    center_y: int
    center_x: int
    area: int


class HardNegativePool:
    """FP 발생 좌표 풀 (TRN-02)."""

    def __init__(self, boost: float = 3.0, max_size: int = 10000):
        self.boost = boost
        self.max_size = max_size
        self._items: list[tuple[str, int, int]] = []  # (image_id, y, x)

    def register(self, image_id: str, y: int, x: int) -> None:
        self._items.append((image_id, y, x))
        if len(self._items) > self.max_size:
            self._items = self._items[-self.max_size:]

    def __len__(self) -> int:
        return len(self._items)

    def sample(self, rng: random.Random) -> tuple[str, int, int] | None:
        return rng.choice(self._items) if self._items else None


class DefectCropSampler:
    """이미지·라벨 dict 위에서 학습 crop 좌표를 생성한다.

    images: {image_id: (H,W) uint8}
    labels: {image_id: (H,W) int 결함 클래스 인덱스 맵 (0=background)}
    """

    def __init__(
        self,
        images: dict[str, np.ndarray],
        labels: dict[str, np.ndarray],
        crop_size: int = 1024,
        defect_crop_ratio: float = 0.7,
        jitter_px: int = 128,
        seed: int = 42,
        hard_negative_pool: HardNegativePool | None = None,
    ):
        self.images = images
        self.labels = labels
        self.crop_size = crop_size
        self.defect_crop_ratio = defect_crop_ratio
        self.jitter_px = jitter_px
        self.rng = random.Random(seed)
        self.hard_negatives = hard_negative_pool or HardNegativePool()
        self.instances = self._index_instances()
        self.class_weights = self._instance_weights()

    def _index_instances(self) -> list[DefectInstanceRef]:
        refs: list[DefectInstanceRef] = []
        for image_id, label in self.labels.items():
            for cls in np.unique(label):
                if cls == 0:
                    continue
                labeled, n = ndimage.label(label == cls)
                centers = ndimage.center_of_mass(label == cls, labeled, range(1, n + 1))
                areas = ndimage.sum_labels(label == cls, labeled, range(1, n + 1))
                for (cy, cx), area in zip(centers, areas):
                    refs.append(DefectInstanceRef(image_id, int(cls), int(cy), int(cx), int(area)))
        return refs

    def _instance_weights(self) -> np.ndarray:
        """클래스 인스턴스 수 역비례 가중 (TRN-01)."""
        if not self.instances:
            return np.array([])
        counts: dict[int, int] = {}
        for ref in self.instances:
            counts[ref.class_index] = counts.get(ref.class_index, 0) + 1
        w = np.array([1.0 / counts[ref.class_index] for ref in self.instances])
        return w / w.sum()

    def _crop_at(self, image_id: str, cy: int, cx: int) -> tuple[np.ndarray, np.ndarray]:
        img, lbl = self.images[image_id], self.labels[image_id]
        h, w = img.shape
        c = self.crop_size
        y0 = int(np.clip(cy - c // 2, 0, max(0, h - c)))
        x0 = int(np.clip(cx - c // 2, 0, max(0, w - c)))
        img_c = img[y0:y0 + c, x0:x0 + c]
        lbl_c = lbl[y0:y0 + c, x0:x0 + c]
        if img_c.shape != (c, c):  # 이미지가 crop보다 작은 경우 패딩
            pad_img = np.zeros((c, c), dtype=img.dtype)
            pad_lbl = np.zeros((c, c), dtype=lbl.dtype)
            pad_img[:img_c.shape[0], :img_c.shape[1]] = img_c
            pad_lbl[:lbl_c.shape[0], :lbl_c.shape[1]] = lbl_c
            img_c, lbl_c = pad_img, pad_lbl
        return img_c, lbl_c

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        """(image crop, label crop) 한 쌍을 반환."""
        use_defect = self.instances and self.rng.random() < self.defect_crop_ratio
        if use_defect:
            idx = int(np.random.default_rng(self.rng.randrange(2**31)).choice(
                len(self.instances), p=self.class_weights))
            ref = self.instances[idx]
            jy = self.rng.randint(-self.jitter_px, self.jitter_px)
            jx = self.rng.randint(-self.jitter_px, self.jitter_px)
            return self._crop_at(ref.image_id, ref.center_y + jy, ref.center_x + jx)

        # 배경 crop — hard negative 풀이 있으면 boost 배율로 우선 사용
        hn = self.hard_negatives
        if len(hn) and self.rng.random() < min(0.9, hn.boost * len(hn) / (len(hn) + 100)):
            image_id, y, x = hn.sample(self.rng)
            if image_id in self.images:
                return self._crop_at(image_id, y, x)
        image_id = self.rng.choice(list(self.images.keys()))
        h, w = self.images[image_id].shape
        cy = self.rng.randint(0, max(0, h - 1))
        cx = self.rng.randint(0, max(0, w - 1))
        return self._crop_at(image_id, cy, cx)
