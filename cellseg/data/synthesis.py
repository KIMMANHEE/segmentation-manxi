"""결함 합성 (기획서 5.2 TRN-04/05).

- CopyPasteSynthesizer: 라벨된 결함 인스턴스를 잘라 동일 ROI 양품 배경에 알파
  블렌딩 합성 — 희귀 클래스 표본 증폭 (TRN-04)
- ParametricDefectGenerator: 원형 pinhole/선형 scratch 파라메트릭 생성 —
  cold-start 및 2px급 극소 결함 보강 (TRN-05)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class DefectPatch:
    image: np.ndarray  # (h,w) uint8
    mask: np.ndarray   # (h,w) bool
    class_index: int


class CopyPasteSynthesizer:
    """결함 인스턴스 은행에서 뽑아 양품 배경에 합성 (TRN-04)."""

    def __init__(self, prob: float = 0.3, feather_px: int = 2, seed: int = 42):
        self.prob = prob
        self.feather_px = feather_px
        self.rng = np.random.default_rng(seed)
        self.bank: list[DefectPatch] = []

    def add_to_bank(self, image: np.ndarray, label: np.ndarray, margin: int = 4) -> int:
        """라벨된 crop에서 결함 인스턴스를 추출해 은행에 등록. 반환: 추가 수."""
        added = 0
        for cls in np.unique(label):
            if cls == 0:
                continue
            labeled, n = ndimage.label(label == cls)
            for i in range(1, n + 1):
                ys, xs = np.where(labeled == i)
                y0, y1 = max(0, ys.min() - margin), min(label.shape[0], ys.max() + margin + 1)
                x0, x1 = max(0, xs.min() - margin), min(label.shape[1], xs.max() + margin + 1)
                self.bank.append(DefectPatch(
                    image=image[y0:y1, x0:x1].copy(),
                    mask=(labeled[y0:y1, x0:x1] == i),
                    class_index=int(cls),
                ))
                added += 1
        return added

    def __call__(self, image: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """확률적으로 결함 1~3개를 배경 위치에 합성한다."""
        if not self.bank or self.rng.random() >= self.prob:
            return image, label
        img = image.astype(np.float32)
        lbl = label.copy()
        for _ in range(int(self.rng.integers(1, 4))):
            patch = self.bank[int(self.rng.integers(len(self.bank)))]
            ph, pw = patch.mask.shape
            h, w = img.shape
            if ph >= h or pw >= w:
                continue
            # 기존 결함과 겹치지 않는 배경 위치 탐색
            for _try in range(10):
                y0 = int(self.rng.integers(0, h - ph))
                x0 = int(self.rng.integers(0, w - pw))
                if not lbl[y0:y0 + ph, x0:x0 + pw].any():
                    break
            else:
                continue
            alpha = ndimage.gaussian_filter(
                patch.mask.astype(np.float32), self.feather_px)  # feathered 알파 블렌딩
            alpha = alpha.clip(0, 1)
            region = img[y0:y0 + ph, x0:x0 + pw]
            img[y0:y0 + ph, x0:x0 + pw] = region * (1 - alpha) + patch.image * alpha
            lbl[y0:y0 + ph, x0:x0 + pw][patch.mask] = patch.class_index
        return img.clip(0, 255).astype(np.uint8), lbl


class ParametricDefectGenerator:
    """파라메트릭 인공 결함 생성기 (TRN-05).

    원형 pinhole(반경/명암), 선형 scratch(길이/두께/각도/명암) 분포를 지정해
    양품 이미지 위에 결함과 GT 마스크를 생성한다.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def add_pinhole(self, image: np.ndarray, label: np.ndarray, class_index: int,
                    center: tuple[int, int] | None = None,
                    radius_range: tuple[float, float] = (0.8, 3.0),
                    intensity_delta: tuple[float, float] = (-80, -30),
                    ) -> tuple[np.ndarray, np.ndarray]:
        h, w = image.shape
        cy, cx = center or (int(self.rng.integers(5, h - 5)), int(self.rng.integers(5, w - 5)))
        r = float(self.rng.uniform(*radius_range))
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        mask = dist <= r
        if not mask.any():  # 극소 반경이면 최소 1px 보장 (2px급 결함)
            mask = np.zeros((h, w), bool)
            mask[cy, cx] = True
        soft = np.exp(-(dist / max(r, 0.5)) ** 2)
        delta = float(self.rng.uniform(*intensity_delta))
        img = (image.astype(np.float32) + delta * soft).clip(0, 255).astype(np.uint8)
        lbl = label.copy()
        lbl[mask] = class_index
        return img, lbl

    def add_scratch(self, image: np.ndarray, label: np.ndarray, class_index: int,
                    start: tuple[int, int] | None = None,
                    length_range: tuple[int, int] = (20, 120),
                    thickness_range: tuple[int, int] = (1, 3),
                    angle_range: tuple[float, float] = (-30, 30),
                    intensity_delta: tuple[float, float] = (-60, -20),
                    ) -> tuple[np.ndarray, np.ndarray]:
        h, w = image.shape
        length = int(self.rng.integers(*length_range))
        thick = int(self.rng.integers(thickness_range[0], thickness_range[1] + 1))
        angle = np.deg2rad(float(self.rng.uniform(*angle_range)))
        y0, x0 = start or (int(self.rng.integers(10, h - 10)), int(self.rng.integers(10, max(11, w - length - 10))))
        mask = np.zeros((h, w), bool)
        for t in np.linspace(0, length, length * 2):
            y = int(round(y0 + t * np.sin(angle)))
            x = int(round(x0 + t * np.cos(angle)))
            if 0 <= y < h and 0 <= x < w:
                mask[max(0, y - thick // 2):y + (thick + 1) // 2, x] = True
        delta = float(self.rng.uniform(*intensity_delta))
        img = image.astype(np.float32)
        img[mask] += delta
        lbl = label.copy()
        lbl[mask] = class_index
        return img.clip(0, 255).astype(np.uint8), lbl
