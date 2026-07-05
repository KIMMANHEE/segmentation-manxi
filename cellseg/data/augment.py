"""온라인 증강 (기획서 5.2 TRN-03).

기하: flip, 소각 회전, translate(위치변동 재현), 스케일 ±5%
광학: brightness/contrast/gamma, gaussian noise, 라인스캔 특유의 세로 줄무늬 노이즈
확률·강도는 config(aug.*)로 제어한다. 외부 증강 라이브러리 의존 없이
numpy/scipy로 구현해 배포 의존성을 최소화한다.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


class Augmenter:
    def __init__(self, cfg: dict, seed: int = 42):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    def __call__(self, image: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        img = image.astype(np.float32)
        lbl = label

        # --- 기하 (이미지·라벨 동일 적용) ---
        if self.rng.random() < c.get("hflip_prob", 0.0):
            img, lbl = img[:, ::-1], lbl[:, ::-1]
        if self.rng.random() < c.get("vflip_prob", 0.0):
            img, lbl = img[::-1, :], lbl[::-1, :]

        rot = c.get("rotate_deg", 0.0)
        if rot > 0:
            angle = float(self.rng.uniform(-rot, rot))
            img = ndimage.rotate(img, angle, reshape=False, order=1, mode="nearest")
            lbl = ndimage.rotate(lbl, angle, reshape=False, order=0, mode="nearest")

        tr = c.get("translate_px", 0)
        if tr > 0:
            dy, dx = self.rng.integers(-tr, tr + 1, size=2)
            img = ndimage.shift(img, (dy, dx), order=1, mode="nearest")
            lbl = ndimage.shift(lbl, (dy, dx), order=0, mode="nearest")

        lo, hi = c.get("scale_range", [1.0, 1.0])
        if hi > lo:
            s = float(self.rng.uniform(lo, hi))
            h, w = img.shape
            img = ndimage.zoom(img, s, order=1, mode="nearest")
            lbl = ndimage.zoom(lbl, s, order=0, mode="nearest")
            img = _center_fit(img, h, w)
            lbl = _center_fit(lbl, h, w)

        # --- 광학 (이미지만) ---
        b = c.get("brightness", 0.0)
        if b > 0:
            img = img + float(self.rng.uniform(-b, b)) * 255.0
        ct = c.get("contrast", 0.0)
        if ct > 0:
            f = 1.0 + float(self.rng.uniform(-ct, ct))
            img = (img - img.mean()) * f + img.mean()
        g_lo, g_hi = c.get("gamma_range", [1.0, 1.0])
        if g_hi > g_lo:
            gamma = float(self.rng.uniform(g_lo, g_hi))
            img = ((img.clip(0, 255) / 255.0) ** gamma) * 255.0
        noise = c.get("gauss_noise_std", 0.0)
        if noise > 0:
            img = img + self.rng.normal(0, noise, img.shape)

        # 라인스캔 세로 줄무늬 노이즈 시뮬레이션
        if self.rng.random() < c.get("vertical_stripe_prob", 0.0):
            amp = c.get("vertical_stripe_amp", 4.0)
            stripes = self.rng.normal(0, amp, size=(1, img.shape[1]))
            img = img + stripes  # 열 방향 고정 오프셋 → 세로 줄무늬

        return img.clip(0, 255).astype(np.uint8), lbl.astype(label.dtype)


def _center_fit(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    """스케일 후 원 크기로 center-crop 또는 패딩."""
    ah, aw = arr.shape
    out = np.zeros((h, w), dtype=arr.dtype)
    sy, sx = max(0, (ah - h) // 2), max(0, (aw - w) // 2)
    dy, dx = max(0, (h - ah) // 2), max(0, (w - aw) // 2)
    ch, cw = min(h, ah), min(w, aw)
    out[dy:dy + ch, dx:dx + cw] = arr[sy:sy + ch, sx:sx + cw]
    return out
