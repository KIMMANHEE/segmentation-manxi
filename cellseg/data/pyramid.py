"""딥줌 타일 피라미드 (기획서 IMG-08).

리뷰 뷰어용 타일 피라미드(256px 타일, 레벨별 1/2 축소)를 생성한다.
레벨 0 = 원본 해상도, 레벨이 올라갈수록 1/2씩 축소된다. 실시간 경로와
분리된 저우선순위 백그라운드 작업으로 실행하는 것이 원칙이다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

TILE_SIZE = 256


class PyramidStore:
    """pyramids/{image_id}/{level}/{x}_{y}.png + info.json."""

    def __init__(self, root: str | Path, tile_size: int = TILE_SIZE):
        self.root = Path(root)
        self.tile_size = tile_size
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, image_id: str) -> Path:
        return self.root / image_id

    def exists(self, image_id: str) -> bool:
        return (self._dir(image_id) / "info.json").exists()

    def build(self, image_id: str, image: np.ndarray) -> dict:
        """이미지 → 전체 레벨 타일 생성. 반환: info dict."""
        base = self._dir(image_id)
        t = self.tile_size
        levels = []
        current = image
        level = 0
        while True:
            h, w = current.shape
            ldir = base / str(level)
            ldir.mkdir(parents=True, exist_ok=True)
            nx = (w + t - 1) // t
            ny = (h + t - 1) // t
            for ty in range(ny):
                for tx in range(nx):
                    tile = current[ty * t:(ty + 1) * t, tx * t:(tx + 1) * t]
                    Image.fromarray(tile).save(ldir / f"{tx}_{ty}.png")
            levels.append({"level": level, "width": w, "height": h,
                           "tiles_x": nx, "tiles_y": ny})
            if max(h, w) <= t:
                break
            # 1/2 축소 (2x2 평균 풀링, 홀수 크기는 절사)
            h2, w2 = h // 2 * 2, w // 2 * 2
            current = current[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3))
            current = current.astype(image.dtype)
            level += 1
        info = {"image_id": image_id, "tile_size": t,
                "width": image.shape[1], "height": image.shape[0],
                "num_levels": len(levels), "levels": levels}
        (base / "info.json").write_text(json.dumps(info), encoding="utf-8")
        return info

    def info(self, image_id: str) -> dict:
        p = self._dir(image_id) / "info.json"
        if not p.exists():
            raise FileNotFoundError(f"피라미드 없음: {image_id}")
        return json.loads(p.read_text(encoding="utf-8"))

    def tile_path(self, image_id: str, level: int, tx: int, ty: int) -> Path:
        return self._dir(image_id) / str(level) / f"{tx}_{ty}.png"
