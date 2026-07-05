"""이미지 로드/저장 및 메타데이터 수집 (기획서 4.1 IMG-01/06/07/10).

- PNG/BMP/TIFF(8/16bit): Pillow 디코드
- RAW(헤더리스): width/height/bit 지정 로드
- 16bit 입력: LUT 기반 8bit 변환 또는 정규화 유지 (IMG-10)
- 파일명 정규식 파싱으로 line/lot/cell_id/촬영시각 추출 (IMG-06)
- 해상도/비트 불일치·손상 파일 격리 (IMG-07)
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # 16.4MP 라인스캔 이미지 허용

SUPPORTED_EXTENSIONS = {".png", ".bmp", ".tif", ".tiff", ".raw"}


class ImageIntegrityError(RuntimeError):
    pass


@dataclass
class ImageMeta:
    path: str
    width: int
    height: int
    bit_depth: int
    line: str | None = None
    lot: str | None = None
    cell_id: str | None = None
    captured_at: str | None = None
    extra: dict = field(default_factory=dict)


def parse_filename_meta(path: str | Path, pattern: str) -> dict:
    """파일명 파싱 규칙(정규식 설정)으로 line/lot/cell_id/captured_at 추출 (IMG-06)."""
    stem = Path(path).stem
    m = re.search(pattern, stem)
    return {k: v for k, v in m.groupdict().items()} if m else {}


def load_image(
    path: str | Path,
    *,
    raw_width: int | None = None,
    raw_height: int | None = None,
    raw_bit_depth: int = 8,
) -> np.ndarray:
    """grayscale ndarray(H, W) 반환. dtype은 uint8 또는 uint16."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".raw":
        if not (raw_width and raw_height):
            raise ValueError("RAW 로드에는 raw_width/raw_height 지정이 필요합니다 (IMG-01)")
        dtype = np.uint16 if raw_bit_depth == 16 else np.uint8
        buf = np.fromfile(path, dtype=dtype)
        expected = raw_width * raw_height
        if buf.size != expected:
            raise ImageIntegrityError(
                f"RAW 크기 불일치: {buf.size} != {raw_width}x{raw_height}={expected}")
        return buf.reshape(raw_height, raw_width)

    try:
        with Image.open(path) as im:
            im.load()
            if im.mode in ("I;16", "I;16B", "I"):
                arr = np.asarray(im, dtype=np.uint16)
            else:
                arr = np.asarray(im.convert("L"), dtype=np.uint8)
    except Exception as exc:  # 손상 파일 (IMG-07)
        raise ImageIntegrityError(f"이미지 디코드 실패: {path}: {exc}") from exc
    return arr


def save_image(arr: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def to_uint8(arr: np.ndarray, lut: np.ndarray | None = None) -> np.ndarray:
    """16bit → 8bit LUT 변환 (IMG-10). lut 미지정 시 선형 스케일."""
    if arr.dtype == np.uint8:
        return arr
    if lut is not None:
        if lut.shape != (65536,):
            raise ValueError("LUT는 길이 65536 이어야 합니다")
        return lut[arr].astype(np.uint8)
    return (arr.astype(np.float32) / 257.0).round().clip(0, 255).astype(np.uint8)


def verify_integrity(
    arr: np.ndarray,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_bit_depth: int | None = None,
) -> None:
    """해상도/비트 불일치 검증 (IMG-07). 불일치 시 ImageIntegrityError."""
    h, w = arr.shape[:2]
    bit = 16 if arr.dtype == np.uint16 else 8
    if expected_width and w != expected_width:
        raise ImageIntegrityError(f"가로 해상도 불일치: {w} != {expected_width}")
    if expected_height and h != expected_height:
        raise ImageIntegrityError(f"세로 해상도 불일치: {h} != {expected_height}")
    if expected_bit_depth and bit != expected_bit_depth:
        raise ImageIntegrityError(f"비트심도 불일치: {bit} != {expected_bit_depth}")


def quarantine(path: str | Path, quarantine_dir: str | Path, reason: str) -> Path:
    """손상/불일치 파일을 격리 폴더로 이동하고 사유 기록 (IMG-07)."""
    path, qdir = Path(path), Path(quarantine_dir)
    qdir.mkdir(parents=True, exist_ok=True)
    dest = qdir / path.name
    shutil.move(str(path), dest)
    log = qdir / "quarantine.log"
    with log.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()}\t{path.name}\t{reason}\n")
    return dest
