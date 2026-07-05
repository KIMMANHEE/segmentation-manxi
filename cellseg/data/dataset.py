"""데이터셋 버저닝·lot 단위 split·클래스 통계 (기획서 4.2 DST-01/02/03).

데이터셋 = 이미지 ID 목록 + 라벨 경로의 불변 스냅샷(manifest.json, 해시 포함).
수정 시 새 버전을 생성하며, 학습 기록은 데이터셋 버전을 필수 참조한다.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass
class DatasetItem:
    image_id: str
    image_path: str
    roi_label_path: str | None = None       # Layer A: ROI 라벨 (LBL-01)
    defect_label_path: str | None = None    # Layer B: 결함 라벨
    lot: str | None = None
    roi: str | None = None                  # 학습 대상 ROI (M2 head 선택)


def lot_based_split(
    items: list[DatasetItem], val_ratio: float = 0.15, test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[DatasetItem]]:
    """train/val/test 분할을 lot 단위로 수행해 leakage 를 방지한다 (DST-02)."""
    lots = sorted({it.lot or it.image_id for it in items})
    rng = random.Random(seed)
    rng.shuffle(lots)
    n = len(lots)
    n_test = max(1, round(n * test_ratio)) if n >= 3 else 0
    n_val = max(1, round(n * val_ratio)) if n >= 3 else 0
    test_lots = set(lots[:n_test])
    val_lots = set(lots[n_test:n_test + n_val])
    split: dict[str, list[DatasetItem]] = {"train": [], "val": [], "test": []}
    for it in items:
        lot = it.lot or it.image_id
        key = "test" if lot in test_lots else "val" if lot in val_lots else "train"
        split[key].append(it)
    return split


class DatasetManager:
    """불변 스냅샷 기반 데이터셋 버전 관리자 (DST-01)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _version_dir(self, dataset_id: str, version: int) -> Path:
        return self.root / dataset_id / f"v{version}"

    def latest_version(self, dataset_id: str) -> int:
        base = self.root / dataset_id
        if not base.exists():
            return 0
        versions = [int(p.name[1:]) for p in base.iterdir()
                    if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()]
        return max(versions, default=0)

    def create_version(
        self, dataset_id: str, items: list[DatasetItem], *,
        split_seed: int = 42, val_ratio: float = 0.15, test_ratio: float = 0.15,
        created_by: str = "system", note: str = "",
    ) -> dict:
        """manifest.json 스냅샷을 만들고 버전 번호를 부여한다. 반환: manifest dict."""
        version = self.latest_version(dataset_id) + 1
        split = lot_based_split(items, val_ratio, test_ratio, seed=split_seed)
        manifest = {
            "dataset_id": dataset_id,
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": created_by,
            "note": note,
            "split_seed": split_seed,
            "num_items": len(items),
            "splits": {k: [asdict(it) for it in v] for k, v in split.items()},
        }
        payload = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
        manifest["manifest_hash"] = hashlib.sha256(payload.encode()).hexdigest()[:16]

        vdir = self._version_dir(dataset_id, version)
        vdir.mkdir(parents=True, exist_ok=False)  # 불변: 기존 버전 덮어쓰기 금지
        (vdir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest

    def load_version(self, dataset_id: str, version: int | None = None) -> dict:
        version = version or self.latest_version(dataset_id)
        path = self._version_dir(dataset_id, version) / "manifest.json"
        if not path.exists():
            raise FileNotFoundError(f"데이터셋 버전 없음: {dataset_id} v{version}")
        return json.loads(path.read_text(encoding="utf-8"))

    def items_of(self, manifest: dict, split: str) -> list[DatasetItem]:
        return [DatasetItem(**d) for d in manifest["splits"][split]]


def class_statistics(label_maps: dict[str, np.ndarray], size_bins) -> dict:
    """클래스별 인스턴스 수/픽셀 수 및 크기 분포 (DST-03).

    label_maps: {class_name: 인스턴스 라벨맵 또는 이진 마스크}
    """
    from scipy import ndimage

    stats: dict[str, dict] = {}
    for cls, mask in label_maps.items():
        binary = mask > 0
        labeled, n = ndimage.label(binary)
        areas = ndimage.sum_labels(binary, labeled, index=range(1, n + 1)).astype(int)
        bin_counts = {b.name: int(((areas >= b.min_area) & (areas <= b.max_area)).sum())
                      for b in size_bins}
        stats[cls] = {
            "instances": int(n),
            "pixels": int(binary.sum()),
            "size_bins": bin_counts,
        }
    return stats
