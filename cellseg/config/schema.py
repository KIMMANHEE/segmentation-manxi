"""결함 클래스 스키마 로더 (기획서 2.2).

클래스 정의는 코드가 아닌 설정 파일(configs/schema/defect_classes.yaml)로 관리한다.
신규 결함 클래스 추가(MDL-08)는 YAML에 행을 추가하는 것으로 시작한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from cellseg import CONFIG_ROOT

DEFAULT_SCHEMA_PATH = CONFIG_ROOT / "schema" / "defect_classes.yaml"


@dataclass(frozen=True)
class SizeBin:
    name: str
    min_area: int
    max_area: int

    def contains(self, area: int) -> bool:
        return self.min_area <= area <= self.max_area


@dataclass
class ClassSchema:
    """ROI/결함 클래스 인덱스 매핑과 크기 구간 정의."""

    roi_names: list[str]                      # index 순, background 포함
    defect_classes: dict[str, list[str]]      # roi -> [class name] (index 1..N, 0은 background)
    structural_defects: dict[str, list[str]]  # roi -> 구조 판정 클래스
    size_bins: list[SizeBin] = field(default_factory=list)
    schema_version: int = 1

    @property
    def num_roi_classes(self) -> int:
        return len(self.roi_names)

    def roi_index(self, roi: str) -> int:
        return self.roi_names.index(roi)

    def num_defect_classes(self, roi: str) -> int:
        """background(0) 포함 출력 채널 수."""
        return len(self.defect_classes.get(roi, [])) + 1

    def defect_index(self, roi: str, name: str) -> int:
        return self.defect_classes[roi].index(name) + 1

    def defect_name(self, roi: str, index: int) -> str:
        return self.defect_classes[roi][index - 1]

    def heads(self) -> dict[str, int]:
        """M2 멀티헤드 구성: {roi: 출력 채널 수(background 포함)} (5.1)."""
        return {roi: self.num_defect_classes(roi) for roi in self.defect_classes}

    def size_bin_of(self, area: int) -> str | None:
        for b in self.size_bins:
            if b.contains(area):
                return b.name
        return None


def load_class_schema(path: str | Path | None = None) -> ClassSchema:
    path = Path(path) if path else DEFAULT_SCHEMA_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    rois = sorted(raw["rois"].items(), key=lambda kv: kv[1]["index"])
    roi_names = [name for name, _ in rois]

    defect_classes: dict[str, list[str]] = {}
    for roi, entries in raw["defect_classes"].items():
        ordered = sorted(entries, key=lambda e: e["index"])
        expected = list(range(1, len(ordered) + 1))
        if [e["index"] for e in ordered] != expected:
            raise ValueError(f"{roi} 결함 클래스 인덱스는 1부터 연속이어야 합니다")
        defect_classes[roi] = [e["name"] for e in ordered]

    size_bins = [SizeBin(b["name"], b["min_area"], b["max_area"]) for b in raw.get("size_bins", [])]
    return ClassSchema(
        roi_names=roi_names,
        defect_classes=defect_classes,
        structural_defects=raw.get("structural_defects", {}),
        size_bins=size_bins,
        schema_version=raw.get("schema_version", 1),
    )
