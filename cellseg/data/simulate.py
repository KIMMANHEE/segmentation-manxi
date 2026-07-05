"""합성 셀 이미지 생성기 — 시뮬레이션 모드 (기획서 SYS-09).

설비 없이 전체 파이프라인(학습→추론→판정→평가)을 시험/데모하기 위해
2차전지 셀 구도(배경 + electrode/insulation/tab ROI)와 결함(GT 포함)을
파라메트릭으로 생성한다. 실제 라인스캔 구도(가로로 긴 셀, 위치 변동,
tab 돌출)를 축소 비율로 모사한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .synthesis import ParametricDefectGenerator


@dataclass
class SimulatedCell:
    image: np.ndarray                       # (H,W) uint8
    roi_label: np.ndarray                   # (H,W) uint8 — 0:bg 1:electrode 2:insulation 3:tab
    defect_labels: dict[str, np.ndarray]    # {roi: (H,W) 결함 클래스 맵}
    structural_defects: list[str] = field(default_factory=list)
    lot: str = "lot0"
    image_id: str = "sim"


class CellSimulator:
    """가로 라인스캔 구도의 셀 + ROI + 결함 생성."""

    def __init__(self, width: int = 2048, height: int = 256, seed: int = 42):
        self.w, self.h = width, height
        self.rng = np.random.default_rng(seed)
        self.gen = ParametricDefectGenerator(seed)

    def _base_cell(self) -> tuple[np.ndarray, np.ndarray]:
        """셀 본체(위치 변동 포함)와 ROI 라벨 생성."""
        h, w = self.h, self.w
        img = self.rng.normal(30, 4, (h, w))          # 어두운 배경
        roi = np.zeros((h, w), np.uint8)

        # 셀 본체: 상하좌우 위치 변동 (2.1 구도)
        my = int(self.rng.integers(h // 10, h // 6))
        mx = int(self.rng.integers(w // 20, w // 10))
        y0, y1 = my, h - my
        x0, x1 = mx, w - int(w * 0.12) - mx           # 우측은 tab 공간 확보

        # electrode 본체 (밝은 회색)
        img[y0:y1, x0:x1] = self.rng.normal(150, 5, (y1 - y0, x1 - x0))
        roi[y0:y1, x0:x1] = 1

        # insulation: electrode 우측 끝 세로 밴드 (중간 밝기)
        iw = int((x1 - x0) * 0.06)
        img[y0:y1, x1 - iw:x1] = self.rng.normal(100, 4, (y1 - y0, iw))
        roi[y0:y1, x1 - iw:x1] = 2
        return img, roi

    def _add_tab(self, img: np.ndarray, roi: np.ndarray,
                 mode: str = "normal") -> list[str]:
        """tab 돌출부 추가. mode: normal | no_tab | deformation."""
        if mode == "no_tab":
            return ["no_tab"]
        h, w = self.h, self.w
        ys, xs = np.where(roi > 0)
        y0, y1, x1 = ys.min(), ys.max(), xs.max()
        cy = (y0 + y1) // 2
        th = int((y1 - y0) * 0.3)          # tab 높이
        tw = int(w * 0.08)                 # tab 폭 (가로로 김 → aspect > 1.2)
        ty0, ty1 = cy - th // 2, cy + th // 2
        tx0, tx1 = x1, min(w, x1 + tw)
        if mode == "deformation":
            # 접힘: 삼각형 모양으로 잘려나간 tab → bbox 채움율(solidity) 저하
            for i, y in enumerate(range(ty0, ty1)):
                cut = int(tw * abs(i - th / 2) / (th / 2) * 0.8)
                img[y, tx0:tx1 - cut] = self.rng.normal(180, 4, max(0, tx1 - cut - tx0))
                roi[y, tx0:tx1 - cut] = 3
            return ["deformation"]
        img[ty0:ty1, tx0:tx1] = self.rng.normal(180, 4, (ty1 - ty0, tx1 - tx0))
        roi[ty0:ty1, tx0:tx1] = 3
        return []

    def _add_defects(self, img: np.ndarray, roi: np.ndarray,
                     spec: dict[str, list[tuple[str, int]]],
                     ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """spec: {roi_name: [(defect_kind, count)]}, defect_kind: pinhole|scratch.

        결함 클래스 인덱스는 스키마 관례를 따른다:
        electrode: pin_hole=1, scratch=2 / insulation: pinhole=3 / tab: burr=3
        """
        labels = {name: np.zeros(img.shape, np.int64)
                  for name in ("electrode", "insulation", "tab")}
        roi_idx = {"electrode": 1, "insulation": 2, "tab": 3}
        cls_idx = {("electrode", "pinhole"): 1, ("electrode", "scratch"): 2,
                   ("insulation", "pinhole"): 3, ("tab", "burr"): 3}
        for roi_name, defects in spec.items():
            mask_ys, mask_xs = np.where(roi == roi_idx[roi_name])
            if mask_ys.size == 0:
                continue
            for kind, count in defects:
                for _ in range(count):
                    k = int(self.rng.integers(mask_ys.size))
                    cy, cx = int(mask_ys[k]), int(mask_xs[k])
                    ci = cls_idx[(roi_name, kind)]
                    if kind == "pinhole":
                        img, labels[roi_name] = self.gen.add_pinhole(
                            img, labels[roi_name], ci, center=(cy, cx),
                            radius_range=(0.7, 2.5), intensity_delta=(-90, -50))
                    else:
                        img, labels[roi_name] = self.gen.add_scratch(
                            img, labels[roi_name], ci, start=(cy, cx),
                            length_range=(15, 60), thickness_range=(1, 2),
                            intensity_delta=(-70, -40))
                    # ROI 밖으로 나간 라벨 제거 (라벨 린트 LBL-10 규칙과 일치)
                    labels[roi_name][roi != roi_idx[roi_name]] = 0
        return img, labels

    def generate(self, image_id: str = "sim", lot: str = "lot0",
                 defect_spec: dict | None = None,
                 tab_mode: str = "normal") -> SimulatedCell:
        img, roi = self._base_cell()
        structural = self._add_tab(img, roi, tab_mode)
        img = img.clip(0, 255).astype(np.uint8)
        if defect_spec:
            img, labels = self._add_defects(img, roi, defect_spec)
        else:
            labels = {n: np.zeros(img.shape, np.int64)
                      for n in ("electrode", "insulation", "tab")}
        return SimulatedCell(image=img, roi_label=roi, defect_labels=labels,
                             structural_defects=structural, lot=lot, image_id=image_id)

    def generate_batch(self, n: int, defect_prob: float = 0.7,
                       lot_size: int = 5) -> list[SimulatedCell]:
        cells = []
        for i in range(n):
            has_defect = self.rng.random() < defect_prob
            spec = None
            tab_mode = "normal"
            if has_defect:
                r = self.rng.random()
                if r < 0.1:
                    tab_mode = "no_tab"
                elif r < 0.2:
                    tab_mode = "deformation"
                else:
                    spec = {"electrode": [("pinhole", int(self.rng.integers(1, 4))),
                                          ("scratch", int(self.rng.integers(0, 3)))],
                            "insulation": [("pinhole", int(self.rng.integers(0, 2)))]}
            cells.append(self.generate(
                image_id=f"sim_{i:04d}", lot=f"lot{i // lot_size}",
                defect_spec=spec, tab_mode=tab_mode))
        return cells
