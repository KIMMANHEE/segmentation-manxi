"""Tab 구조 판정 (기획서 6.1 [구조 판정], KPI-05).

픽셀 결함이 아닌 구조 이상(no_tab, deformation)을 Stage 1 ROI 마스크의
기하 분석(면적/aspect/solidity)으로 판정한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class StructuralJudgment:
    no_tab: bool = False
    deformation: bool = False
    tab_count: int = 0
    details: dict = field(default_factory=dict)
    # tab ROI 영역 bbox (y0,x0,y1,x1). analyze는 roi_mask(축소) 좌표로 채우고,
    # 파이프라인이 원본 좌표로 스케일한다. 구조 판정 인스턴스의 위치 표시용.
    tab_bbox: tuple[int, int, int, int] | None = None

    @property
    def defects(self) -> list[str]:
        out = []
        if self.no_tab:
            out.append("no_tab")
        if self.deformation:
            out.append("deformation")
        return out


def analyze_tab_structure(
    roi_mask: np.ndarray,
    tab_index: int,
    *,
    min_tab_area_ratio: float = 0.001,
    aspect_ratio_range: tuple[float, float] = (1.2, 30.0),
    solidity_min: float = 0.85,
    expected_tab_count: int = 1,
) -> StructuralJudgment:
    """ROI 마스크에서 tab 컴포넌트의 존재/면적/세장비/solidity를 분석한다.

    - no_tab: tab 픽셀 총량이 이미지 대비 min_tab_area_ratio 미만
    - deformation: 주요 tab 컴포넌트의 aspect가 정상 범위를 벗어나거나
      solidity(면적/convex hull 근사 면적)가 기준 미달(접힘)
    """
    tab = roi_mask == tab_index
    total = roi_mask.size
    tab_area = int(tab.sum())
    j = StructuralJudgment(details={"tab_area": tab_area, "area_ratio": tab_area / total})
    if tab_area > 0:
        ys, xs = np.where(tab)
        j.tab_bbox = (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1)

    if tab_area < min_tab_area_ratio * total:
        j.no_tab = True
        return j

    labeled, n = ndimage.label(tab)
    areas = ndimage.sum_labels(tab, labeled, range(1, n + 1))
    # 노이즈 컴포넌트 제거: 최대 면적의 10% 미만은 무시
    significant = [i + 1 for i, a in enumerate(areas) if a >= max(areas) * 0.1]
    j.tab_count = len(significant)
    comp_stats = []
    for i in significant:
        ys, xs = np.where(labeled == i)
        h = ys.max() - ys.min() + 1
        w = xs.max() - xs.min() + 1
        area = float((labeled == i).sum())
        aspect = max(h, w) / max(1, min(h, w))
        bbox_fill = area / (h * w)  # convex hull 근사: bbox 채움율
        comp_stats.append({"area": area, "aspect": aspect, "solidity": bbox_fill})
        lo, hi = aspect_ratio_range
        if not (lo <= aspect <= hi) or bbox_fill < solidity_min:
            j.deformation = True
    j.details["components"] = comp_stats
    if j.tab_count != expected_tab_count:
        j.deformation = True
        j.details["tab_count_mismatch"] = {"expected": expected_tab_count, "found": j.tab_count}
    return j
