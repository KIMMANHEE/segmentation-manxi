"""라벨 관리 백엔드 (기획서 4.3).

- LBL-01: 2계층 라벨(Layer A: ROI / Layer B: 결함) 저장 구조
- LBL-04: pre-label — 현행 모델 배치 추론 결과를 초기 라벨 초안으로 저장
- LBL-06: 검수 워크플로 상태머신 (미라벨 → 라벨중 → 검수대기 → 승인/반려)
- LBL-09: 미검/과검 리뷰 태깅분의 라벨링 큐 유입(우선순위 상단)
- LBL-10: 라벨 품질 린트 (ROI 밖 결함 라벨, 1px 고립 노이즈, 클래스-ROI 불일치)

GUI(딥줌 라벨링 캔버스)는 별도 트랙이며, 이 모듈은 저장·상태·품질 검사의
단일 진실 공급원이다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import numpy as np
from scipy import ndimage

from cellseg.config.schema import ClassSchema
from .image_io import save_image


class LabelState(str, Enum):
    UNLABELED = "unlabeled"      # 미라벨
    IN_PROGRESS = "in_progress"  # 라벨중
    REVIEW = "review"            # 검수대기
    APPROVED = "approved"        # 승인 — 데이터셋 스냅샷 후보
    REJECTED = "rejected"        # 반려 → 라벨중으로 재진입


_ALLOWED: dict[LabelState, set[LabelState]] = {
    LabelState.UNLABELED: {LabelState.IN_PROGRESS},
    LabelState.IN_PROGRESS: {LabelState.REVIEW},
    LabelState.REVIEW: {LabelState.APPROVED, LabelState.REJECTED},
    LabelState.REJECTED: {LabelState.IN_PROGRESS},
    LabelState.APPROVED: {LabelState.IN_PROGRESS},  # 재작업 허용(새 버전)
}


@dataclass
class LintIssue:
    kind: str        # outside_roi | isolated_noise | class_roi_mismatch
    message: str
    roi: str | None = None
    location: tuple[int, int] | None = None


class LabelStore:
    """파일 기반 라벨 저장소: labels/{image_id}/{layer}.png + meta.json.

    - Layer A(ROI): roi.png (인덱스 맵)
    - Layer B(결함): defect_{roi}.png (ROI별 클래스 인덱스 맵) — 독립 편집/버전
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, image_id: str) -> Path:
        d = self.root / image_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _meta_path(self, image_id: str) -> Path:
        return self._dir(image_id) / "meta.json"

    def meta(self, image_id: str) -> dict:
        p = self._meta_path(image_id)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {"image_id": image_id, "state": LabelState.UNLABELED.value,
                "version": 0, "history": [], "priority": 0, "pre_labeled": False}

    def _save_meta(self, meta: dict) -> None:
        self._meta_path(meta["image_id"]).write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 라벨 데이터 (LBL-01) ---
    def save_roi_label(self, image_id: str, roi_mask: np.ndarray, author: str) -> None:
        save_image(roi_mask.astype(np.uint8), self._dir(image_id) / "roi.png")
        self._bump(image_id, author, "roi 라벨 저장")

    def save_defect_label(self, image_id: str, roi: str, label: np.ndarray,
                          author: str) -> None:
        save_image(label.astype(np.uint8), self._dir(image_id) / f"defect_{roi}.png")
        self._bump(image_id, author, f"{roi} 결함 라벨 저장")

    def load_roi_label(self, image_id: str) -> np.ndarray | None:
        p = self._dir(image_id) / "roi.png"
        return np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(p)) if p.exists() else None

    def load_defect_label(self, image_id: str, roi: str) -> np.ndarray | None:
        p = self._dir(image_id) / f"defect_{roi}.png"
        if not p.exists():
            return None
        from PIL import Image
        return np.asarray(Image.open(p))

    def _bump(self, image_id: str, author: str, action: str) -> None:
        meta = self.meta(image_id)
        meta["version"] += 1
        meta["history"].append({"at": datetime.now(timezone.utc).isoformat(),
                                "author": author, "action": action})
        if meta["state"] == LabelState.UNLABELED.value:
            meta["state"] = LabelState.IN_PROGRESS.value
        self._save_meta(meta)

    # --- 검수 워크플로 (LBL-06) ---
    def transition(self, image_id: str, to_state: LabelState | str, *,
                   actor: str, reason: str = "") -> dict:
        meta = self.meta(image_id)
        cur = LabelState(meta["state"])
        to_state = LabelState(to_state)
        if to_state not in _ALLOWED[cur]:
            raise ValueError(f"허용되지 않는 라벨 상태 전이: {cur.value} → {to_state.value}")
        if to_state == LabelState.REJECTED and not reason:
            raise ValueError("반려에는 사유가 필요합니다 (LBL-06)")
        meta["state"] = to_state.value
        meta["history"].append({"at": datetime.now(timezone.utc).isoformat(),
                                "actor": actor, "transition": to_state.value,
                                "reason": reason})
        self._save_meta(meta)
        return meta

    # --- 라벨링 큐 (LBL-09) ---
    def enqueue_from_review(self, image_id: str, tag: str) -> None:
        """미검/과검 태깅 이미지 → 큐 상단 (priority 상향)."""
        meta = self.meta(image_id)
        meta["priority"] = max(meta.get("priority", 0), 10)
        meta["history"].append({"at": datetime.now(timezone.utc).isoformat(),
                                "action": f"리뷰 태깅({tag}) → 라벨링 큐 유입"})
        if meta["state"] in (LabelState.APPROVED.value,):
            meta["state"] = LabelState.IN_PROGRESS.value
        self._save_meta(meta)

    def queue(self, states: tuple[str, ...] = ("unlabeled", "in_progress", "rejected"),
              limit: int = 100) -> list[dict]:
        items = []
        for d in self.root.iterdir():
            if d.is_dir():
                m = self.meta(d.name)
                if m["state"] in states:
                    items.append(m)
        items.sort(key=lambda m: (-m.get("priority", 0), m["image_id"]))
        return items[:limit]

    # --- pre-label (LBL-04) ---
    def save_pre_label(self, image_id: str, result, schema: ClassSchema,
                       image_shape: tuple[int, int]) -> None:
        """배치 추론 결과(InspectionResult)를 라벨 초안으로 저장."""
        per_roi = {roi: np.zeros(image_shape, np.uint8)
                   for roi in schema.defect_classes}
        for inst in result.instances:
            y0, x0, y1, x1 = inst.bbox
            per_roi[inst.roi][y0:y1, x0:x1] = inst.class_index
        for roi, label in per_roi.items():
            if label.any():
                save_image(label, self._dir(image_id) / f"defect_{roi}.png")
        if result.roi_mask is not None:
            save_image(result.roi_mask.astype(np.uint8),
                       self._dir(image_id) / "roi_pred.png")
        meta = self.meta(image_id)
        meta["pre_labeled"] = True
        meta["pre_label_model"] = result.model_version
        if meta["state"] == LabelState.UNLABELED.value:
            meta["state"] = LabelState.IN_PROGRESS.value
        meta["history"].append({"at": datetime.now(timezone.utc).isoformat(),
                                "action": f"pre-label 생성 (model={result.model_version})"})
        self._save_meta(meta)


def lint_labels(roi_mask: np.ndarray, defect_labels: dict[str, np.ndarray],
                schema: ClassSchema, min_area: int = 1) -> list[LintIssue]:
    """라벨 품질 린트 (LBL-10).

    - outside_roi: 결함 라벨이 해당 ROI 영역 밖에 존재
    - isolated_noise: min_area 이하(기본 1px) 고립 라벨
    - class_roi_mismatch: 스키마에 없는 클래스 인덱스 (예: tab 결함이 electrode 레이어)
    """
    issues: list[LintIssue] = []
    for roi, label in defect_labels.items():
        if roi not in schema.defect_classes:
            issues.append(LintIssue("class_roi_mismatch", f"알 수 없는 ROI 레이어: {roi}"))
            continue
        roi_idx = schema.roi_index(roi)
        num_classes = schema.num_defect_classes(roi)

        outside = (label > 0) & (roi_mask != roi_idx)
        if outside.any():
            ys, xs = np.where(outside)
            issues.append(LintIssue(
                "outside_roi",
                f"{roi}: ROI 밖 결함 라벨 {int(outside.sum())}px",
                roi=roi, location=(int(ys[0]), int(xs[0]))))

        for cls in np.unique(label):
            if cls == 0:
                continue
            if cls >= num_classes:
                issues.append(LintIssue(
                    "class_roi_mismatch",
                    f"{roi}: 스키마에 없는 클래스 인덱스 {int(cls)} "
                    f"(허용 1..{num_classes - 1})", roi=roi))
                continue
            labeled, n = ndimage.label(label == cls)
            areas = ndimage.sum_labels(label == cls, labeled, range(1, n + 1))
            tiny = int((areas <= min_area).sum())
            if tiny:
                first = int(np.argmax(areas <= min_area)) + 1
                ys, xs = np.where(labeled == first)
                issues.append(LintIssue(
                    "isolated_noise",
                    f"{roi}/{schema.defect_name(roi, int(cls))}: "
                    f"{min_area}px 이하 고립 라벨 {tiny}개 — 노이즈 여부 확인",
                    roi=roi, location=(int(ys[0]), int(xs[0]))))
    return issues
