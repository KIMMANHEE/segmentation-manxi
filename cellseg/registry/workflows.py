"""신규 클래스/신규 제품 워크플로 (기획서 MDL-08, MDL-09).

- ClassAdditionWorkflow: 신규 결함 클래스 추가 6단계 체크리스트 실행기 —
  스키마 추가 → 라벨 가이드 → 라벨링 캠페인 → head 확장 재학습(warm-start)
  → 룰 테이블 행 추가 → 회귀 게이트. 각 단계 완료를 기록·검증한다.
- OnboardingWizard: 신규 셀 기종 온보딩 — 클래스×크기구간 샘플 수집 목표
  매트릭스 제시, 수집 진행률 대시보드 데이터.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from cellseg.config.schema import ClassSchema


# ---------------------------------------------------------------- MDL-08
CLASS_ADDITION_STEPS = [
    "schema_added",        # ① 클래스 스키마(설정) 추가
    "label_guide",         # ② 라벨 가이드 등록 (LBL-07)
    "labeling_campaign",   # ③ 해당 클래스 라벨링 캠페인 (큐 발행)
    "head_expanded",       # ④ head 출력 채널 확장 재학습 (warm-start)
    "rule_added",          # ⑤ 룰 테이블에 신규 클래스 행 추가
    "regression_passed",   # ⑥ Golden Set 회귀 게이트 통과
]


class ClassAdditionWorkflow:
    """신규 결함 클래스 추가 체크리스트 (MDL-08). JSON 파일로 영속."""

    def __init__(self, path: str | Path, roi: str, class_name: str):
        self.path = Path(path)
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.state = {"roi": roi, "class_name": class_name,
                          "created_at": datetime.now(timezone.utc).isoformat(),
                          "steps": {s: None for s in CLASS_ADDITION_STEPS}}
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False),
                             encoding="utf-8")

    def complete_step(self, step: str, *, actor: str, note: str = "",
                      evidence: dict | None = None) -> dict:
        """단계 완료 기록. 순서 강제: 앞 단계가 미완이면 거부."""
        if step not in CLASS_ADDITION_STEPS:
            raise ValueError(f"알 수 없는 단계: {step}")
        idx = CLASS_ADDITION_STEPS.index(step)
        for prev in CLASS_ADDITION_STEPS[:idx]:
            if self.state["steps"][prev] is None:
                raise ValueError(f"선행 단계 미완료: {prev} (MDL-08 순서 강제)")
        self.state["steps"][step] = {
            "actor": actor, "note": note, "evidence": evidence or {},
            "at": datetime.now(timezone.utc).isoformat()}
        self._save()
        return self.state

    def verify_schema(self, schema: ClassSchema) -> bool:
        """① 검증: 스키마에 실제로 클래스가 존재하는지."""
        return self.state["class_name"] in schema.defect_classes.get(
            self.state["roi"], [])

    def verify_rule(self, rule_table) -> bool:
        """⑤ 검증: 룰 테이블에 신규 클래스 행이 있는지."""
        return any(r.roi == self.state["roi"]
                   and r.defect_class == self.state["class_name"]
                   for r in rule_table.rules)

    @property
    def progress(self) -> dict:
        done = sum(1 for v in self.state["steps"].values() if v)
        return {"roi": self.state["roi"], "class_name": self.state["class_name"],
                "done": done, "total": len(CLASS_ADDITION_STEPS),
                "next_step": next((s for s in CLASS_ADDITION_STEPS
                                   if self.state["steps"][s] is None), None),
                "completed": self.state["steps"]}


# ---------------------------------------------------------------- MDL-09
@dataclass
class CollectionTarget:
    roi: str
    defect_class: str
    size_bin: str
    target: int
    collected: int = 0

    @property
    def done(self) -> bool:
        return self.collected >= self.target


class OnboardingWizard:
    """신규 제품(기종) 온보딩 (MDL-09).

    등록 시 클래스×크기구간 샘플 수집 목표 매트릭스를 생성하고,
    수집 실적을 기록해 온보딩 진행률을 제공한다. ROI 파인튜닝·pre-label
    루프는 기존 Trainer(TRN-17)/배치 pre-label(LBL-04)을 그대로 사용한다.
    """

    def __init__(self, path: str | Path, product_id: str, schema: ClassSchema,
                 per_bin_target: int = 30, structural_target: int = 50):
        self.path = Path(path)
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            targets = []
            for roi, classes in schema.defect_classes.items():
                for cls in classes:
                    for b in schema.size_bins:
                        targets.append({"roi": roi, "defect_class": cls,
                                        "size_bin": b.name,
                                        "target": per_bin_target, "collected": 0})
            for roi, classes in schema.structural_defects.items():
                for cls in classes:
                    targets.append({"roi": roi, "defect_class": cls,
                                    "size_bin": "structural",
                                    "target": structural_target, "collected": 0})
            self.state = {
                "product_id": product_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "targets": targets,
                "milestones": {"roi_labels": 0, "m1_finetuned": False,
                               "prelabel_loop_started": False},
            }
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False),
                             encoding="utf-8")

    def record_samples(self, roi: str, defect_class: str, size_bin: str,
                       count: int = 1) -> None:
        for t in self.state["targets"]:
            if (t["roi"], t["defect_class"], t["size_bin"]) == (roi, defect_class, size_bin):
                t["collected"] += count
                self._save()
                return
        raise KeyError(f"목표 매트릭스에 없음: {roi}/{defect_class}/{size_bin}")

    def record_from_statistics(self, stats: dict, schema: ClassSchema) -> None:
        """클래스 통계(DST-03 class_statistics 출력)로 일괄 반영."""
        for cls, s in stats.items():
            for bin_name, n in s.get("size_bins", {}).items():
                for t in self.state["targets"]:
                    if t["defect_class"] == cls and t["size_bin"] == bin_name:
                        t["collected"] += n
        self._save()

    def set_milestone(self, name: str, value=True) -> None:
        self.state["milestones"][name] = value
        self._save()

    @property
    def progress(self) -> dict:
        targets = self.state["targets"]
        done = sum(1 for t in targets if t["collected"] >= t["target"])
        short = sorted((t for t in targets if t["collected"] < t["target"]),
                       key=lambda t: t["collected"] / max(1, t["target"]))
        return {
            "product_id": self.state["product_id"],
            "cells_done": done, "cells_total": len(targets),
            "ratio": done / max(1, len(targets)),
            "milestones": self.state["milestones"],
            # 부족 셀 상위: 라벨링 캠페인 우선순위 (부족 클래스 하이라이트)
            "most_needed": [
                {"roi": t["roi"], "class": t["defect_class"], "bin": t["size_bin"],
                 "collected": t["collected"], "target": t["target"]}
                for t in short[:10]],
        }
