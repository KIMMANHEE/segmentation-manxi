"""판정 룰 엔진 (기획서 INF-06/07, 14.1, 설계 원칙 2).

모델은 확률맵/마스크만 출력하고, NG/OK 판정은 이 룰 엔진이 담당한다.
룰 테이블은 YAML/JSON으로 편집·버전 관리되며 변경에 재학습이 필요 없다.
판정 근거(RES-17)를 인스턴스별로 기록한다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .blob import DefectInstance
from .structure import StructuralJudgment

VERDICT_ORDER = {"OK": 0, "RECHECK": 1, "NG": 2}


@dataclass
class Rule:
    roi: str
    defect_class: str
    verdict: str = "NG"
    score_th: float = 0.5
    min_area_px: int = 1
    max_area_px: int | None = None
    count_th: int = 1
    structural: bool = False
    shape: dict = field(default_factory=dict)  # 예: {min_elongation: 3.0}

    def matches_instance(self, inst: DefectInstance) -> bool:
        """인스턴스가 이 룰의 결함 조건을 충족하는지 (count 집계 대상인지).

        roi="*"는 전 ROI 공통 룰 (예: unknown_anomaly → 재검, MDL-10a).
        """
        if self.roi not in ("*", inst.roi) or inst.defect_class != self.defect_class:
            return False
        if not self.structural:
            if inst.score_max < self.score_th:
                return False
            if inst.area_px < self.min_area_px:
                return False
            if self.max_area_px is not None and inst.area_px > self.max_area_px:
                return False
            min_elong = self.shape.get("min_elongation")
            if min_elong is not None and inst.elongation < min_elong:
                return False
        return True

    def reason_for(self, inst: DefectInstance) -> str:
        """판정 근거 문자열 (RES-17)."""
        if self.structural:
            return f"{self.defect_class}: 구조 판정 → {self.verdict}"
        return (f"{self.defect_class}: area {inst.area_px}px ≥ min {self.min_area_px}, "
                f"score {inst.score_max:.2f} ≥ {self.score_th} → {self.verdict}")


@dataclass
class RuleTable:
    version: int
    rules: list[Rule]
    default_verdict: str = "OK"
    fail_safe_verdict: str = "RECHECK"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RuleTable":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            version=int(raw.get("version", 1)),
            rules=[Rule(**r) for r in raw["rules"]],
            default_verdict=raw.get("default_verdict", "OK"),
            fail_safe_verdict=raw.get("fail_safe_verdict", "RECHECK"),
        )

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "default_verdict": self.default_verdict,
            "fail_safe_verdict": self.fail_safe_verdict,
            "rules": [vars(r) for r in self.rules],
        }


class RuleEngine:
    """룰 테이블 적용 + 버전 관리·변경 감사 이력 (INF-06)."""

    def __init__(self, table: RuleTable, audit_log: str | Path | None = None):
        self.table = table
        self.audit_log = Path(audit_log) if audit_log else None
        # per-class threshold 프로파일(INF-07): blob 추출 단계에 넘겨 pre-filter
        self.class_thresholds = {
            (r.roi, r.defect_class): r.score_th for r in table.rules if not r.structural}

    def update_table(self, new_table: RuleTable, author: str, reason: str) -> None:
        """룰 즉시 적용 (모델 재로드 불필요) + 변경 이력 감사."""
        if self.audit_log:
            self.audit_log.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "at": datetime.now(timezone.utc).isoformat(),
                    "author": author,
                    "reason": reason,
                    "from_version": self.table.version,
                    "to_version": new_table.version,
                }, ensure_ascii=False) + "\n")
        self.table = new_table
        self.class_thresholds = {
            (r.roi, r.defect_class): r.score_th for r in new_table.rules if not r.structural}

    def judge(
        self,
        instances: list[DefectInstance],
        structural: StructuralJudgment | None = None,
    ) -> tuple[str, list[dict]]:
        """(최종 판정, 인스턴스별 판정 근거 목록) 반환.

        여러 룰이 겹치면 가장 엄격한 판정(NG > RECHECK > OK)이 우선한다.
        """
        verdict = self.table.default_verdict
        reasons: list[dict] = []

        # 구조 판정 (Stage 1 기하 기반)
        if structural:
            for name in structural.defects:
                rule = next((r for r in self.table.rules
                             if r.structural and r.defect_class == name), None)
                if rule:
                    verdict = _stricter(verdict, rule.verdict)
                    reasons.append({"defect_class": name, "roi": rule.roi,
                                    "structural": True,
                                    "reason": f"{name}: 구조 판정 → {rule.verdict}",
                                    "verdict": rule.verdict})

        # 픽셀 결함: 룰별로 매칭 인스턴스 수 집계 → count_th 이상이면 발동
        for rule in self.table.rules:
            if rule.structural:
                continue
            matched = [i for i in instances if rule.matches_instance(i)]
            if len(matched) >= rule.count_th:
                verdict = _stricter(verdict, rule.verdict)
                for inst in matched:
                    reasons.append({"defect_class": inst.defect_class, "roi": inst.roi,
                                    "structural": False,
                                    "reason": rule.reason_for(inst),
                                    "verdict": rule.verdict,
                                    "bbox": inst.bbox, "area_px": inst.area_px,
                                    "score_max": inst.score_max})
        return verdict, reasons


def _stricter(a: str, b: str) -> str:
    return a if VERDICT_ORDER.get(a, 0) >= VERDICT_ORDER.get(b, 0) else b
