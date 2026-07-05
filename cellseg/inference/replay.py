"""재현 추론 (기획서 INF-12).

임의 과거 이미지에 대해 "당시 모델 + 당시 룰"로 재실행하여 판정을 재현한다
(고객 클레임 대응). 검사 기록(DB)의 model_version_id/rule_version_id로
레지스트리의 체크포인트와 룰 버전 스냅샷을 복원한다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from cellseg.config.schema import ClassSchema
from cellseg.registry.model_registry import ModelVersionRegistry

from .pipeline import InspectionPipeline, InspectionResult
from .rules import Rule, RuleEngine, RuleTable


@dataclass
class ReplayReport:
    inspection_id: int
    original_verdict: str
    replayed_verdict: str
    model_version: str
    rule_version: int
    reproduced: bool
    result: InspectionResult


class ReplayService:
    """과거 검사 재현.

    build_stage2(model_name) -> BaseSegModel: 아키텍처 인스턴스 생성 콜백.
    (하이퍼파라미터는 레지스트리 engine_meta 또는 실험 config에서 복원)
    """

    def __init__(self, db, registry: ModelVersionRegistry, schema: ClassSchema,
                 cfg: dict, stage1_model, build_stage2: Callable[[str], "BaseSegModel"],  # noqa: F821
                 device: str | None = None):
        self.db = db
        self.registry = registry
        self.schema = schema
        self.cfg = cfg
        self.stage1_model = stage1_model
        self.build_stage2 = build_stage2
        self.device = device

    def _restore_rules(self, rule_version: int) -> RuleTable:
        row = self.db.get_rule_version(rule_version)
        if row is None:
            raise LookupError(f"룰 버전 스냅샷 없음: v{rule_version}")
        raw = json.loads(row["table_json"])
        return RuleTable(
            version=int(raw["version"]),
            rules=[Rule(**r) for r in raw["rules"]],
            default_verdict=raw.get("default_verdict", "OK"),
            fail_safe_verdict=raw.get("fail_safe_verdict", "RECHECK"),
        )

    def _restore_stage2(self, model_version_id: str):
        rec = self.registry.get(model_version_id)
        model = self.build_stage2(rec["model_name"])
        if rec.get("ckpt_path"):
            state = torch.load(rec["ckpt_path"], map_location="cpu", weights_only=True)
            model.load_state_dict(state.get("model", state))
        return model

    def replay(self, inspection_id: int, image: np.ndarray) -> ReplayReport:
        row = self.db.get_inspection(inspection_id)
        if row is None:
            raise LookupError(f"검사 기록 없음: id={inspection_id}")
        model_version = row["model_version_id"]
        rule_version = int(row["rule_version_id"])

        table = self._restore_rules(rule_version)
        m2 = self._restore_stage2(model_version)
        pipeline = InspectionPipeline(
            self.stage1_model, m2, self.schema, RuleEngine(table),
            self.cfg, device=self.device, model_version=model_version)
        result = pipeline.inspect(image, row["image_id"])
        return ReplayReport(
            inspection_id=inspection_id,
            original_verdict=row["verdict"],
            replayed_verdict=result.verdict,
            model_version=model_version,
            rule_version=rule_version,
            reproduced=(result.verdict == row["verdict"]),
            result=result,
        )
