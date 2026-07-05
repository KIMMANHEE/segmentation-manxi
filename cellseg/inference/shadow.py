"""Shadow 모델 슬롯 + A/B 평가 자동화 (기획서 INF-11, MDL-07).

production 외 1개 모델(shadow)을 병렬 실행하되 판정에는 반영하지 않고
결과만 기록한다. 레이턴시 여유 내에서만 활성화되도록 가드를 두며,
기록된 쌍으로 기간별 자동 리포트(판정 불일치 목록, 클래스별 검출 차이,
레이턴시 비교)를 생성한다. 불일치 케이스는 리뷰 큐 후보다.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from cellseg.models.base import BaseSegModel
from .pipeline import InspectionPipeline, InspectionResult


@dataclass
class ShadowRecord:
    image_id: str
    production_verdict: str
    shadow_verdict: str
    production_classes: dict[str, int]
    shadow_classes: dict[str, int]
    production_latency_ms: float
    shadow_latency_ms: float
    at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def disagree(self) -> bool:
        return self.production_verdict != self.shadow_verdict


class ShadowRunner:
    """production 파이프라인에 shadow Stage 2 모델을 병렬 구동한다.

    사용: runner.inspect(image, id) — production 결과를 반환하고 shadow는
    기록만 한다. 판정 신호는 항상 production 기준(INF-11).
    """

    def __init__(self, pipeline: InspectionPipeline,
                 shadow_model: BaseSegModel, shadow_version: str,
                 log_path: str | Path | None = None,
                 latency_guard_ms: float | None = None):
        """latency_guard_ms: production+shadow 합산 시간이 이를 초과하면
        shadow를 자동 비활성화한다 (레이턴시 여유 내에서만 활성화 가드)."""
        from .backends import wrap_backend
        self.pipeline = pipeline
        self.shadow_model = wrap_backend(shadow_model, pipeline.device)
        self.shadow_version = shadow_version
        self.latency_guard_ms = latency_guard_ms
        self.log_path = Path(log_path) if log_path else None
        self.records: list[ShadowRecord] = []
        self.active = True
        self._guard_trips = 0

    def _run_shadow(self, image: np.ndarray, image_id: str) -> tuple[InspectionResult, float]:
        """shadow 모델로 동일 이미지 검사 (원자적 스왑 후 복원)."""
        prod_model = self.pipeline.m2
        prod_version = self.pipeline.model_version
        t0 = time.perf_counter()
        try:
            self.pipeline.m2 = self.shadow_model
            self.pipeline.model_version = self.shadow_version
            result = self.pipeline.inspect(image, image_id, record_latency=False)
        finally:
            self.pipeline.m2 = prod_model
            self.pipeline.model_version = prod_version
        return result, (time.perf_counter() - t0) * 1000

    def inspect(self, image: np.ndarray, image_id: str = "unknown") -> InspectionResult:
        prod = self.pipeline.inspect(image, image_id)
        if not self.active:
            return prod
        shadow, shadow_ms = self._run_shadow(image, image_id)

        rec = ShadowRecord(
            image_id=image_id,
            production_verdict=prod.verdict,
            shadow_verdict=shadow.verdict,
            production_classes=dict(Counter(i.defect_class for i in prod.instances)),
            shadow_classes=dict(Counter(i.defect_class for i in shadow.instances)),
            production_latency_ms=prod.latency_ms.get("total", 0.0),
            shadow_latency_ms=shadow_ms,
        )
        self.records.append(rec)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(vars(rec), ensure_ascii=False, default=float) + "\n")

        # 레이턴시 가드: 초과가 반복되면 shadow 비활성화
        if self.latency_guard_ms is not None:
            if rec.production_latency_ms + rec.shadow_latency_ms > self.latency_guard_ms:
                self._guard_trips += 1
                if self._guard_trips >= 3:
                    self.active = False
            else:
                self._guard_trips = 0
        return prod

    # --- A/B 리포트 (MDL-07) ---
    def report(self) -> dict:
        recs = self.records
        if not recs:
            return {"num_images": 0}
        disagreements = [r for r in recs if r.disagree]
        prod_counts: Counter = Counter()
        shadow_counts: Counter = Counter()
        for r in recs:
            prod_counts.update(r.production_classes)
            shadow_counts.update(r.shadow_classes)
        classes = sorted(set(prod_counts) | set(shadow_counts))
        return {
            "num_images": len(recs),
            "shadow_version": self.shadow_version,
            "shadow_active": self.active,
            "disagreement_rate": len(disagreements) / len(recs),
            "disagreements": [  # 리뷰 큐 후보 (이미지 링크)
                {"image_id": r.image_id, "production": r.production_verdict,
                 "shadow": r.shadow_verdict} for r in disagreements],
            "class_detection_diff": {
                c: {"production": prod_counts.get(c, 0), "shadow": shadow_counts.get(c, 0),
                    "diff": shadow_counts.get(c, 0) - prod_counts.get(c, 0)}
                for c in classes},
            "latency": {
                "production_mean_ms": float(np.mean([r.production_latency_ms for r in recs])),
                "shadow_mean_ms": float(np.mean([r.shadow_latency_ms for r in recs])),
            },
        }

    @staticmethod
    def report_from_log(log_path: str | Path) -> dict:
        """기록 파일에서 기간별 리포트 재생성 (오프라인 분석)."""
        runner = ShadowRunner.__new__(ShadowRunner)
        runner.records = []
        runner.shadow_version = "unknown"
        runner.active = True
        for line in Path(log_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                runner.records.append(ShadowRecord(**d))
        return runner.report()
