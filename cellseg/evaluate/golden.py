"""Golden Set 회귀 테스트 — 배포 게이트 (기획서 8.2 EVL-01/02/03).

확정 GT 보유 고정셋에 대해 배치 추론 + 지표 산출을 실행하고, KPI 기준과
기존 production 대비 회귀(클래스별 recall 하락 ≤ 0.2%p)를 검사한다.
게이트 미달 시 승격을 차단한다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cellseg.config.schema import ClassSchema
from cellseg.inference.pipeline import InspectionPipeline
from .metrics import aggregate_metrics, evaluate_image


@dataclass
class GateCriteria:
    """합격 게이트 기준 (EVL-03, KPI-03/04)."""
    min_recall_large: float = 0.995      # 면적 ≥10px
    min_recall_small: float = 0.97       # 2~10px
    max_fa_per_image: float = 0.05       # KPI-04
    max_recall_drop_pp: float = 0.002    # production 대비 recall 하락 ≤ 0.2%p
    max_p99_latency_ms: float | None = None


@dataclass
class GateReport:
    passed: bool
    metrics: dict
    failures: list[str] = field(default_factory=list)
    baseline_metrics: dict | None = None
    latency_summary: dict | None = None

    def to_json(self) -> str:
        return json.dumps({
            "passed": self.passed,
            "failures": self.failures,
            "metrics": self.metrics,
            "baseline_metrics": self.baseline_metrics,
            "latency_summary": self.latency_summary,
        }, indent=2, ensure_ascii=False, default=float)


class GoldenSetGate:
    """golden set = [(image_id, image, {roi: gt_label})] 목록."""

    def __init__(self, schema: ClassSchema, criteria: GateCriteria | None = None):
        self.schema = schema
        self.criteria = criteria or GateCriteria()

    def evaluate_pipeline(
        self,
        pipeline: InspectionPipeline,
        golden_items: list[tuple[str, np.ndarray, dict[str, np.ndarray]]],
        iou_threshold: float = 0.1,
    ) -> dict:
        per_image: list[dict] = []
        structural_correct = 0
        structural_total = 0
        for image_id, image, gt in golden_items:
            res = pipeline.inspect(image, image_id)
            for roi, label in gt.items():
                if roi == "__structural__":
                    structural_total += 1
                    expected = set(label if isinstance(label, (list, set)) else [])
                    found = set(res.structural.defects if res.structural else [])
                    if expected == found:
                        structural_correct += 1
                    continue
                per_image.append(evaluate_image(
                    label, res.instances, self.schema, roi, iou_threshold))
        metrics = aggregate_metrics(per_image, self.schema)
        if structural_total:
            metrics["structural_accuracy"] = structural_correct / structural_total
        metrics["latency"] = pipeline.profiler.summary()
        return metrics

    def check(self, metrics: dict, baseline_metrics: dict | None = None) -> GateReport:
        c = self.criteria
        failures: list[str] = []

        def _get(m, k):
            v = m.get(k)
            return v if v is not None else None

        small = _get(metrics, "recall_2_10px")
        if small is not None and small < c.min_recall_small:
            failures.append(f"recall(2-10px) {small:.4f} < {c.min_recall_small} (KPI-03)")
        for key in ("recall_10_100px", "recall_100_1000px"):
            v = _get(metrics, key)
            if v is not None and v < c.min_recall_large:
                failures.append(f"{key} {v:.4f} < {c.min_recall_large} (KPI-03)")
        fa = _get(metrics, "fa_per_image")
        if fa is not None and fa > c.max_fa_per_image:
            failures.append(f"FA/image {fa:.4f} > {c.max_fa_per_image} (KPI-04)")

        # 회귀 방지: production 대비 recall 하락
        if baseline_metrics:
            for key in ("instance_recall", "recall_2_10px", "recall_10_100px", "recall_100_1000px"):
                new, old = _get(metrics, key), _get(baseline_metrics, key)
                if new is not None and old is not None and old - new > c.max_recall_drop_pp:
                    failures.append(
                        f"{key} 회귀: {old:.4f} → {new:.4f} (하락 {(old-new)*100:.2f}%p > "
                        f"{c.max_recall_drop_pp*100:.1f}%p 허용)")

        if c.max_p99_latency_ms is not None:
            p99 = metrics.get("latency", {}).get("p99_ms")
            if p99 is not None and p99 > c.max_p99_latency_ms:
                failures.append(f"p99 {p99:.1f}ms > 예산 {c.max_p99_latency_ms}ms (EVL-12)")

        return GateReport(passed=not failures, metrics=metrics,
                          failures=failures, baseline_metrics=baseline_metrics,
                          latency_summary=metrics.get("latency"))

    def run(self, pipeline: InspectionPipeline, golden_items, baseline_metrics=None,
            report_path: str | Path | None = None) -> GateReport:
        metrics = self.evaluate_pipeline(pipeline, golden_items)
        report = self.check(metrics, baseline_metrics)
        if report_path:
            Path(report_path).write_text(report.to_json(), encoding="utf-8")
        return report
