"""배치 추론 (기획서 6.3 BAT-01..05).

온라인과 동일한 파이프라인 코어를 재사용하되 지연 제약 없이 일괄 처리한다.
threshold 스윕(BAT-03), 진행률, 결과 요약 리포트(BAT-04)를 제공한다.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .pipeline import InspectionPipeline, InspectionResult
from .blob import extract_instances


class BatchInferenceRunner:
    def __init__(self, pipeline: InspectionPipeline, out_dir: str | Path | None = None):
        self.pipeline = pipeline
        self.out_dir = Path(out_dir) if out_dir else None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        source: Iterable[tuple[str, np.ndarray]],
        progress: Callable[[int, str], None] | None = None,
    ) -> list[InspectionResult]:
        results: list[InspectionResult] = []
        for i, (image_id, image) in enumerate(source):
            res = self.pipeline.inspect(image, image_id)
            results.append(res)
            if self.out_dir:  # 결과 기록기 (INF-08의 오프라인 버전)
                (self.out_dir / f"{image_id}.json").write_text(
                    json.dumps(res.to_record(), ensure_ascii=False, default=float),
                    encoding="utf-8")
            if progress:
                progress(i + 1, image_id)
        return results

    def threshold_sweep(
        self,
        source: Iterable[tuple[str, np.ndarray]],
        thresholds: list[float],
    ) -> dict[float, list[InspectionResult]]:
        """동일 확률맵에 대해 threshold별 판정 결과 산출 (BAT-03).

        파이프라인을 keep_prob_maps 모드로 실행해 확률맵을 재사용한다.
        """
        keep_prev = self.pipeline.keep_prob_maps
        self.pipeline.keep_prob_maps = True
        sweep: dict[float, list[InspectionResult]] = {t: [] for t in thresholds}
        try:
            for image_id, image in source:
                base = self.pipeline.inspect(image, image_id)
                for th in thresholds:
                    instances = []
                    for roi, (canvas, offset) in (base.prob_maps or {}).items():
                        instances += extract_instances(
                            canvas, roi, self.pipeline.schema.defect_classes[roi],
                            score_threshold=th, offset=offset)
                    verdict, reasons = self.pipeline.rules.judge(instances, base.structural)
                    sweep[th].append(InspectionResult(
                        image_id=image_id, verdict=verdict, instances=instances,
                        structural=base.structural, reasons=reasons))
        finally:
            self.pipeline.keep_prob_maps = keep_prev
        return sweep

    @staticmethod
    def summarize(results: list[InspectionResult]) -> dict:
        """GT 없는 대상용 요약: 판정 분포·결함 Pareto (BAT-04)."""
        verdicts = Counter(r.verdict for r in results)
        defects = Counter(i.defect_class for r in results for i in r.instances)
        return {
            "num_images": len(results),
            "verdicts": dict(verdicts),
            "defect_pareto": defects.most_common(),
            "fail_safe_count": sum(1 for r in results if r.fail_safe),
        }
