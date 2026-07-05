"""부하 시험 모드 + 레이턴시 회귀 감시 (기획서 EVL-11/12, KPI-01/02/07).

지정 fps로 이미지를 재생(replay) 주입해 p99·드롭 여부를 판정한다.
모델/룰/드라이버 변경 후 p99가 예산을 초과하면 배포 차단 신호를 반환한다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np


@dataclass
class LoadTestResult:
    target_fps: float
    duration_s: float
    num_submitted: int
    num_completed: int
    num_dropped: int          # 데드라인(주기) 내 처리 실패 수
    num_fail_safe: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    sustained_fps: float
    budget_ms: float | None = None
    passed: bool = True
    failures: list[str] = field(default_factory=list)


class LoadTester:
    """저장 이미지 재생 기반 부하 시험 (EVL-11).

    inspect_fn(image, image_id) -> InspectionResult 형태의 콜러블이면
    파이프라인/엔진 프로세스 어느 쪽에도 적용 가능하다.
    """

    def __init__(self, inspect_fn: Callable, budget_ms: float | None = None,
                 max_drop_rate: float = 0.0):
        self.inspect_fn = inspect_fn
        self.budget_ms = budget_ms
        self.max_drop_rate = max_drop_rate

    def run(self, images: Iterable[tuple[str, np.ndarray]], fps: float,
            duration_s: float | None = None) -> LoadTestResult:
        """fps 주기로 순차 주입. 처리 시간이 주기를 넘긴 이미지는 드롭으로
        계수한다(라인 상 다음 셀 도착 전 판정 미완료 = 드롭).
        """
        interval = 1.0 / fps
        latencies: list[float] = []
        submitted = completed = dropped = fail_safe = 0
        t_start = time.perf_counter()

        pool = list(images)
        i = 0
        while True:
            if duration_s is not None and time.perf_counter() - t_start >= duration_s:
                break
            if duration_s is None and i >= len(pool):
                break
            image_id, image = pool[i % len(pool)]
            i += 1
            submitted += 1
            deadline = t_start + submitted * interval

            t0 = time.perf_counter()
            result = self.inspect_fn(image, f"{image_id}_r{i}")
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms)
            completed += 1
            if getattr(result, "fail_safe", False):
                fail_safe += 1
            now = time.perf_counter()
            if now > deadline + interval:  # 다음 주기까지 침범 → 드롭
                dropped += 1
            elif now < deadline:
                time.sleep(deadline - now)

        total_s = time.perf_counter() - t_start
        lat = sorted(latencies) or [0.0]

        def pct(q: float) -> float:
            return lat[min(len(lat) - 1, int(len(lat) * q))]

        result = LoadTestResult(
            target_fps=fps, duration_s=total_s,
            num_submitted=submitted, num_completed=completed,
            num_dropped=dropped, num_fail_safe=fail_safe,
            p50_ms=pct(0.5), p95_ms=pct(0.95), p99_ms=pct(0.99),
            mean_ms=float(np.mean(lat)),
            sustained_fps=completed / total_s if total_s > 0 else 0.0,
            budget_ms=self.budget_ms,
        )
        self._judge(result)
        return result

    def _judge(self, r: LoadTestResult) -> None:
        """합격 판정: p99 예산 + 드롭율 (EVL-12)."""
        if self.budget_ms is not None and r.p99_ms > self.budget_ms:
            r.failures.append(
                f"p99 {r.p99_ms:.1f}ms > 예산 {self.budget_ms}ms — 배포 차단 (EVL-12)")
        if r.num_submitted and r.num_dropped / r.num_submitted > self.max_drop_rate:
            r.failures.append(
                f"드롭율 {r.num_dropped}/{r.num_submitted} > 허용 {self.max_drop_rate}")
        if r.num_fail_safe:
            r.failures.append(f"fail-safe 판정 {r.num_fail_safe}건 발생 — 원인 확인 필요")
        r.passed = not r.failures


def latency_regression_check(current_p99_ms: float, budget_ms: float,
                             baseline_p99_ms: float | None = None,
                             max_increase_ratio: float = 0.1) -> tuple[bool, list[str]]:
    """레이턴시 회귀 감시 (EVL-12): 예산 초과 또는 직전 대비 급증 시 차단."""
    failures = []
    if current_p99_ms > budget_ms:
        failures.append(f"p99 {current_p99_ms:.1f}ms > 예산 {budget_ms}ms")
    if baseline_p99_ms is not None and baseline_p99_ms > 0:
        ratio = (current_p99_ms - baseline_p99_ms) / baseline_p99_ms
        if ratio > max_increase_ratio:
            failures.append(
                f"p99 회귀: {baseline_p99_ms:.1f} → {current_p99_ms:.1f}ms "
                f"(+{ratio*100:.0f}% > 허용 {max_increase_ratio*100:.0f}%)")
    return not failures, failures
