"""운영 알람 (기획서 7.1 RES-03).

연속 NG N회, 과검(NG율) 급증 관리도, 레이턴시 예산 초과, 엔진 헬스 이상을
감시해 활성 알람 목록을 유지한다. 화면(대시보드)과 API로 노출되며,
메신저/이메일 발송은 notify 콜백 확장점으로 연결한다.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Alarm:
    kind: str
    message: str
    at: float = field(default_factory=time.time)


class AlarmMonitor:
    def __init__(self, *,
                 consecutive_ng_threshold: int = 5,
                 ng_rate_window: int = 50,
                 ng_rate_threshold: float = 0.5,
                 latency_budget_ms: float | None = None,
                 notify: Callable[[Alarm], None] | None = None):
        self.consecutive_ng_threshold = consecutive_ng_threshold
        self.ng_rate_window = ng_rate_window
        self.ng_rate_threshold = ng_rate_threshold
        self.latency_budget_ms = latency_budget_ms
        self.notify = notify
        self._consecutive_ng = 0
        self._recent: deque[str] = deque(maxlen=ng_rate_window)
        self.active: list[Alarm] = []

    def _raise(self, kind: str, message: str) -> None:
        # 같은 종류 알람은 활성 1개만 유지
        if any(a.kind == kind for a in self.active):
            return
        alarm = Alarm(kind, message)
        self.active.append(alarm)
        if self.notify:
            self.notify(alarm)

    def clear(self, kind: str | None = None) -> None:
        self.active = [] if kind is None else [a for a in self.active if a.kind != kind]

    def on_inspection(self, verdict: str, latency_total_ms: float | None = None) -> None:
        self._recent.append(verdict)
        if verdict == "NG":
            self._consecutive_ng += 1
            if self._consecutive_ng >= self.consecutive_ng_threshold:
                self._raise("consecutive_ng",
                            f"연속 NG {self._consecutive_ng}회 — 공정/조명 점검 필요")
        else:
            self._consecutive_ng = 0
            self.clear("consecutive_ng")

        if len(self._recent) >= self.ng_rate_window:
            rate = sum(1 for v in self._recent if v == "NG") / len(self._recent)
            if rate >= self.ng_rate_threshold:
                self._raise("ng_rate",
                            f"NG율 급증: 최근 {len(self._recent)}장 중 {rate:.0%} — 과검 여부 확인")
            else:
                self.clear("ng_rate")

        if (self.latency_budget_ms is not None and latency_total_ms is not None
                and latency_total_ms > self.latency_budget_ms):
            self._raise("latency",
                        f"레이턴시 {latency_total_ms:.0f}ms > 예산 {self.latency_budget_ms:.0f}ms")

    def on_health(self, health: dict) -> None:
        if not health.get("alive", True):
            self._raise("engine_down", "검사 엔진 프로세스 다운 — 워치독 복구 대기")
        else:
            self.clear("engine_down")
        if health.get("restart_count", 0) > 0 and health.get("last_restart_s"):
            if health["last_restart_s"] > 10:
                self._raise("slow_recovery",
                            f"엔진 복구 {health['last_restart_s']:.1f}s > 10s (SYS-01)")

    def snapshot(self) -> list[dict]:
        return [{"kind": a.kind, "message": a.message, "at": a.at} for a in self.active]
