"""3-스레드 파이프라인 러너 (기획서 3.2, INF-05).

수신 스레드 / 추론 스레드 / 출력 스레드로 구성해 이미지 i의 출력(판정 신호·
DB 기록)과 이미지 i+1의 수신·추론을 중첩한다. torch 연산은 GIL을 해제하므로
CPU에서도 수신 디코드와 추론이 실제로 겹친다. GPU에서는 멀티스트림(CUDA)
중첩의 host 측 구조에 해당한다.

출력 콜백(on_result)은 TCP 판정 신호(≤1ms 목표)와 비동기 결과 기록(INF-08)을
연결하는 지점이다. 판정 신호를 먼저, 무거운 기록은 뒤에 배치할 것.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .pipeline import InspectionPipeline, InspectionResult

_SENTINEL = object()


@dataclass
class RunnerStats:
    received: int = 0
    inspected: int = 0
    emitted: int = 0
    dropped_on_backpressure: int = 0
    started_at: float = field(default_factory=time.monotonic)

    @property
    def throughput_fps(self) -> float:
        elapsed = time.monotonic() - self.started_at
        return self.emitted / elapsed if elapsed > 0 else 0.0


class ThreadedPipelineRunner:
    """수신 → 추론 → 출력 3단 파이프라인.

    - in_queue/out_queue 깊이로 버스트를 흡수한다 (KPI-02 버스트 대응 큐)
    - backpressure 정책: 수신 큐가 가득 차면 block(기본) 또는 drop_oldest
      (drop 시 해당 이미지는 fail-safe 판정으로 출력 — 무판정 금지)
    """

    def __init__(
        self,
        pipeline: InspectionPipeline,
        on_result: Callable[[InspectionResult], None],
        *,
        queue_size: int = 8,
        backpressure: str = "block",   # block | drop_oldest
    ):
        self.pipeline = pipeline
        self.on_result = on_result
        self.backpressure = backpressure
        self.in_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self.out_queue: queue.Queue = queue.Queue(maxsize=queue_size * 2)
        self.stats = RunnerStats()
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()

    # --- 단계별 스레드 본체 ---
    def _receiver(self, source: Iterable[tuple[str, np.ndarray]]) -> None:
        try:
            for image_id, image in source:
                if self._stop.is_set():
                    break
                self.stats.received += 1
                if self.backpressure == "drop_oldest":
                    while True:
                        try:
                            self.in_queue.put_nowait((image_id, image))
                            break
                        except queue.Full:
                            try:
                                old_id, _ = self.in_queue.get_nowait()
                                self.stats.dropped_on_backpressure += 1
                                # 드롭된 이미지도 판정은 출력 (fail-safe, SYS-02)
                                self.out_queue.put(InspectionResult(
                                    image_id=old_id,
                                    verdict=self.pipeline.fail_safe_verdict,
                                    fail_safe=True,
                                    error="backpressure drop (수신 큐 포화)"))
                            except queue.Empty:
                                pass
                else:
                    self.in_queue.put((image_id, image))
        finally:
            self.in_queue.put(_SENTINEL)

    def _inferencer(self) -> None:
        while True:
            item = self.in_queue.get()
            if item is _SENTINEL or self._stop.is_set():
                break
            image_id, image = item
            result = self.pipeline.inspect(image, image_id)
            self.stats.inspected += 1
            self.out_queue.put(result)
        self.out_queue.put(_SENTINEL)

    def _emitter(self) -> None:
        while True:
            item = self.out_queue.get()
            if item is _SENTINEL:
                break
            try:
                self.on_result(item)
            except Exception:
                pass  # 출력 콜백 오류가 검사 경로를 죽이지 않게 (INF-08)
            self.stats.emitted += 1

    # --- 실행 ---
    def run(self, source: Iterable[tuple[str, np.ndarray]],
            timeout: float | None = None) -> RunnerStats:
        """source 소진까지 동기 실행 (배치/시뮬레이션 재생용)."""
        self.stats = RunnerStats()
        self._stop.clear()
        threads = [
            threading.Thread(target=self._receiver, args=(source,), daemon=True),
            threading.Thread(target=self._inferencer, daemon=True),
            threading.Thread(target=self._emitter, daemon=True),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=timeout)
        return self.stats

    def start(self, source: Iterable[tuple[str, np.ndarray]]) -> None:
        """비동기 시작 (FolderWatchSource 등 무한 소스용). stop()으로 종료."""
        self.stats = RunnerStats()
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._receiver, args=(source,), daemon=True),
            threading.Thread(target=self._inferencer, daemon=True),
            threading.Thread(target=self._emitter, daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=timeout)
