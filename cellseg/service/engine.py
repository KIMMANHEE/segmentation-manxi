"""검사 엔진 프로세스 분리 + 워치독 (기획서 3.2, SYS-01, INF-09/10).

Inference Engine을 UI/Service와 별도 프로세스로 상주시키고, 제어 명령
(검사 요청, 모델 교체, 룰 갱신, 헬스비트)만 큐 채널로 주고받는다.
UI가 죽어도 검사는 계속되며, 엔진 프로세스가 죽으면 워치독이 10s 내
자동 재기동 + 직전 모델 자동 재로드한다. 재기동 중 요청은 fail-safe
판정으로 응답해 "판정 미출력" 상태를 없앤다.

프로덕션에서는 큐 채널을 ZeroMQ/gRPC로 교체하는 확장점이며, 프로토콜
(dict 명령/응답)은 동일하게 유지한다.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time
import traceback
from typing import Any, Callable

import numpy as np

# 파이프라인 팩토리: 자식 프로세스에서 실행되므로 모듈 수준 picklable 콜러블이어야 한다.
PipelineFactory = Callable[[dict], "InspectionPipeline"]  # noqa: F821


def _engine_main(factory: PipelineFactory, factory_kwargs: dict,
                 req_q: mp.Queue, res_q: mp.Queue) -> None:
    """엔진 프로세스 본체: 파이프라인 로드 → 명령 루프."""
    try:
        # fork된 자식에서 부모의 OpenMP 스레드풀 상태를 물려받으면 첫 병렬
        # 연산이 데드락될 수 있다 → 자식은 단일 스레드로 고정(fork-safe).
        # 프로덕션(부팅 시 spawn 기동)에서는 num_threads를 config로 조정한다.
        import torch
        torch.set_num_threads(int(factory_kwargs.get("num_threads", 1)))
        pipeline = factory(factory_kwargs)
        res_q.put({"type": "ready"})
    except Exception:
        res_q.put({"type": "fatal", "error": traceback.format_exc()})
        return

    while True:
        msg = req_q.get()
        cmd = msg.get("cmd")
        req_id = msg.get("req_id")
        try:
            if cmd == "stop":
                res_q.put({"type": "stopped", "req_id": req_id})
                return
            if cmd == "inspect":
                image = np.frombuffer(msg["data"], dtype=np.uint8).reshape(msg["shape"])
                result = pipeline.inspect(image, msg["image_id"])
                res_q.put({"type": "result", "req_id": req_id,
                           "record": result.to_record()})
            elif cmd == "update_rules":
                from cellseg.inference.rules import Rule, RuleTable
                table = RuleTable(version=msg["version"],
                                  rules=[Rule(**r) for r in msg["rules"]],
                                  default_verdict=msg.get("default_verdict", "OK"),
                                  fail_safe_verdict=msg.get("fail_safe_verdict", "RECHECK"))
                pipeline.rules.update_table(table, msg.get("author", "engine"),
                                            msg.get("reason", ""))
                res_q.put({"type": "ok", "req_id": req_id})
            elif cmd == "health":
                res_q.put({"type": "health", "req_id": req_id,
                           "data": {
                               "latency": pipeline.profiler.summary(),
                               "model_version": pipeline.model_version,
                               "rule_version": pipeline.rules.table.version,
                           }})
            elif cmd == "crash":  # 시험용: 워치독 복구 검증 (부하/72h 시험 시나리오)
                raise SystemExit(1)
            else:
                res_q.put({"type": "error", "req_id": req_id,
                           "error": f"알 수 없는 명령: {cmd}"})
        except SystemExit:
            raise
        except Exception:
            res_q.put({"type": "error", "req_id": req_id,
                       "error": traceback.format_exc()})


class EngineSupervisor:
    """엔진 프로세스 기동/감시/재기동 + 동기 요청 API.

    - inspect(): 타임아웃/엔진 다운 시 fail-safe 판정 반환 (SYS-02)
    - 워치독 스레드: 프로세스 사망 감지 → restart_timeout_s 내 재기동 (SYS-01)
    """

    def __init__(self, factory: PipelineFactory, factory_kwargs: dict,
                 *, fail_safe_verdict: str = "RECHECK",
                 request_timeout_s: float = 30.0,
                 watchdog_interval_s: float = 0.5,
                 mp_context: str | None = None):
        # 시작 방식 선택:
        # - GPU: 부모가 CUDA를 초기화한 뒤 fork하면 자식에서 CUDA 재초기화가
        #   불가하므로("Cannot re-initialize CUDA in forked subprocess") spawn 필수.
        # - CPU: fork가 부모의 로드된 모듈을 상속해 재기동이 수 초 내로 끝난다
        #   (SYS-01의 10s 목표). spawn은 torch 재임포트로 재기동이 느리다.
        if mp_context is None:
            try:
                import torch
                cuda_available = torch.cuda.is_available()
            except Exception:
                cuda_available = False
            if cuda_available:
                mp_context = "spawn"
            else:
                mp_context = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        self.mp_context = mp_context
        self.factory = factory
        self.factory_kwargs = factory_kwargs
        self.fail_safe_verdict = fail_safe_verdict
        self.request_timeout_s = request_timeout_s
        self.watchdog_interval_s = watchdog_interval_s
        self._ctx = mp.get_context(mp_context)
        self._proc: mp.Process | None = None
        self._req_q: mp.Queue | None = None
        self._res_q: mp.Queue | None = None
        self._lock = threading.Lock()
        self._req_counter = 0
        self._watchdog: threading.Thread | None = None
        self._stopping = False
        self.restart_count = 0
        self.last_restart_s: float | None = None

    # --- 수명주기 ---
    def _discard_queues(self) -> None:
        """죽은 자식에 연결된 큐 정리: feeder 스레드가 무한 대기하지 않도록."""
        for q in (self._req_q, self._res_q):
            if q is not None:
                q.cancel_join_thread()
                q.close()
        self._req_q = self._res_q = None

    def start(self, ready_timeout_s: float = 120.0) -> None:
        self._discard_queues()
        self._req_q = self._ctx.Queue()
        self._res_q = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_engine_main,
            args=(self.factory, self.factory_kwargs, self._req_q, self._res_q),
            daemon=True)
        self._proc.start()
        msg = self._res_q.get(timeout=ready_timeout_s)
        if msg.get("type") != "ready":
            raise RuntimeError(f"엔진 기동 실패: {msg.get('error')}")
        if self._watchdog is None:
            self._stopping = False
            self._watchdog = threading.Thread(target=self._watch, daemon=True)
            self._watchdog.start()

    def stop(self) -> None:
        self._stopping = True
        if self._proc and self._proc.is_alive():
            try:
                self._req_q.put({"cmd": "stop", "req_id": -1})
                self._proc.join(timeout=5)
            finally:
                if self._proc.is_alive():
                    self._proc.terminate()
        self._proc = None
        self._discard_queues()

    @property
    def alive(self) -> bool:
        return bool(self._proc and self._proc.is_alive())

    def _watch(self) -> None:
        """워치독: 프로세스 이상 시 자동 재기동 + 직전 모델 재로드 (SYS-01)."""
        while not self._stopping:
            if self._proc is not None and not self._proc.is_alive():
                t0 = time.monotonic()
                with self._lock:
                    try:
                        self.start()
                        self.restart_count += 1
                        self.last_restart_s = time.monotonic() - t0
                    except Exception:
                        time.sleep(1.0)  # 재기동 실패 시 재시도
            time.sleep(self.watchdog_interval_s)

    # --- 요청 API ---
    def _request(self, msg: dict, timeout: float | None = None) -> dict:
        with self._lock:
            if not self.alive:
                return {"type": "engine_down"}
            self._req_counter += 1
            msg["req_id"] = self._req_counter
            self._req_q.put(msg)
            try:
                while True:
                    res = self._res_q.get(timeout=timeout or self.request_timeout_s)
                    if res.get("req_id") == msg["req_id"] or res.get("type") == "fatal":
                        return res
            except (queue.Empty, EOFError):
                return {"type": "timeout"}

    def inspect(self, image: np.ndarray, image_id: str = "unknown") -> dict:
        """검사 요청. 어떤 실패에서도 판정 dict를 반환한다 (무판정 금지)."""
        res = self._request({"cmd": "inspect", "image_id": image_id,
                             "data": image.tobytes(), "shape": image.shape})
        if res.get("type") == "result":
            return res["record"]
        return {  # fail-safe (INF-09/SYS-02): 엔진 다운/타임아웃/오류
            "image_id": image_id, "verdict": self.fail_safe_verdict,
            "fail_safe": True, "error": res.get("error", res.get("type")),
            "instances": [], "reasons": [], "latency_ms": {},
        }

    def update_rules(self, table_dict: dict, author: str, reason: str = "") -> bool:
        res = self._request({"cmd": "update_rules", "author": author,
                             "reason": reason, **table_dict})
        return res.get("type") == "ok"

    def health(self) -> dict:
        """헬스비트 (INF-10)."""
        res = self._request({"cmd": "health"}, timeout=5.0)
        base = {"alive": self.alive, "restart_count": self.restart_count,
                "last_restart_s": self.last_restart_s}
        if res.get("type") == "health":
            return {**base, **res["data"]}
        return {**base, "status": res.get("type")}

    def crash_for_test(self) -> None:
        """시험용 크래시 주입 — 워치독 복구 시험 (72h 시나리오, EVL-11)."""
        if self.alive:
            try:
                self._req_q.put({"cmd": "crash", "req_id": -99})
            except Exception:
                pass


def demo_pipeline_factory(kwargs: dict):
    """데모/시험용 파이프라인 팩토리 (자식 프로세스에서 실행).

    kwargs: {tile_size, tile_overlap, m1_width, m2_width,
             m1_ckpt?, m2_ckpt?, model_version?}
    """
    import torch

    from cellseg import CONFIG_ROOT
    from cellseg.config import load_class_schema, load_config
    from cellseg.inference import InspectionPipeline, RuleEngine, RuleTable
    from cellseg.models import build_model

    schema = load_class_schema()
    cfg = load_config(CONFIG_ROOT / "system_default.yaml")
    cfg["stage2"]["tile_size"] = kwargs.get("tile_size", 256)
    cfg["stage2"]["tile_overlap"] = kwargs.get("tile_overlap", 32)
    m1 = build_model({"model": {"name": "roi_parser_fastscnn", "num_classes": 4,
                                "width": kwargs.get("m1_width", 16)}})
    m2 = build_model({"model": {"name": "unet_slim_d8",
                                "width": kwargs.get("m2_width", 16),
                                "heads": schema.heads()}})
    for model, key in ((m1, "m1_ckpt"), (m2, "m2_ckpt")):
        path = kwargs.get(key)
        if path:
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
    rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
    return InspectionPipeline(m1, m2, schema, rules, cfg,
                              model_version=kwargs.get("model_version", "engine"))
