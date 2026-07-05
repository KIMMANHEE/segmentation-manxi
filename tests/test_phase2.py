"""Phase 2 모듈 테스트: shadow, 부하시험, 프로파일, 재현추론, 알람, 엔진 프로세스."""
import sys
import time

import numpy as np
import pytest
import torch

from cellseg import CONFIG_ROOT
from cellseg.config import load_class_schema, load_config
from cellseg.evaluate.loadtest import LoadTester, latency_regression_check
from cellseg.inference import (InspectionPipeline, ReplayService, RuleEngine,
                               RuleProfileStore, RuleTable, ShadowRunner)
from cellseg.models import build_model
from cellseg.registry import ModelVersionRegistry
from cellseg.service.alarms import AlarmMonitor
from cellseg.service.db import InspectionDB


@pytest.fixture(scope="module")
def schema():
    return load_class_schema()


@pytest.fixture(scope="module")
def cfg():
    c = load_config(CONFIG_ROOT / "system_default.yaml")
    c["stage2"]["tile_size"] = 128
    c["stage2"]["tile_overlap"] = 16
    return c


def _m2(schema, width=8):
    return build_model({"model": {"name": "unet_slim_d8", "width": width,
                                  "heads": schema.heads()}})


@pytest.fixture(scope="module")
def pipeline(schema, cfg):
    m1 = build_model({"model": {"name": "roi_parser_fastscnn", "num_classes": 4, "width": 8}})
    rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
    return InspectionPipeline(m1, _m2(schema), schema, rules, cfg,
                              model_version="prod_v1")


@pytest.fixture()
def image():
    return np.random.default_rng(0).normal(120, 8, (128, 512)).clip(0, 255).astype(np.uint8)


# --- Shadow (INF-11, MDL-07) ---

def test_shadow_records_and_reports(pipeline, schema, image, tmp_path):
    runner = ShadowRunner(pipeline, _m2(schema), "shadow_v2",
                          log_path=tmp_path / "shadow.jsonl")
    prod_result = runner.inspect(image, "s1")
    assert prod_result.model_version == "prod_v1"  # 판정은 production 기준
    assert pipeline.model_version == "prod_v1"     # 원복 확인
    assert len(runner.records) == 1

    rep = runner.report()
    assert rep["num_images"] == 1
    assert "class_detection_diff" in rep and "latency" in rep
    # 로그에서 리포트 재생성
    rep2 = ShadowRunner.report_from_log(tmp_path / "shadow.jsonl")
    assert rep2["num_images"] == 1


def test_shadow_latency_guard(pipeline, schema, image):
    runner = ShadowRunner(pipeline, _m2(schema), "shadow_v2",
                          latency_guard_ms=0.001)  # 무조건 초과
    for i in range(3):
        runner.inspect(image, f"g{i}")
    assert not runner.active  # 3회 연속 초과 → 자동 비활성화


# --- 부하 시험 (EVL-11/12) ---

def test_loadtest_counts_and_percentiles(pipeline, image):
    # CPU에선 100fps 데드라인을 못 지키므로 드롭 허용치로 계수만 검증
    lt = LoadTester(pipeline.inspect, budget_ms=1e9, max_drop_rate=1.0)
    r = lt.run([("a", image)], fps=100, duration_s=1.0)
    assert r.num_completed >= 1
    assert r.p99_ms >= r.p50_ms > 0
    assert r.passed


def test_loadtest_drop_detection(pipeline, image):
    lt = LoadTester(pipeline.inspect, budget_ms=1e9, max_drop_rate=0.0)
    r = lt.run([("a", image)], fps=1000, duration_s=0.3)  # 무리한 fps → 드롭
    assert r.num_dropped > 0
    assert not r.passed and any("드롭율" in f for f in r.failures)


def test_loadtest_budget_violation(pipeline, image):
    lt = LoadTester(pipeline.inspect, budget_ms=0.001)
    r = lt.run([("a", image)], fps=100, duration_s=0.5)
    assert not r.passed
    assert any("배포 차단" in f for f in r.failures)


def test_latency_regression_check():
    ok, _ = latency_regression_check(25, 30, baseline_p99_ms=24)
    assert ok
    ok, fails = latency_regression_check(35, 30, baseline_p99_ms=25)
    assert not ok and len(fails) == 2  # 예산 초과 + 회귀


# --- 프로파일 (INF-07) ---

def test_rule_profile_store(tmp_path):
    table = RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml")
    engine = RuleEngine(table, audit_log=tmp_path / "audit.jsonl")
    store = RuleProfileStore(tmp_path / "profiles")
    store.save("lineA", table, line="A")
    loose = RuleTable(version=7, rules=table.rules)
    store.save("lineB", loose, line="B")

    assert {p["name"] for p in store.list_profiles()} == {"lineA", "lineB"}
    store.activate("lineB", engine, author="kim")
    assert engine.table.version == 7
    assert (tmp_path / "audit.jsonl").exists()  # 전환 감사 이력


# --- 재현 추론 (INF-12) ---

def test_replay_reproduces_verdict(pipeline, schema, cfg, image, tmp_path):
    db = InspectionDB()
    registry = ModelVersionRegistry(tmp_path / "reg.json")
    ckpt = tmp_path / "m2.pt"
    torch.save({"model": pipeline.m2.state_dict()}, ckpt)
    registry.register("prod_v1", model_name="unet_slim_d8", ckpt_path=str(ckpt))
    db.save_rule_version(pipeline.rules.table.version,
                         pipeline.rules.table.to_dict(), "kim")

    res = pipeline.inspect(image, "claim1")
    insp_id = db.record_inspection(res)

    service = ReplayService(db, registry, schema, cfg,
                            pipeline.m1, lambda name: _m2(schema))
    report = service.replay(insp_id, image)
    assert report.reproduced
    assert report.model_version == "prod_v1"


# --- 알람 (RES-03) ---

def test_alarm_consecutive_ng():
    am = AlarmMonitor(consecutive_ng_threshold=3)
    for _ in range(3):
        am.on_inspection("NG")
    assert any(a["kind"] == "consecutive_ng" for a in am.snapshot())
    am.on_inspection("OK")  # 해제
    assert not any(a["kind"] == "consecutive_ng" for a in am.snapshot())


def test_alarm_latency_and_engine():
    am = AlarmMonitor(latency_budget_ms=30)
    am.on_inspection("OK", latency_total_ms=50)
    assert any(a["kind"] == "latency" for a in am.snapshot())
    am.on_health({"alive": False})
    assert any(a["kind"] == "engine_down" for a in am.snapshot())
    am.on_health({"alive": True})
    assert not any(a["kind"] == "engine_down" for a in am.snapshot())


def test_alarm_ng_rate_window():
    am = AlarmMonitor(ng_rate_window=10, ng_rate_threshold=0.5,
                      consecutive_ng_threshold=100)
    for i in range(10):
        am.on_inspection("NG" if i % 2 == 0 else "OK")
    # 50% == threshold → 발동
    assert any(a["kind"] == "ng_rate" for a in am.snapshot())


# --- 엔진 프로세스 + 워치독 (3.2, SYS-01) ---

@pytest.mark.skipif(sys.platform == "win32", reason="fork 필요")
def test_engine_process_lifecycle_and_watchdog(image):
    from cellseg.service.engine import EngineSupervisor, demo_pipeline_factory
    sup = EngineSupervisor(
        demo_pipeline_factory,
        {"tile_size": 128, "tile_overlap": 16, "m1_width": 8, "m2_width": 8},
        request_timeout_s=60, watchdog_interval_s=0.2)
    sup.start()
    try:
        rec = sup.inspect(image, "e1")
        assert rec["verdict"] in ("OK", "NG", "RECHECK") and not rec["fail_safe"]

        health = sup.health()
        assert health["alive"] and health["rule_version"] == 1

        # 크래시 주입 → fail-safe 응답 → 워치독 자동 복구 (SYS-01)
        sup.crash_for_test()
        time.sleep(0.3)
        rec2 = sup.inspect(image, "e2")
        # 복구 전이면 fail-safe(RECHECK), 이미 복구됐으면 정상 판정 —
        # 어느 쪽이든 "무판정" 상태는 없어야 한다 (SYS-02)
        assert rec2["verdict"] in ("OK", "NG", "RECHECK")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if sup.alive and sup.restart_count > 0:
                break
            time.sleep(0.3)
        assert sup.restart_count >= 1
        # SYS-01: fork(CPU) 웜 재기동은 10s 목표. spawn(GPU 필수 경로)은 torch
        # 재임포트+CUDA 재초기화 오버헤드가 있어 여유를 둔다(실 장비 엄격 KPI는
        # realtime-bench/운영 감시로 검증).
        recovery_budget = 10 if sup.mp_context == "fork" else 30
        assert sup.last_restart_s is not None
        assert sup.last_restart_s < recovery_budget

        rec3 = sup.inspect(image, "e3")
        assert not rec3["fail_safe"]
    finally:
        sup.stop()
    assert not sup.alive
