"""Phase 5 테스트: RBAC/override/감사, 비교 뷰, 리포트, 3-스레드 러너."""
import time

import numpy as np
import pytest

from cellseg import CONFIG_ROOT
from cellseg.config import load_class_schema, load_config
from cellseg.inference import InspectionPipeline, RuleEngine, RuleTable
from cellseg.inference.blob import DefectInstance
from cellseg.inference.runner import ThreadedPipelineRunner
from cellseg.models import build_model
from cellseg.service.audit import AuditLog
from cellseg.service.auth import ApiKeyStore, User
from cellseg.service.db import InspectionDB
from cellseg.service.report import export_csv, export_html


class _FakeResult:
    def __init__(self, image_id="x", verdict="NG", instances=None):
        self.image_id = image_id
        self.model_version = "mv1"
        self.rule_version = 1
        self.verdict = verdict
        self.fail_safe = False
        self.latency_ms = {"total": 20.0}
        self.structural = None
        self.instances = instances or []


def _inst(**kw):
    base = dict(roi="electrode", defect_class="pin_hole", class_index=1,
                area_px=5, bbox=(10, 10, 13, 13), centroid=(11.0, 11.0),
                score_mean=.8, score_max=.9, elongation=1.0)
    base.update(kw)
    return DefectInstance(**base)


# --- RBAC (SYS-07) ---

def test_api_key_roles(tmp_path):
    store = ApiKeyStore(tmp_path / "keys.json")
    key = store.issue("kim", "engineer")
    user = store.authenticate(key)
    assert user == User("kim", "engineer")
    assert user.can("viewer") and user.can("engineer") and not user.can("admin")
    assert store.authenticate("bogus") is None
    assert store.revoke("kim") == 1
    assert store.authenticate(key) is None
    with pytest.raises(ValueError):
        store.issue("x", "superuser")


def test_api_key_persisted_as_hash(tmp_path):
    store = ApiKeyStore(tmp_path / "keys.json")
    key = store.issue("kim", "admin")
    raw = (tmp_path / "keys.json").read_text()
    assert key not in raw  # 원문 키는 저장되지 않음


# --- override (RES-19) ---

def test_override_requires_reason_and_tracks_history():
    db = InspectionDB()
    iid = db.record_inspection(_FakeResult(verdict="NG"))
    with pytest.raises(ValueError):
        db.override_verdict(iid, "OK", actor="kim", reason="")
    db.override_verdict(iid, "OK", actor="kim", reason="재검 양품")
    assert db.effective_verdict(iid) == "OK"
    db.override_verdict(iid, "RECHECK", actor="lee", reason="재확인")
    assert db.effective_verdict(iid) == "RECHECK"
    hist = db.override_history(iid)
    assert [h["to_verdict"] for h in hist] == ["OK", "RECHECK"]
    assert hist[1]["from_verdict"] == "OK"  # 직전 유효 판정에서 전이
    # 원 판정은 보존
    assert db.get_inspection(iid)["verdict"] == "NG"


# --- 감사 로그 (SYS-03) ---

def test_audit_log_write_and_query(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    log.write("override", "kim", {"inspection_id": 1})
    log.write("rule_change", "boss", {"version": 2})
    with pytest.raises(ValueError):
        log.write("bogus_event", "x", {})
    assert len(log.query()) == 2
    assert log.query(event="override")[0]["actor"] == "kim"
    assert log.query(actor="boss")[0]["event"] == "rule_change"


# --- 비교 뷰 데이터 (RES-16) ---

def test_compare_api(tmp_path):
    fastapi_tc = pytest.importorskip("fastapi.testclient")
    from cellseg.service.app import create_app
    app = create_app(db_path=tmp_path / "db.sqlite",
                     registry_path=tmp_path / "reg.json",
                     pyramid_root=tmp_path / "pyr", label_root=tmp_path / "lbl")
    client = fastapi_tc.TestClient(app)
    db = app.state.db
    db.record_inspection(_FakeResult("img1", "NG", [_inst()]))
    shadow = _FakeResult("img1", "OK")
    shadow.model_version = "mv2"
    db.record_inspection(shadow)

    r = client.get("/api/images/img1/compare",
                   params={"left": "mv1", "right": "mv2"}).json()
    assert r["left"]["verdict"] == "NG" and len(r["left"]["instances"]) == 1
    assert r["right"]["verdict"] == "OK" and r["right"]["instances"] == []
    assert client.get("/compare/img1",
                      params={"left": "mv1", "right": "mv2"}).status_code == 200


# --- 리포트 (RES-18) ---

def test_report_export(tmp_path):
    db = InspectionDB()
    db.record_inspection(_FakeResult("img1", "NG", [_inst()]))
    db.record_inspection(_FakeResult("img2", "OK"))
    db.override_verdict(1, "OK", actor="kim", reason="재검")

    images = {"img1": np.full((64, 128), 120, np.uint8)}
    n = export_html(db, tmp_path / "r.html", images=images)
    assert n == 2
    html = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "override" in html          # 유효 판정 표기
    assert "data:image/png;base64" in html  # crop 썸네일 인라인

    n = export_csv(db, tmp_path / "r.csv", verdict="NG")
    csv_text = (tmp_path / "r.csv").read_text(encoding="utf-8-sig")
    assert n == 1 and "img1" in csv_text and "pin_hole" in csv_text


# --- 3-스레드 러너 (INF-05) ---

@pytest.fixture(scope="module")
def pipeline():
    schema = load_class_schema()
    cfg = load_config(CONFIG_ROOT / "system_default.yaml")
    cfg["stage2"]["tile_size"] = 128
    cfg["stage2"]["tile_overlap"] = 16
    m1 = build_model({"model": {"name": "roi_parser_fastscnn", "num_classes": 4, "width": 8}})
    m2 = build_model({"model": {"name": "unet_slim_d8", "width": 8,
                                "heads": schema.heads()}})
    rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
    return InspectionPipeline(m1, m2, schema, rules, cfg)


def test_threaded_runner_processes_all(pipeline):
    img = np.random.default_rng(0).normal(120, 8, (128, 256)).clip(0, 255).astype(np.uint8)
    results = []
    runner = ThreadedPipelineRunner(pipeline, results.append)
    stats = runner.run((f"i{k}", img) for k in range(6))
    assert stats.received == stats.inspected == stats.emitted == 6
    assert len(results) == 6
    assert all(r.verdict in ("OK", "NG", "RECHECK") for r in results)


def test_threaded_runner_overlaps_io(pipeline):
    """수신/출력 지연이 추론과 중첩되어 총 시간이 순차 합보다 짧아야 한다."""
    img = np.random.default_rng(0).normal(120, 8, (128, 256)).clip(0, 255).astype(np.uint8)
    n, delay = 5, 0.05

    def slow_source():
        for k in range(n):
            time.sleep(delay)
            yield f"s{k}", img

    t0 = time.perf_counter()
    runner = ThreadedPipelineRunner(pipeline, lambda r: time.sleep(delay))
    stats = runner.run(slow_source())
    elapsed = time.perf_counter() - t0
    assert stats.emitted == n
    # 순차라면 최소 n*(수신+출력) = 0.5s 이상의 지연이 그대로 더해짐.
    # 중첩되면 수신/출력 지연 대부분이 추론 시간에 흡수된다.
    assert elapsed < n * delay * 2 + 2.0


def test_threaded_runner_backpressure_never_silent(pipeline):
    """drop_oldest 정책에서도 모든 이미지가 판정을 받는다 (SYS-02)."""
    img = np.random.default_rng(0).normal(120, 8, (128, 256)).clip(0, 255).astype(np.uint8)
    results = []
    runner = ThreadedPipelineRunner(pipeline, results.append,
                                    queue_size=2, backpressure="drop_oldest")
    stats = runner.run((f"b{k}", img) for k in range(12))
    assert stats.emitted == 12  # 드롭분은 fail-safe로 출력
    fail_safe = [r for r in results if r.fail_safe]
    assert len(fail_safe) == stats.dropped_on_backpressure
