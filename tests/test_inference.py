import numpy as np
import pytest

from cellseg import CONFIG_ROOT
from cellseg.config import load_config
from cellseg.inference import (InspectionPipeline, RuleEngine, RuleTable,
                               analyze_tab_structure, extract_instances,
                               plan_tiles, stitch_probability_maps)
from cellseg.inference.blob import DefectInstance
from cellseg.inference.rules import Rule
from cellseg.inference.tiling import pad_to_batch_profile
from cellseg.models import build_model


# --- 타일링 (INF-03/04) ---

def test_plan_tiles_covers_roi_and_skips_background():
    roi = np.zeros((64, 256), np.uint8)   # 1/4 축소 마스크
    roi[16:48, 32:96] = 1                 # 원본 좌표 64~192, 128~384
    tiles = plan_tiles((256, 1024), roi, [1], tile_size=256, overlap=32,
                       roi_mask_scale=4)
    assert tiles, "ROI가 있으면 타일이 생성되어야 함"
    for t in tiles:
        assert t.y1 - t.y0 <= 256 and t.x1 - t.x0 <= 256
    xs = [t.x0 for t in tiles]
    assert min(xs) <= 128  # ROI 시작 커버
    # 배경 전용 우측 영역은 타일 없음
    assert max(t.x1 for t in tiles) < 1024


def test_plan_tiles_empty_roi():
    roi = np.zeros((64, 256), np.uint8)
    assert plan_tiles((256, 1024), roi, [1], tile_size=256, roi_mask_scale=4) == []


def test_batch_profile_padding():
    assert pad_to_batch_profile(3, [4, 8, 16]) == 4
    assert pad_to_batch_profile(9, [4, 8, 16]) == 16
    assert pad_to_batch_profile(30, [4, 8, 16]) == 16


def test_stitch_overlap_max():
    from cellseg.inference.tiling import TilePlan
    a = np.zeros((2, 4, 4), np.float32); a[1] = 0.3
    b = np.zeros((2, 4, 4), np.float32); b[1] = 0.9
    out = stitch_probability_maps([a, b], [TilePlan(0, 0, 4, 4), TilePlan(0, 2, 4, 6)],
                                  (4, 6), 2)
    assert out[1, 0, 3] == 0.9  # overlap 구간은 max


# --- 구조 판정 (KPI-05) ---

def test_structure_no_tab():
    roi = np.zeros((100, 400), np.uint8)
    roi[20:80, 20:300] = 1
    j = analyze_tab_structure(roi, 3, min_tab_area_ratio=0.001)
    assert j.no_tab and not j.deformation


def test_structure_normal_tab():
    roi = np.zeros((100, 400), np.uint8)
    roi[20:80, 20:300] = 1
    roi[40:60, 300:360] = 3   # aspect 3.0, 사각형 → 정상
    j = analyze_tab_structure(roi, 3, aspect_ratio_range=(1.2, 30.0), solidity_min=0.85)
    assert not j.no_tab and not j.deformation


def test_structure_deformation_by_solidity():
    roi = np.zeros((100, 400), np.uint8)
    roi[20:80, 20:300] = 1
    for i in range(20):  # 삼각형(접힘) — bbox 채움율 저하
        roi[40 + i, 300:360 - i * 3] = 3
    j = analyze_tab_structure(roi, 3, solidity_min=0.85)
    assert j.deformation


# --- Blob + 룰 엔진 (INF-06) ---

def _make_instance(**kw):
    base = dict(roi="electrode", defect_class="pin_hole", class_index=1, area_px=5,
                bbox=(0, 0, 3, 3), centroid=(1.0, 1.0), score_mean=0.8,
                score_max=0.9, elongation=1.0)
    base.update(kw)
    return DefectInstance(**base)


def test_extract_instances():
    prob = np.zeros((2, 32, 32), np.float32)
    prob[1, 10:13, 10:13] = 0.8
    inst = extract_instances(prob, "electrode", ["pin_hole"], score_threshold=0.5,
                             offset=(100, 200))
    assert len(inst) == 1
    assert inst[0].area_px == 9
    assert inst[0].bbox == (110, 210, 113, 213)  # 전역 좌표 변환


def test_rule_engine_verdicts():
    table = RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml")
    engine = RuleEngine(table)
    v, reasons = engine.judge([_make_instance()])
    assert v == "NG" and reasons
    assert "pin_hole" in reasons[0]["reason"]  # 판정 근거 (RES-17)

    # score 미달 → OK
    v, _ = engine.judge([_make_instance(score_max=0.3)])
    assert v == "OK"
    # 면적 미달 → OK
    v, _ = engine.judge([_make_instance(area_px=1)])
    assert v == "OK"


def test_rule_engine_shape_condition():
    table = RuleTable(version=1, rules=[
        Rule(roi="electrode", defect_class="scratch", score_th=0.5, min_area_px=5,
             shape={"min_elongation": 3.0})])
    engine = RuleEngine(table)
    v, _ = engine.judge([_make_instance(defect_class="scratch", elongation=1.2)])
    assert v == "OK"   # 세장비 미달
    v, _ = engine.judge([_make_instance(defect_class="scratch", elongation=5.0)])
    assert v == "NG"


def test_rule_engine_structural():
    table = RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml")
    engine = RuleEngine(table)
    from cellseg.inference.structure import StructuralJudgment
    v, reasons = engine.judge([], StructuralJudgment(no_tab=True))
    assert v == "NG"
    assert reasons[0]["defect_class"] == "no_tab"


def test_rule_update_audit(tmp_path):
    table = RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml")
    engine = RuleEngine(table, audit_log=tmp_path / "audit.jsonl")
    new = RuleTable(version=2, rules=table.rules)
    engine.update_table(new, author="kim", reason="완화")
    assert engine.table.version == 2
    assert (tmp_path / "audit.jsonl").exists()


# --- 파이프라인 fail-safe (INF-09, SYS-02) ---

@pytest.fixture(scope="module")
def pipeline(schema_module):
    cfg = load_config(CONFIG_ROOT / "system_default.yaml")
    cfg["stage2"]["tile_size"] = 128
    cfg["stage2"]["tile_overlap"] = 16
    m1 = build_model({"model": {"name": "roi_parser_fastscnn", "num_classes": 4, "width": 8}})
    m2 = build_model({"model": {"name": "unet_slim_d8", "width": 8,
                                "heads": schema_module.heads()}})
    rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
    return InspectionPipeline(m1, m2, schema_module, rules, cfg)


@pytest.fixture(scope="module")
def schema_module():
    from cellseg.config import load_class_schema
    return load_class_schema()


def test_pipeline_returns_verdict(pipeline, flat_image):
    res = pipeline.inspect(flat_image, "t1")
    assert res.verdict in ("OK", "NG", "RECHECK")
    assert "total" in res.latency_ms
    assert set(res.latency_ms) >= {"preprocess", "stage1_roi", "structure",
                                   "tile_plan", "stage2_defect", "merge_blob",
                                   "rule_judge", "total"}


def test_pipeline_fail_safe_on_bad_input(pipeline):
    res = pipeline.inspect(np.zeros((0, 0), np.uint8), "bad")
    assert res.fail_safe
    assert res.verdict == "RECHECK"  # 무판정 없음
    assert res.error


def test_pipeline_hot_swap(pipeline, flat_image, schema_module):
    new_m2 = build_model({"model": {"name": "unet_slim_d8", "width": 8,
                                    "heads": schema_module.heads()}})
    pipeline.swap_stage2(new_m2, version="mv_new")
    res = pipeline.inspect(flat_image, "t2")
    assert res.model_version == "mv_new"


# --- GPU 후처리 압축 경로 (6.1) ---

def test_compact_labelmap_extraction_matches_probmap():
    """argmax 클래스맵+score 경로가 확률맵 경로와 동일 인스턴스를 낸다."""
    from cellseg.inference.blob import extract_instances, extract_instances_from_labelmap
    prob = np.zeros((3, 100, 200), np.float32)
    prob[0] = 0.1
    prob[1, 10:14, 10:14] = 0.9
    prob[2, 50:52, 100:130] = 0.8
    a = sorted(extract_instances(prob, "electrode", ["c1", "c2"], score_threshold=0.5),
               key=lambda i: i.area_px)
    cls = prob.argmax(0).astype(np.uint8)
    score = prob.max(0)
    b = sorted(extract_instances_from_labelmap(cls, score, "electrode", ["c1", "c2"],
                                               score_threshold=0.5),
               key=lambda i: i.area_px)
    key = lambda xs: [(i.defect_class, i.area_px, i.bbox, round(i.score_max, 3)) for i in xs]
    assert key(a) == key(b)


def test_compact_labelmap_per_class_threshold_and_offset():
    from cellseg.inference.blob import extract_instances_from_labelmap
    cls = np.zeros((40, 40), np.uint8)
    score = np.zeros((40, 40), np.float32)
    cls[5:8, 5:8] = 1
    score[5:8, 5:8] = 0.6
    # 임계 0.7이면 미검출
    assert not extract_instances_from_labelmap(
        cls, score, "electrode", ["c1"], per_class_threshold={"c1": 0.7})
    inst = extract_instances_from_labelmap(
        cls, score, "electrode", ["c1"], per_class_threshold={"c1": 0.5},
        offset=(100, 200))
    assert len(inst) == 1
    assert inst[0].bbox == (105, 205, 108, 208)  # 전역 좌표 변환
