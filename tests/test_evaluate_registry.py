import numpy as np
import pytest

from cellseg.evaluate import aggregate_metrics, evaluate_image
from cellseg.evaluate.golden import GateCriteria, GoldenSetGate
from cellseg.evaluate.matching import gt_instances_from_label, match_instances
from cellseg.inference.blob import DefectInstance
from cellseg.registry import ModelVersionRegistry
from cellseg.registry.model_registry import RegistryError


def _inst(y0, x0, y1, x1, cls=1, name="pin_hole"):
    return DefectInstance(roi="electrode", defect_class=name, class_index=cls,
                          area_px=(y1 - y0) * (x1 - x0), bbox=(y0, x0, y1, x1),
                          centroid=((y0 + y1) / 2, (x0 + x1) / 2),
                          score_mean=0.8, score_max=0.9, elongation=1.0)


def test_matching_center_fallback_for_tiny_defects():
    """2px급 미세결함: IoU가 낮아도 중심점 포함이면 매칭 (8.1 완화 기준)."""
    label = np.zeros((50, 50), np.int64)
    label[10, 10] = 1
    label[10, 11] = 1  # 2px GT
    gts, _ = gt_instances_from_label(label)
    pred = _inst(8, 8, 14, 14)  # IoU 낮음(2/36), 중심점은 GT bbox 부근
    m = match_instances(gts, [pred], iou_threshold=0.1)
    assert len(m.tp) == 1 and not m.fn


def test_size_bin_recall(schema):
    label = np.zeros((100, 200), np.int64)
    label[10:13, 10:13] = 1     # 9px → 2-10px bin
    label[50, 100:130] = 2      # 30px → 10-100px bin
    preds = [_inst(10, 10, 13, 13)]  # 9px만 검출
    r = evaluate_image(label, preds, schema, "electrode")
    agg = aggregate_metrics([r], schema)
    assert agg["recall_2_10px"] == 1.0
    assert agg["recall_10_100px"] == 0.0
    assert agg["fa_per_image"] == 0.0


def test_golden_gate_criteria(schema):
    gate = GoldenSetGate(schema, GateCriteria(
        min_recall_large=0.9, min_recall_small=0.9, max_fa_per_image=0.1))
    good = {"recall_2_10px": 0.95, "recall_10_100px": 0.95,
            "recall_100_1000px": None, "fa_per_image": 0.05,
            "instance_recall": 0.95}
    assert gate.check(good).passed
    bad = dict(good, fa_per_image=0.5)
    rep = gate.check(bad)
    assert not rep.passed and any("FA/image" in f for f in rep.failures)


def test_golden_gate_regression_block(schema):
    """production 대비 recall 하락 ≤ 0.2%p 회귀 게이트 (EVL-03)."""
    gate = GoldenSetGate(schema, GateCriteria(min_recall_large=0.0, min_recall_small=0.0,
                                              max_fa_per_image=10.0))
    new = {"instance_recall": 0.97, "fa_per_image": 0.0}
    baseline = {"instance_recall": 0.99}
    rep = gate.check(new, baseline)
    assert not rep.passed and any("회귀" in f for f in rep.failures)


def test_registry_state_machine(tmp_path):
    reg = ModelVersionRegistry(tmp_path / "reg.json")
    reg.register("v1", model_name="unet_slim_d8")
    with pytest.raises(RegistryError):
        reg.transition("v1", "production", approved_by="x")  # draft → production 금지
    for s in ("trained", "validated", "production"):
        reg.transition("v1", s, approved_by="kim")
    assert reg.production_version()["version_id"] == "v1"

    # 두 번째 모델 승격 → 기존은 자동 archive, production 유일성
    reg.register("v2", model_name="unet_slim_d8")
    for s in ("trained", "validated", "production"):
        reg.transition("v2", s, approved_by="kim")
    assert reg.production_version()["version_id"] == "v2"
    assert reg.get("v1")["state"] == "archived"

    # 원클릭 롤백
    reg.rollback(approved_by="kim", reason="과검 급증")
    assert reg.production_version()["version_id"] == "v1"
    assert reg.get("v2")["state"] == "archived"


def test_registry_single_shadow_slot(tmp_path):
    reg = ModelVersionRegistry(tmp_path / "reg.json")
    for v in ("a", "b"):
        reg.register(v, model_name="m")
        reg.transition(v, "trained", approved_by="k")
        reg.transition(v, "validated", approved_by="k")
    reg.transition("a", "staged", approved_by="k")
    with pytest.raises(RegistryError):
        reg.transition("b", "staged", approved_by="k")  # shadow 슬롯 1개 (INF-11)


def test_model_card(tmp_path):
    reg = ModelVersionRegistry(tmp_path / "reg.json")
    reg.register("v1", model_name="unet_slim_d8", metrics={"recall": 0.99})
    card = reg.model_card("v1")
    assert "unet_slim_d8" in card and "recall" in card
