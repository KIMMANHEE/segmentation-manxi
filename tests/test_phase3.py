"""Phase 3 모듈 테스트: 라벨 워크플로/린트, 피라미드, 뷰어 API, M3 AD, 데이터셋 도구."""
import json

import numpy as np
import pytest
import torch

from cellseg import CONFIG_ROOT
from cellseg.config import load_class_schema, load_config
from cellseg.data.coco import export_coco, import_coco
from cellseg.data.dedup import group_near_duplicates, hamming, phash
from cellseg.data.labels import LabelState, LabelStore, lint_labels
from cellseg.data.pyramid import PyramidStore
from cellseg.inference import InspectionPipeline, RuleEngine, RuleTable
from cellseg.models import build_model


@pytest.fixture(scope="module")
def schema():
    return load_class_schema()


# --- 라벨 워크플로 (LBL-06) ---

def test_label_workflow_states(tmp_path):
    store = LabelStore(tmp_path)
    roi = np.zeros((32, 64), np.uint8)
    roi[5:25, 5:60] = 1
    store.save_roi_label("im1", roi, author="w1")
    assert store.meta("im1")["state"] == LabelState.IN_PROGRESS.value

    store.transition("im1", "review", actor="w1")
    with pytest.raises(ValueError):
        store.transition("im1", "rejected", actor="r1")  # 사유 필수
    store.transition("im1", "rejected", actor="r1", reason="경계 부정확")
    store.transition("im1", "in_progress", actor="w1")
    store.transition("im1", "review", actor="w1")
    meta = store.transition("im1", "approved", actor="r1")
    assert meta["state"] == "approved"
    with pytest.raises(ValueError):
        store.transition("im1", "review", actor="w1")  # approved→review 금지


def test_label_queue_priority(tmp_path):
    store = LabelStore(tmp_path)
    roi = np.zeros((16, 16), np.uint8)
    store.save_roi_label("a", roi, author="w")
    store.save_roi_label("b", roi, author="w")
    store.enqueue_from_review("b", "fn")  # 미검 → 큐 상단 (LBL-09)
    queue = store.queue()
    assert queue[0]["image_id"] == "b" and queue[0]["priority"] == 10


def test_label_lint(schema):
    roi = np.zeros((64, 128), np.uint8)
    roi[10:50, 10:100] = 1  # electrode
    defect = np.zeros((64, 128), np.uint8)
    defect[5, 5] = 1            # ROI 밖 + 1px 고립
    defect[20:24, 20:24] = 2    # 정상
    bad = np.zeros((64, 128), np.uint8)
    bad[30, 30] = 9             # tab 스키마 범위 밖
    issues = lint_labels(roi, {"electrode": defect, "tab": bad}, schema)
    kinds = {i.kind for i in issues}
    assert {"outside_roi", "isolated_noise", "class_roi_mismatch"} <= kinds


def test_pre_label(tmp_path, schema):
    from cellseg.inference.blob import DefectInstance

    class FakeResult:
        model_version = "mv1"
        roi_mask = np.zeros((8, 32), np.uint8)
        instances = [DefectInstance(
            roi="electrode", defect_class="pin_hole", class_index=1, area_px=4,
            bbox=(10, 10, 12, 12), centroid=(11, 11), score_mean=.8,
            score_max=.9, elongation=1.)]

    store = LabelStore(tmp_path)
    store.save_pre_label("im1", FakeResult(), schema, (32, 128))
    meta = store.meta("im1")
    assert meta["pre_labeled"] and meta["state"] == "in_progress"
    label = store.load_defect_label("im1", "electrode")
    assert label is not None and (label == 1).sum() == 4


# --- 피라미드 (IMG-08) ---

def test_pyramid_levels(tmp_path):
    store = PyramidStore(tmp_path, tile_size=64)
    img = np.random.default_rng(0).integers(0, 255, (128, 512), dtype=np.uint8)
    info = store.build("p1", img)
    assert info["num_levels"] == 4  # 512→256→128→64
    assert info["levels"][0]["tiles_x"] == 8
    assert store.tile_path("p1", 0, 0, 0).exists()
    assert store.info("p1")["width"] == 512
    # 최상위 레벨은 단일 타일 크기 이하
    top = info["levels"][-1]
    assert max(top["width"], top["height"]) <= 64


# --- M3 Anomaly Detector (MDL-10a) ---

def test_anomaly_model_learns_and_detects(schema):
    torch.manual_seed(0)
    m3 = build_model({"model": {"name": "anomaly_st", "width": 8}})
    m3.attach_loss(lambda o, t: None)  # 사용 안 함 — get_loss 오버라이드 확인
    opt = torch.optim.Adam(m3.student.parameters(), lr=1e-3)
    normal = torch.rand(4, 1, 32, 32) * 0.1 + 0.5  # 좁은 분포의 "양품"
    for _ in range(200):
        out = m3(normal)
        loss = m3.get_loss(out)["total"]
        opt.zero_grad(); loss.backward(); opt.step()
    m3.eval()
    th = m3.calibrate([normal], quantile=0.999, margin=2.0)
    anomalous = normal.clone()
    anomalous[0, 0, 10:20, 10:20] = 5.0  # 분포 밖
    amap = m3(anomalous)["logits"]
    assert amap[0, 0, 12:18, 12:18].max().item() > th  # 이상 영역 검출
    assert m3(normal)["logits"].max().item() <= th * 1.01  # 양품은 임계 이하


def test_anomaly_fusion_recheck(schema):
    """미지 결함 → unknown_anomaly 인스턴스 → 재검 판정 (룰 융합)."""
    cfg = load_config(CONFIG_ROOT / "system_default.yaml")
    cfg["stage2"]["tile_size"] = 128
    cfg["stage2"]["tile_overlap"] = 16
    m1 = build_model({"model": {"name": "roi_parser_fastscnn", "num_classes": 4, "width": 8}})
    m2 = build_model({"model": {"name": "unet_slim_d8", "width": 8, "heads": schema.heads()}})
    m3 = build_model({"model": {"name": "anomaly_st", "width": 8}})
    rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
    pipe = InspectionPipeline(m1, m2, schema, rules, cfg,
                              anomaly_model=m3, anomaly_threshold=1e9)  # 우선 비발동
    img = np.full((128, 512), 120, np.uint8)
    roi = np.zeros((32, 128), np.uint8)
    roi[4:28, 4:120] = 1
    pipe._stage1 = lambda t: roi.copy()

    res = pipe.inspect(img, "quiet")
    assert "anomaly" in res.latency_ms
    assert not [i for i in res.instances if i.defect_class == "unknown_anomaly"]

    pipe.anomaly_threshold = -1.0  # 전 픽셀 발동 → ROI 내 이상 인스턴스 생성
    res2 = pipe.inspect(img, "loud")
    anoms = [i for i in res2.instances if i.defect_class == "unknown_anomaly"]
    assert anoms and res2.verdict in ("RECHECK", "NG")
    assert all(i.roi in schema.defect_classes for i in anoms)  # ROI 게이팅


def test_wildcard_rule(schema):
    from cellseg.inference.blob import DefectInstance
    from cellseg.inference.rules import Rule
    rule = Rule(roi="*", defect_class="unknown_anomaly", score_th=0.0,
                min_area_px=2, verdict="RECHECK")
    inst = DefectInstance(roi="insulation", defect_class="unknown_anomaly",
                          class_index=-1, area_px=5, bbox=(0, 0, 2, 3),
                          centroid=(1, 1), score_mean=.1, score_max=.2,
                          elongation=1.5)
    assert rule.matches_instance(inst)


# --- 데이터셋 도구 (DST-05/06) ---

def test_phash_dedup():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (64, 256), dtype=np.uint8)
    b = (a.astype(np.int16) + rng.integers(-2, 3, a.shape)).clip(0, 255).astype(np.uint8)
    c = rng.integers(0, 255, (64, 256), dtype=np.uint8)  # 무관 이미지
    hs = {"a": phash(a), "b": phash(b), "c": phash(c)}
    assert hamming(hs["a"], hs["b"]) <= 4
    assert hamming(hs["a"], hs["c"]) > 4
    groups = group_near_duplicates(hs)
    assert ["a", "b"] in groups
    assert not any("c" in g for g in groups)


def test_coco_roundtrip(tmp_path, schema):
    label = np.zeros((64, 512), np.uint8)
    label[10:14, 20:26] = 1   # pin_hole 24px
    label[30, 100:130] = 2    # scratch 30px
    path = tmp_path / "coco.json"
    coco = export_coco([("img1", (64, 512), {"electrode": label})], schema, path)
    assert len(coco["annotations"]) == 2
    assert any(c["name"] == "electrode/pin_hole" for c in coco["categories"])

    back = import_coco(path, schema)
    rt = back["img1"]["electrode"]
    assert (rt == 1).sum() == 24
    assert (rt == 2).sum() == 30
