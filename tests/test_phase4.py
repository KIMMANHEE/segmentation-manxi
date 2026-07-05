"""Phase 4 테스트: 추론 백엔드, INT8 양자화 게이트, 에디터 API, 워크플로."""
import io

import numpy as np
import pytest
import torch
from PIL import Image

from cellseg import CONFIG_ROOT
from cellseg.config import load_class_schema, load_config
from cellseg.export import export_model
from cellseg.export.quantize import quantization_gate, quantize_onnx_int8
from cellseg.inference import InspectionPipeline, RuleEngine, RuleTable
from cellseg.inference.backends import (OrtBackend, TorchBackend,
                                        backend_parity_check, wrap_backend)
from cellseg.models import build_model
from cellseg.registry.workflows import (CLASS_ADDITION_STEPS,
                                        ClassAdditionWorkflow, OnboardingWizard)


@pytest.fixture(scope="module")
def schema():
    return load_class_schema()


@pytest.fixture(scope="module")
def m2(schema):
    return build_model({"model": {"name": "unet_slim_d8", "width": 8,
                                  "heads": schema.heads()}})


@pytest.fixture(scope="module")
def onnx_path(m2, tmp_path_factory):
    out = tmp_path_factory.mktemp("onnx")
    info = export_model(m2, out, input_spec=(1, 1, 128, 128))
    return info["onnx_path"]


# --- 백엔드 (3.2/3.3) ---

def test_backend_parity_torch_vs_ort(m2, onnx_path):
    par = backend_parity_check(TorchBackend(m2), OrtBackend(onnx_path),
                               (2, 1, 128, 128))
    assert par["passed"]
    assert all(v < 1e-3 for v in par["max_diffs"].values())


def test_torch_backend_fp16_flag(m2):
    from cellseg.inference.backends import TorchBackend
    # CPU에서는 fp16이 자동 비활성(autocast는 CUDA 전용) — 실행은 정상
    b_cpu = TorchBackend(m2, device="cpu", fp16=True)
    assert b_cpu.fp16 is False
    out = b_cpu(torch.randn(1, 1, 64, 64))["logits"]
    assert set(out) == {"electrode", "insulation", "tab"}


def test_pipeline_fp16_plumbing(schema, m2):
    # fp16 인자가 파이프라인→백엔드로 전달되는지 (CPU에선 비활성으로 귀결)
    cfg = load_config(CONFIG_ROOT / "system_default.yaml")
    cfg["stage2"]["tile_size"] = 128
    cfg["stage2"]["tile_overlap"] = 16
    m1 = build_model({"model": {"name": "roi_parser_fastscnn", "num_classes": 4, "width": 8}})
    rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
    pipe = InspectionPipeline(m1, m2, schema, rules, cfg, fp16=True)
    assert pipe.fp16 is True
    img = np.random.default_rng(0).normal(120, 8, (128, 512)).clip(0, 255).astype(np.uint8)
    assert pipe.inspect(img, "fp16").verdict in ("OK", "NG", "RECHECK")


def test_pipeline_runs_on_ort_backend(schema, m2, onnx_path):
    cfg = load_config(CONFIG_ROOT / "system_default.yaml")
    cfg["stage2"]["tile_size"] = 128
    cfg["stage2"]["tile_overlap"] = 16
    m1 = build_model({"model": {"name": "roi_parser_fastscnn", "num_classes": 4,
                                "width": 8}})
    rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
    pipe = InspectionPipeline(m1, OrtBackend(onnx_path), schema, rules, cfg)
    img = np.random.default_rng(0).normal(120, 8, (128, 512)).clip(0, 255).astype(np.uint8)
    res = pipe.inspect(img, "ort")
    assert res.verdict in ("OK", "NG", "RECHECK") and not res.fail_safe
    # 백엔드 간 핫스왑 (torch ↔ ort 동일 경로, INF-02)
    pipe.swap_stage2(m2, version="torch")
    assert pipe.m2.name == "torch"
    pipe.swap_stage2(OrtBackend(onnx_path), version="ort")
    assert pipe.m2.name == "onnxruntime"
    assert not pipe.inspect(img, "after_swap").fail_safe


def test_wrap_backend_idempotent(m2):
    b = wrap_backend(m2)
    assert wrap_backend(b) is b
    assert b.state_dict() is not None  # 체크포인트 경로 호환


def test_tensorrt_backend_requires_gpu(tmp_path):
    from cellseg.inference.backends import TensorRTBackend
    with pytest.raises(RuntimeError):
        TensorRTBackend(tmp_path / "fake.engine")  # TRT 미설치/미GPU 환경


# --- INT8 양자화 (MDL-05) ---

def test_int8_quantization_and_gate(onnx_path, tmp_path):
    rng = np.random.default_rng(0)
    calib = [rng.normal(128, 10, (128, 512)).clip(0, 255).astype(np.uint8)
             for _ in range(4)]
    meta = quantize_onnx_int8(onnx_path, tmp_path / "int8.onnx", calib,
                              tile=128, calib_batches=2)
    q8 = OrtBackend(tmp_path / "int8.onnx")
    out = q8(torch.rand(1, 1, 128, 128))["logits"]
    assert set(out) == {"electrode", "insulation", "tab"}
    assert meta["method"].startswith("entropy")


def test_quantization_gate_blocks_regression():
    ok, _ = quantization_gate({"instance_recall": .995}, {"instance_recall": .994})
    assert ok  # 0.1%p — 허용
    ok, fails = quantization_gate({"instance_recall": .995}, {"instance_recall": .99})
    assert not ok and "instance_recall" in fails[0]  # 0.5%p — 차단
    ok, fails = quantization_gate({"fa_per_image": 0.01}, {"fa_per_image": 0.5})
    assert not ok  # FA 급증 차단


# --- 라벨 에디터 API (LBL-02) ---

def test_editor_endpoints(tmp_path, schema):
    fastapi_tc = pytest.importorskip("fastapi.testclient")
    from cellseg.service.app import create_app
    app = create_app(db_path=tmp_path / "db.sqlite",
                     registry_path=tmp_path / "reg.json",
                     pyramid_root=tmp_path / "pyr", label_root=tmp_path / "lbl")
    client = fastapi_tc.TestClient(app)

    img = np.full((64, 256), 128, np.uint8)
    app.state.pyramids.build("e1", img)
    roi = np.zeros((64, 256), np.uint8)
    roi[10:50, 10:200] = 1
    app.state.labels.save_roi_label("e1", roi, author="sys")

    assert "라벨 에디터" in client.get("/editor/e1").text
    assert client.get("/api/labels/e1/defect/electrode").status_code == 404

    lbl = np.zeros((64, 256, 4), np.uint8)
    lbl[..., 3] = 255
    lbl[20:24, 20:24, 0] = 1     # ROI 내부 정상
    lbl[2, 2, 0] = 2             # ROI 밖 → 린트
    buf = io.BytesIO()
    Image.fromarray(lbl).save(buf, "PNG")
    buf.seek(0)
    r = client.put("/api/labels/e1/defect/electrode", params={"author": "kim"},
                   files={"file": ("l.png", buf, "image/png")})
    assert r.status_code == 200
    assert any(i["kind"] == "outside_roi" for i in r.json()["lint_issues"])

    r = client.get("/api/labels/e1/defect/electrode")
    arr = np.asarray(Image.open(io.BytesIO(r.content)))
    ch = arr[..., 0] if arr.ndim == 3 else arr
    assert (ch == 1).sum() == 16  # 저장 왕복 무손실


# --- 워크플로 (MDL-08/09) ---

def test_class_addition_workflow(tmp_path, schema):
    wf = ClassAdditionWorkflow(tmp_path / "wf.json", roi="electrode",
                               class_name="island")
    assert wf.verify_schema(schema)
    with pytest.raises(ValueError):
        wf.complete_step("rule_added", actor="kim")  # 순서 강제
    for step in CLASS_ADDITION_STEPS[:5]:
        wf.complete_step(step, actor="kim")
    table = RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml")
    assert wf.verify_rule(table)
    assert wf.progress["next_step"] == "regression_passed"
    # 영속성
    wf2 = ClassAdditionWorkflow(tmp_path / "wf.json", roi="x", class_name="y")
    assert wf2.progress["done"] == 5


def test_onboarding_wizard(tmp_path, schema):
    oz = OnboardingWizard(tmp_path / "ob.json", "typeB", schema, per_bin_target=5)
    total = oz.progress["cells_total"]
    # 픽셀 결함 클래스 × 3구간 + 구조 판정 2종
    n_defect = sum(len(v) for v in schema.defect_classes.values())
    assert total == n_defect * 3 + 2
    oz.record_samples("electrode", "pin_hole", "2-10px", 5)
    assert oz.progress["cells_done"] == 1
    with pytest.raises(KeyError):
        oz.record_samples("electrode", "bogus", "2-10px")
    oz.record_from_statistics({"scratch": {"size_bins": {"10-100px": 7}}}, schema)
    assert oz.progress["cells_done"] == 2
    needed = oz.progress["most_needed"]
    assert needed and needed[0]["collected"] == 0
