"""E2E 워크플로 테스트: 이미지 인제스트 → 라벨 → 데이터셋 → 학습 → 추론."""
import io
import time

import numpy as np
import pytest
from PIL import Image


@pytest.fixture()
def client(tmp_path):
    pytest.importorskip("fastapi.testclient")
    from fastapi.testclient import TestClient

    from cellseg.config import load_config
    from cellseg import CONFIG_ROOT
    from cellseg.service.app import create_app

    # data_root를 tmp로 두어 raw/datasets/runs가 격리되게 config 오버라이드.
    # create_app은 자기 모듈 네임스페이스의 load_config를 참조하므로 그 이름을 패치한다.
    cfg = load_config(CONFIG_ROOT / "system_default.yaml")
    cfg["storage"]["data_root"] = str(tmp_path)
    import cellseg.service.app as app_mod
    orig = app_mod.load_config
    app_mod.load_config = lambda *a, **k: cfg
    try:
        app = create_app(db_path=tmp_path / "db.sqlite",
                         registry_path=tmp_path / "reg.json",
                         pyramid_root=tmp_path / "pyr", label_root=tmp_path / "lbl")
    finally:
        app_mod.load_config = orig
    return TestClient(app)


def _defect_image(seed):
    rng = np.random.default_rng(seed)
    img = rng.normal(140, 6, (128, 256)).clip(0, 255).astype(np.uint8)
    img[40:44, 60:64] = 20   # pin_hole 같은 어두운 점
    img[80, 100:140] = 15    # scratch
    return img


def _label_for(img):
    lbl = np.zeros((*img.shape, 4), np.uint8)
    lbl[..., 3] = 255
    lbl[40:44, 60:64, 0] = 1   # electrode pin_hole (class 1)
    lbl[80, 100:140, 0] = 2    # scratch (class 2)
    return lbl


def test_workflow_home_and_summary(client):
    assert "워크플로" in client.get("/").text
    s = client.get("/api/workflow/summary").json()
    assert s == {"images": 0, "labeled": 0, "datasets": 0, "models": 0, "inspections": 0}


def test_full_workflow_ingest_to_inference(client):
    # 1) 이미지 인제스트
    files = []
    for i in range(4):
        buf = io.BytesIO()
        Image.fromarray(_defect_image(i)).save(buf, "PNG")
        buf.seek(0)
        files.append(("files", (f"im{i}.png", buf, "image/png")))
    assert client.post("/api/images/ingest", files=files).json()["ingested"] == 4
    assert len(client.get("/api/images").json()) == 4

    # 2) 라벨 저장 (electrode)
    for i in range(4):
        buf = io.BytesIO()
        Image.fromarray(_label_for(_defect_image(i))).save(buf, "PNG")
        buf.seek(0)
        r = client.put(f"/api/labels/im{i}/defect/electrode", params={"author": "t"},
                       files={"file": ("l.png", buf, "image/png")})
        assert r.status_code == 200
    labeled = [im for im in client.get("/api/images").json() if im["labeled"]]
    assert len(labeled) == 4

    # 3) 데이터셋
    r = client.post("/api/datasets", json={"dataset_id": "ds", "image_ids": [f"im{i}" for i in range(4)],
                                           "val_ratio": 0.25, "test_ratio": 0.25}).json()
    assert r["version"] == 1 and r["num_items"] == 4

    # 4) 학습 (초소형)
    r = client.post("/api/train", json={"dataset_id": "ds", "version": 1,
                                        "max_iters": 30, "crop_size": 128, "width": 8}).json()
    assert "job_id" in r, r
    job = r["job_id"]
    for _ in range(120):
        st = client.get(f"/api/train/jobs/{job}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(1)
    assert st["status"] == "completed", st.get("message", "")
    assert st["model_version_id"]
    assert len(client.get("/api/models").json()) == 1

    # 5) 모델 로드 + 추론
    r = client.post("/api/inference/load",
                    json={"model_version_id": st["model_version_id"], "roi": "electrode"})
    assert r.status_code == 200 and r.json()["loaded"] == st["model_version_id"]
    r = client.post("/api/inference/run_all").json()
    assert r["inspected"] == 4
    # 판정이 기록되고 갤러리에 반영
    imgs = client.get("/api/images").json()
    assert all(im["verdict"] in ("OK", "NG", "RECHECK") for im in imgs)
    # 뷰어 인스턴스 API
    v = client.get("/api/images/im0/instances").json()
    assert v["verdict"] in ("OK", "NG", "RECHECK")


def _roi_mask():
    m = np.zeros((128, 256), np.uint8)
    m[:, :100] = 1     # electrode
    m[:, 100:180] = 2  # insulation
    m[:, 180:] = 3     # tab
    return m


def test_two_stage_roi_then_defect(client):
    """(A) 방향: ROI 라벨 → M1 학습 → M2 학습 → 2-스테이지 실추론."""
    n = 4
    for i in range(n):
        buf = io.BytesIO()
        Image.fromarray(_defect_image(i)).save(buf, "PNG")
        buf.seek(0)
        client.post("/api/images/ingest",
                    files=[("files", (f"c{i}.png", buf, "image/png"))])
        rb = io.BytesIO(); Image.fromarray(_roi_mask()).save(rb, "PNG"); rb.seek(0)
        r = client.put(f"/api/labels/c{i}/roi", params={"author": "t"},
                       files={"file": ("roi.png", rb, "image/png")})
        assert r.status_code == 200, r.text
        assert r.json()["rois"]["electrode"] > 0
        db = io.BytesIO(); Image.fromarray(_label_for(_defect_image(i))).save(db, "PNG")
        db.seek(0)
        client.put(f"/api/labels/c{i}/defect/electrode", params={"author": "t"},
                   files={"file": ("d.png", db, "image/png")})

    client.post("/api/datasets", json={"dataset_id": "ds", "image_ids": [f"c{i}" for i in range(n)],
                                       "val_ratio": 0.25, "test_ratio": 0.0})

    def train(target, crop, extra=None):
        body = {"dataset_id": "ds", "version": 1, "target": target,
                "max_iters": 40, "crop_size": crop, "width": 8}
        if extra:
            body.update(extra)
        job = client.post("/api/train", json=body).json()["job_id"]
        for _ in range(180):
            st = client.get(f"/api/train/jobs/{job}").json()
            if st["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(1)
        assert st["status"] == "completed", st.get("message", "")
        return st["model_version_id"]

    m1 = train("roi", 64, {"downscale": 4})
    m2 = train("defect", 128)

    r = client.post("/api/inference/load",
                    json={"model_version_id": m2, "m1_model_version_id": m1}).json()
    assert r["mode"] == "2-stage" and r["m1"] == m1

    r = client.post("/api/inference/run_all").json()
    assert r["inspected"] == n

    # M1이 실제로 여러 ROI로 분할하는지 (단일 값 스텁이 아님)
    import torch
    pipe = client.app.state.pipeline
    v = client.get("/api/images/c0/raw")
    arr = np.asarray(Image.open(io.BytesIO(v.content)))
    roi_out = pipe._stage1(torch.from_numpy(arr.copy()).float().div(255)[None, None])
    assert len(np.unique(roi_out)) >= 2


def test_roi_label_rejects_out_of_range(client):
    buf = io.BytesIO()
    Image.fromarray(_defect_image(0)).save(buf, "PNG")
    buf.seek(0)
    client.post("/api/images/ingest", files=[("files", ("z.png", buf, "image/png"))])
    bad = np.full((16, 16), 9, np.uint8)
    b = io.BytesIO(); Image.fromarray(bad).save(b, "PNG"); b.seek(0)
    r = client.put("/api/labels/z/roi", files={"file": ("x.png", b, "image/png")})
    assert r.status_code == 400


def test_roi_template_apply(client):
    """공정·모델 ROI 템플릿 → 크기 다른 이미지들에 정규화 좌표로 일괄 적용."""
    for i, (w, h) in enumerate([(256, 128), (300, 150)]):
        buf = io.BytesIO()
        Image.fromarray((np.random.rand(h, w) * 255).astype(np.uint8)).save(buf, "PNG")
        buf.seek(0)
        client.post("/api/images/ingest", files=[("files", (f"t{i}.png", buf, "image/png"))])

    assert len(client.get("/api/processes").json()) == 8
    regions = [{"roi": "electrode", "shape": "rect", "coords": [0.0, 0.0, 0.4, 1.0]},
               {"roi": "insulation", "shape": "rect", "coords": [0.4, 0.0, 0.7, 1.0]},
               {"roi": "tab", "shape": "rect", "coords": [0.7, 0.0, 1.0, 1.0]}]
    r = client.post("/api/roi-templates",
                    json={"process": "notching", "model": "A1", "regions": regions}).json()
    tid = r["id"]
    assert tid == "notching__A1"

    ap = client.post(f"/api/roi-templates/{tid}/apply", json={}).json()
    assert ap["applied"] == 2

    # 크기 다른 이미지(300x150)에도 정규화 좌표가 스케일되어 저장됨
    g = client.get("/api/labels/t1/roi")
    assert g.status_code == 200
    mask = np.asarray(Image.open(io.BytesIO(g.content)))
    assert mask.shape == (150, 300)
    assert set(np.unique(mask).tolist()) == {1, 2, 3}
    # 좌측 40%는 electrode(1)
    assert (mask[:, :120] == 1).all()

    # dx 조정 + 저장
    ap2 = client.post(f"/api/roi-templates/{tid}/apply",
                      json={"dx": 15, "save_adjust": True}).json()
    assert ap2["dx"] == 15
    assert client.get(f"/api/roi-templates/{tid}").json()["adjust"]["dx"] == 15

    # 알 수 없는 ROI 거부
    bad = client.post("/api/roi-templates",
                      json={"process": "notching", "model": "B", "regions":
                            [{"roi": "nope", "shape": "rect", "coords": [0, 0, 1, 1]}]})
    assert bad.status_code == 400

    # 페이지 렌더
    assert "ROI 템플릿" in client.get("/roi-templates").text


def test_train_requires_existing_dataset(client):
    r = client.post("/api/train", json={"dataset_id": "nope", "version": 1})
    assert r.status_code == 404


def test_inference_requires_loaded_model(client):
    r = client.post("/api/inference/run_all")
    assert r.status_code == 503
