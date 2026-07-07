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


def test_train_requires_existing_dataset(client):
    r = client.post("/api/train", json={"dataset_id": "nope", "version": 1})
    assert r.status_code == 404


def test_inference_requires_loaded_model(client):
    r = client.post("/api/inference/run_all")
    assert r.status_code == 503
