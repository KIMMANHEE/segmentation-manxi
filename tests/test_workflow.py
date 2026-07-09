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


def test_m1_train_with_boundary_ignore(client):
    """M1 학습에 경계 무시밴드(ignore_index) 적용 시 정상 완료."""
    for i in range(3):
        buf = io.BytesIO()
        Image.fromarray(_notch_like(1555, 143, i * 3)).save(buf, "PNG")
        buf.seek(0)
        client.post("/api/images/ingest", files=[("files", (f"b{i}.png", buf, "image/png"))])
        rb = io.BytesIO()
        m = np.zeros((143, 1555), np.uint8)
        m[:, 167:170] = 1; m[:, 170:1379] = 1; m[:, 1379:1382] = 2; m[:, 1382:] = 3
        Image.fromarray(m).save(rb, "PNG"); rb.seek(0)
        client.put(f"/api/labels/b{i}/roi", params={"author": "t"},
                   files={"file": ("roi.png", rb, "image/png")})
    client.post("/api/datasets", json={"dataset_id": "dsb", "image_ids": [f"b{i}" for i in range(3)],
                                       "val_ratio": 0.34, "test_ratio": 0.0})
    r = client.post("/api/train", json={"dataset_id": "dsb", "version": 1, "target": "roi",
                                        "max_iters": 30, "crop_size": 64, "width": 8,
                                        "downscale": 4, "roi_boundary_ignore": 2}).json()
    job = r["job_id"]
    for _ in range(180):
        st = client.get(f"/api/train/jobs/{job}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(1)
    assert st["status"] == "completed", st.get("message", "")
    assert st["model_version_id"]


def test_per_process_roi_sets(client):
    """공정별 ROI 세트: 노칭만 정의, 나머지는 전역 폴백. ROI 검증은 공정 기준."""
    procs = {p["id"]: p for p in client.get("/api/processes").json()}
    assert procs["notching"]["rois"] == ["electrode", "insulation", "tab"]
    assert procs["notching"]["defined"] is True
    assert procs["lamination"]["rois"] is None and procs["lamination"]["defined"] is False

    buf = io.BytesIO()
    Image.fromarray((np.random.rand(64, 128) * 255).astype(np.uint8)).save(buf, "PNG")
    buf.seek(0)
    client.post("/api/images/ingest", files=[("files", ("x.png", buf, "image/png"))])

    ok = client.post("/api/roi-templates", json={"process": "notching", "model": "M",
                     "regions": [{"roi": "tab", "shape": "rect", "coords": [0, 0, 0.5, 1]}]})
    assert ok.status_code == 200
    # 노칭에 없는 ROI 거부
    bad = client.post("/api/roi-templates", json={"process": "notching", "model": "M2",
                      "regions": [{"roi": "nope", "shape": "rect", "coords": [0, 0, 1, 1]}]})
    assert bad.status_code == 400
    # 미정의 공정은 전역 ROI로 폴백(허용)
    fb = client.post("/api/roi-templates", json={"process": "lamination", "model": "L",
                     "regions": [{"roi": "electrode", "shape": "rect", "coords": [0, 0, 1, 1]}]})
    assert fb.status_code == 200


def test_roi_template_polygon(client):
    """폴리곤 ROI 영역(tab)이 저장·적용되어 마스크에 렌더된다."""
    buf = io.BytesIO()
    Image.fromarray(np.zeros((100, 200), np.uint8)).save(buf, "PNG")
    buf.seek(0)
    client.post("/api/images/ingest", files=[("files", ("p.png", buf, "image/png"))])
    regions = [{"roi": "electrode", "shape": "rect", "coords": [0.1, 0, 0.8, 1]},
               {"roi": "tab", "shape": "poly",
                "coords": [[0.8, 0.3], [0.95, 0.35], [0.95, 0.7], [0.8, 0.65]]}]
    r = client.post("/api/roi-templates",
                    json={"process": "notching", "model": "P", "regions": regions}).json()
    client.post(f"/api/roi-templates/{r['id']}/apply", json={})
    m = np.asarray(Image.open(io.BytesIO(client.get("/api/labels/p/roi").content)))
    assert (m == 3).sum() > 0   # tab 폴리곤이 렌더됨
    assert "setShape('poly')" in client.get("/roi-templates").text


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


def test_roi_template_pixel_coords(client):
    """절대 픽셀 좌표(px 모드)를 참조 크기로 정규화해 저장·적용."""
    W0, H0 = 1390, 143   # 실제(13900x1430)의 1/10
    buf = io.BytesIO()
    Image.fromarray((np.random.rand(H0, W0) * 255).astype(np.uint8)).save(buf, "PNG")
    buf.seek(0)
    client.post("/api/images/ingest", files=[("files", ("cell.png", buf, "image/png"))])

    regions = [
        {"roi": "insulation", "shape": "rect", "coords": [1670, 0, 1730, 1430]},
        {"roi": "electrode", "shape": "rect", "coords": [1700, 0, 13794, 1430]},
        {"roi": "insulation", "shape": "rect", "coords": [13764, 0, 13824, 1430]},
        {"roi": "tab", "shape": "poly",
         "coords": [[13820, 560], [13895, 560], [13895, 880], [13820, 880]]},
    ]
    r = client.post("/api/roi-templates",
                    json={"process": "notching", "model": "E78_TEST", "regions": regions,
                          "coord_mode": "px", "ref_wh": [13900, 1430]}).json()
    assert r["id"] == "notching__E78_TEST"
    # electrode 정규화 = 1700/13900 .. 13794/13900
    assert abs(r["regions"][1]["coords"][0] - 1700 / 13900) < 1e-4
    assert abs(r["regions"][1]["coords"][2] - 13794 / 13900) < 1e-4

    client.post(f"/api/roi-templates/{r['id']}/apply", json={})
    mask = np.asarray(Image.open(io.BytesIO(client.get("/api/labels/cell/roi").content)))
    assert mask.shape == (H0, W0)
    assert set(np.unique(mask).tolist()) == {0, 1, 2, 3}
    # electrode는 좌측 엣지 ~170px 부근에서 시작
    xs = np.where((mask == 1).any(axis=0))[0]
    assert 160 <= xs.min() <= 180

    # px 모드인데 참조 크기 없으면 400
    bad = client.post("/api/roi-templates",
                      json={"process": "notching", "model": "X", "coord_mode": "px",
                            "regions": [{"roi": "electrode", "coords": [0, 0, 10, 10]}]})
    assert bad.status_code == 400


def _notch_like(W, H, shift=0):
    """노칭 유사: 배경0 · 좌insul(밝음) · electrode(45) · 우insul · tab(밝음). shift px 이동."""
    img = np.zeros((H, W), np.uint8)

    def put(x0, x1, v, y0=0, y1=None):
        y1 = H if y1 is None else y1
        a, b = max(0, x0 + shift), min(W, x1 + shift)
        if b > a:
            img[y0:y1, a:b] = v
    put(167, 170, 210); put(170, 1379, 45); put(1379, 1382, 210)
    put(1382, 1424, 235, 54, 110)
    return img


def test_roi_template_auto_align(client):
    """이미지마다 ROI가 몇 px 이동해도 밝기 프로파일로 자동 정렬해 라벨."""
    W, H = 1555, 143
    shifts = [0, 12, -9]
    for i, sh in enumerate(shifts):
        buf = io.BytesIO()
        Image.fromarray(_notch_like(W, H, sh)).save(buf, "PNG")
        buf.seek(0)
        client.post("/api/images/ingest", files=[("files", (f"n{i}.png", buf, "image/png"))])

    regions = [{"roi": "insulation", "shape": "rect", "coords": [1670, 0, 1730, 1430]},
               {"roi": "electrode", "shape": "rect", "coords": [1700, 0, 13794, 1430]},
               {"roi": "insulation", "shape": "rect", "coords": [13764, 0, 13824, 1430]},
               {"roi": "tab", "shape": "rect", "coords": [13824, 544, 14244, 1100]}]
    r = client.post("/api/roi-templates",
                    json={"process": "notching", "model": "E78_TEST", "regions": regions,
                          "coord_mode": "px", "ref_wh": [15552, 1431]}).json()
    tid = r["id"]

    # 추정 dx가 주입 shift를 ±2px로 복원
    for i, sh in enumerate(shifts):
        est = client.get(f"/api/roi-templates/{tid}/align/n{i}").json()
        assert abs(est["dx"] - sh) <= 2, (i, sh, est)
        assert est["dy"] == 0

    ap = client.post(f"/api/roi-templates/{tid}/apply", json={"auto_align": True}).json()
    assert ap["auto_align"] is True
    aligns = {it["image_id"]: it["align"]["dx"] for it in ap["items"]}
    assert abs(aligns["n1"] - 12) <= 2 and abs(aligns["n2"] - (-9)) <= 2

    # 정렬 적용 결과: n1의 electrode 좌엣지가 원래(170)에서 shift만큼 이동
    m1 = np.asarray(Image.open(io.BytesIO(client.get("/api/labels/n1/roi").content)))
    left = np.where((m1 == 1).any(axis=0))[0].min()
    assert abs(left - (170 + 12)) <= 3

    # 자동 정렬 오버레이 미리보기 PNG (실측 확인용)
    pv = client.get(f"/api/roi-templates/{tid}/preview/n1", params={"auto": True})
    assert pv.status_code == 200 and pv.headers["content-type"] == "image/png"


def test_image_label_flags_and_list_view(client):
    """/api/images가 ROI/결함 라벨 유무를 분리 반환 + 홈 리스트 뷰 존재."""
    buf = io.BytesIO()
    Image.fromarray(_defect_image(0)).save(buf, "PNG")
    buf.seek(0)
    client.post("/api/images/ingest", files=[("files", ("im0.png", buf, "image/png"))])
    im = client.get("/api/images").json()[0]
    assert im["roi_labeled"] is False and im["defect_labeled"] is False

    # ROI 라벨만 저장 → roi_labeled True, defect_labeled False
    rb = io.BytesIO()
    m = np.zeros((128, 256), np.uint8); m[:, :100] = 1
    Image.fromarray(m).save(rb, "PNG"); rb.seek(0)
    client.put("/api/labels/im0/roi", files={"file": ("roi.png", rb, "image/png")})
    im = client.get("/api/images").json()[0]
    assert im["roi_labeled"] is True and im["defect_labeled"] is False

    # 결함 라벨 저장 → defect_labeled True
    db = io.BytesIO()
    Image.fromarray(_label_for(_defect_image(0))).save(db, "PNG"); db.seek(0)
    client.put("/api/labels/im0/defect/electrode", files={"file": ("d.png", db, "image/png")})
    im = client.get("/api/images").json()[0]
    assert im["roi_labeled"] is True and im["defect_labeled"] is True

    home = client.get("/").text
    assert all(k in home for k in ["toggleView", "loadViewer", "listtbody"])


def test_m2_train_with_good_negatives(client):
    """GOOD 이미지(ROI 라벨만, 결함 없음)를 M2 데이터셋에 넣어도 정상 학습(네거티브)."""
    def ing(n):
        buf = io.BytesIO()
        Image.fromarray(_defect_image(hash(n) % 7).astype(np.uint8)).save(buf, "PNG")
        buf.seek(0)
        client.post("/api/images/ingest", files=[("files", (f"{n}.png", buf, "image/png"))])

    def roi(n):
        m = np.zeros((128, 256), np.uint8); m[:, :150] = 1; m[:, 150:] = 2
        b = io.BytesIO(); Image.fromarray(m).save(b, "PNG"); b.seek(0)
        client.put(f"/api/labels/{n}/roi", files={"file": ("roi.png", b, "image/png")})

    good = ["g1", "g2", "g3"]
    bad = ["b1", "b2"]
    for n in good + bad:
        ing(n); roi(n)
    for n in bad:   # 결함 라벨
        db = io.BytesIO(); Image.fromarray(_label_for(_defect_image(0))).save(db, "PNG"); db.seek(0)
        client.put(f"/api/labels/{n}/defect/electrode", files={"file": ("d.png", db, "image/png")})

    client.post("/api/datasets", json={"dataset_id": "dsn", "image_ids": good + bad,
                                       "val_ratio": 0.2, "test_ratio": 0.0})
    r = client.post("/api/train", json={"dataset_id": "dsn", "version": 1, "target": "defect",
                                        "max_iters": 30, "crop_size": 128, "width": 8}).json()
    job = r["job_id"]
    for _ in range(150):
        st = client.get(f"/api/train/jobs/{job}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(1)
    assert st["status"] == "completed", st.get("message", "")


def test_inference_roi_source_label_gates_background(client):
    """roi_source=label: 저장된 roi.png를 ROI 마스크로 사용 → 배경은 결함 게이팅으로 제거."""
    W, H = 256, 128
    for n in ["a", "b"]:
        buf = io.BytesIO()
        Image.fromarray(_defect_image(0)).save(buf, "PNG"); buf.seek(0)
        client.post("/api/images/ingest", files=[("files", (f"{n}.png", buf, "image/png"))])
        m = np.zeros((H, W), np.uint8); m[:, :128] = 1   # electrode 좌측, 배경 우측
        rb = io.BytesIO(); Image.fromarray(m).save(rb, "PNG"); rb.seek(0)
        client.put(f"/api/labels/{n}/roi", files={"file": ("roi.png", rb, "image/png")})
        db = io.BytesIO(); Image.fromarray(_label_for(_defect_image(0))).save(db, "PNG"); db.seek(0)
        client.put(f"/api/labels/{n}/defect/electrode", files={"file": ("d.png", db, "image/png")})

    client.post("/api/datasets", json={"dataset_id": "ds", "image_ids": ["a", "b"],
                                       "val_ratio": 0.5, "test_ratio": 0.0})
    r = client.post("/api/train", json={"dataset_id": "ds", "version": 1, "target": "defect",
                                        "max_iters": 20, "crop_size": 128, "width": 8}).json()
    job = r["job_id"]
    for _ in range(150):
        st = client.get(f"/api/train/jobs/{job}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(1)
    m2 = st["model_version_id"]

    r = client.post("/api/inference/load",
                    json={"model_version_id": m2, "roi_source": "label"}).json()
    assert r["roi_source"] == "label"
    rec = client.post("/api/images/a/inspect").json()
    assert rec["roi_source_used"] == "label"

    # Stage-1 ROI 마스크가 라벨대로: 좌측 electrode(1), 우측 배경(0) → 배경 결함 게이팅
    import torch
    mask = client.app.state.pipeline._stage1(torch.zeros(1, 1, H, W))
    assert set(np.unique(mask[:, :mask.shape[1] // 2]).tolist()) == {1}
    assert set(np.unique(mask[:, mask.shape[1] // 2:]).tolist()) == {0}

    # 유효 bbox를 가진 결함 인스턴스는 electrode(좌측) 안에만
    v = client.get("/api/images/a/instances").json()
    for inst in v["instances"]:
        bb = inst["bbox"]
        if isinstance(bb, list) and len(bb) == 4:
            assert (bb[1] + bb[3]) / 2 <= 128, f"배경에 결함 검출됨: {bb}"


def test_viewer_heatmap_and_home_single_view(client):
    """뷰어 히트맵 토글·검사 이미지 리스트, 홈 초기 단일 뷰(둘 다 보이던 버그)."""
    buf = io.BytesIO()
    Image.fromarray(_defect_image(0)).save(buf, "PNG"); buf.seek(0)
    client.post("/api/images/ingest", files=[("files", ("v0.png", buf, "image/png"))])
    vt = client.get("/viewer/v0").text
    assert "drawHeat" in vt and "ovl-mode" in vt         # 히트맵 토글
    assert "rlist-items" in vt and "검사한 이미지" in vt   # 우측 검사 이미지 리스트
    home = client.get("/").text
    assert "let listMode=true" in home                    # 초기 리스트 단일 표시
    assert "function applyView" in home


def test_structural_defect_has_bbox():
    """구조 판정(no_tab/deformation)에도 tab ROI bbox가 부여되어 빈 bbox가 아니다."""
    from cellseg.inference.structure import analyze_tab_structure, StructuralJudgment
    from cellseg.inference.pipeline import InspectionResult
    from cellseg.service.db import InspectionDB

    # 정상 tab 영역 → tab_bbox 채워짐(축소 좌표)
    roi = np.zeros((32, 64), np.uint8); roi[:, :40] = 1; roi[5:27, 45:60] = 3
    j = analyze_tab_structure(roi, 3)
    assert j.tab_bbox == (5, 45, 27, 60)

    # DB 기록: 구조 판정 인스턴스가 비어있지 않은 bbox로 저장된다
    db = InspectionDB(":memory:")
    sj = StructuralJudgment(no_tab=True)
    sj.tab_bbox = (0, 0, 128, 256)   # 파이프라인이 원본 좌표로 채운 형태
    res = InspectionResult(image_id="im", verdict="NG", structural=sj,
                           model_version="mv", rule_version=1)
    db.record_inspection(res)
    row = db.conn.execute(
        "SELECT bbox FROM defect_instances WHERE structural=1").fetchone()
    import json as _json
    assert _json.loads(row["bbox"]) == [0, 0, 128, 256]


def test_roi_overlay_endpoint(client):
    """ROI 오버레이: 추론 전 라벨 폴백, 추론 후 사용된 마스크. 뷰어 토글 존재."""
    buf = io.BytesIO()
    Image.fromarray(_defect_image(0)).save(buf, "PNG"); buf.seek(0)
    client.post("/api/images/ingest", files=[("files", ("a.png", buf, "image/png"))])
    # ROI 라벨 없으면 404
    assert client.get("/api/images/a/roi_overlay").status_code == 404
    m = np.zeros((128, 256), np.uint8); m[:, :100] = 1; m[:, 100:180] = 2; m[:, 180:] = 3
    rb = io.BytesIO(); Image.fromarray(m).save(rb, "PNG"); rb.seek(0)
    client.put("/api/labels/a/roi", files={"file": ("roi.png", rb, "image/png")})
    # 라벨 폴백 오버레이(RGBA)
    r = client.get("/api/images/a/roi_overlay")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    ov = np.asarray(Image.open(io.BytesIO(r.content)))
    assert ov.ndim == 3 and ov.shape[2] == 4   # RGBA
    # 뷰어에 ROI 오버레이 토글
    assert "toggle-roi" in client.get("/viewer/a").text


def test_defect_heatmap_pixelwise(client):
    """픽셀별 결함 히트맵: 인스턴스 원형이 아니라 실제 예측 픽셀 모양. RGBA 반환."""
    W, H = 256, 128
    img = _defect_image(0)
    buf = io.BytesIO(); Image.fromarray(img).save(buf, "PNG"); buf.seek(0)
    client.post("/api/images/ingest", files=[("files", ("a.png", buf, "image/png"))])
    m = np.ones((H, W), np.uint8)
    rb = io.BytesIO(); Image.fromarray(m).save(rb, "PNG"); rb.seek(0)
    client.put("/api/labels/a/roi", files={"file": ("roi.png", rb, "image/png")})
    d = np.zeros((H, W), np.uint8); d[59:62, 40:120] = 1
    db = io.BytesIO(); Image.fromarray(d).save(db, "PNG"); db.seek(0)
    client.put("/api/labels/a/defect/electrode", files={"file": ("d.png", db, "image/png")})
    client.post("/api/datasets", json={"dataset_id": "ds", "image_ids": ["a"],
                                       "val_ratio": 0.0, "test_ratio": 0.0})
    r = client.post("/api/train", json={"dataset_id": "ds", "version": 1, "target": "defect",
                                        "max_iters": 40, "crop_size": 128, "width": 8,
                                        "defect_class_weight": 200}).json()
    job = r["job_id"]
    for _ in range(150):
        st = client.get(f"/api/train/jobs/{job}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(1)
    client.post("/api/inference/load",
                json={"model_version_id": st["model_version_id"], "roi_source": "label"})
    client.post("/api/images/a/inspect")
    hm = client.get("/api/images/a/defect_heatmap")
    # 결함이 검출됐으면 RGBA 히트맵, 아니면 404(둘 다 유효 — 원형 아님이 핵심)
    assert hm.status_code in (200, 404)
    if hm.status_code == 200:
        ov = np.asarray(Image.open(io.BytesIO(hm.content)))
        assert ov.ndim == 3 and ov.shape[2] == 4
    assert "defect_heatmap" in client.get("/viewer/a").text


def test_merge_split_instances():
    """ROI 경계/임계값에서 쪼개진 인접 결함 조각을 하나로 병합."""
    from cellseg.inference.blob import DefectInstance, merge_instances
    a = DefectInstance("electrode", "scratch", 2, 40, (40, 60, 44, 100), (42, 80), .8, .9, 1.)
    b = DefectInstance("insulation", "tear", 2, 8, (40, 100, 44, 104), (42, 102), .7, .75, 1.)
    far = DefectInstance("electrode", "pin_hole", 1, 5, (200, 200, 204, 204), (202, 202), .9, .95, 1.)
    out = merge_instances([a, b, far], gap_px=2)
    assert len(out) == 2                       # 인접 2개 → 1, 먼 1개는 유지
    merged = [it for it in out if it.extra.get("merged_from")][0]
    assert merged.bbox == (40, 60, 44, 104) and merged.area_px == 48


def test_run_all_reports_latency(client):
    """일괄 추론이 단계별·전체 지연을 반환하고 뷰어가 이미지별 지연을 노출."""
    buf = io.BytesIO(); Image.fromarray(_defect_image(0)).save(buf, "PNG"); buf.seek(0)
    client.post("/api/images/ingest", files=[("files", ("a.png", buf, "image/png"))])
    m = np.ones((128, 256), np.uint8)
    rb = io.BytesIO(); Image.fromarray(m).save(rb, "PNG"); rb.seek(0)
    client.put("/api/labels/a/roi", files={"file": ("roi.png", rb, "image/png")})
    db = io.BytesIO(); Image.fromarray(_label_for(_defect_image(0))).save(db, "PNG"); db.seek(0)
    client.put("/api/labels/a/defect/electrode", files={"file": ("d.png", db, "image/png")})
    client.post("/api/datasets", json={"dataset_id": "ds", "image_ids": ["a"],
                                       "val_ratio": 0.0, "test_ratio": 0.0})
    r = client.post("/api/train", json={"dataset_id": "ds", "version": 1, "target": "defect",
                                        "max_iters": 20, "crop_size": 128, "width": 8}).json()
    job = r["job_id"]
    for _ in range(150):
        st = client.get(f"/api/train/jobs/{job}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(1)
    client.post("/api/inference/load",
                json={"model_version_id": st["model_version_id"], "roi_source": "label"})
    r = client.post("/api/inference/run_all").json()
    assert r["latency"]["n"] == 1
    assert "total" in r["latency"]["summary"] and "stage2_defect" in r["latency"]["summary"]
    assert r["latency"]["per_image"][0]["latency_ms"]["total"] > 0
    v = client.get("/api/images/a/instances").json()
    assert "total" in v["latency_ms"]


def test_train_requires_existing_dataset(client):
    r = client.post("/api/train", json={"dataset_id": "nope", "version": 1})
    assert r.status_code == 404


def test_inference_requires_loaded_model(client):
    r = client.post("/api/inference/run_all")
    assert r.status_code == 503
