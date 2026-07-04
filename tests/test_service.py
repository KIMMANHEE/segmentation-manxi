import io

import numpy as np
import pytest
from PIL import Image

from cellseg import CONFIG_ROOT
from cellseg.config import load_class_schema, load_config
from cellseg.inference import InspectionPipeline, RuleEngine, RuleTable
from cellseg.models import build_model
from cellseg.service.db import InspectionDB


@pytest.fixture(scope="module")
def pipeline():
    schema = load_class_schema()
    cfg = load_config(CONFIG_ROOT / "system_default.yaml")
    cfg["stage2"]["tile_size"] = 128
    cfg["stage2"]["tile_overlap"] = 16
    m1 = build_model({"model": {"name": "roi_parser_fastscnn", "num_classes": 4, "width": 8}})
    m2 = build_model({"model": {"name": "unet_slim_d8", "width": 8, "heads": schema.heads()}})
    rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
    return InspectionPipeline(m1, m2, schema, rules, cfg, model_version="mv_t")


def test_db_records_and_stats(pipeline, flat_image):
    db = InspectionDB()
    res = pipeline.inspect(flat_image, "img1")
    db.upsert_image("img1", meta={"lot": "lotA"}, w=512, h=128)
    insp_id = db.record_inspection(res)
    assert insp_id == 1
    stats = db.statistics()
    assert stats["num_inspections"] == 1
    found = db.search_inspections(verdict=res.verdict)
    assert found and found[0]["image_id"] == "img1"


def test_db_review_queue():
    db = InspectionDB()

    class FakeResult:
        image_id = "x"; model_version = "m"; rule_version = 1
        verdict = "NG"; fail_safe = False; latency_ms = {}
        structural = None
        from cellseg.inference.blob import DefectInstance
        instances = [DefectInstance(roi="electrode", defect_class="pin_hole",
                                    class_index=1, area_px=4, bbox=(0, 0, 2, 2),
                                    centroid=(1, 1), score_mean=0.8, score_max=0.9,
                                    elongation=1.0)]

    db.record_inspection(FakeResult())
    db.tag_instance(1, "fp")  # 과검 태깅 (RES-14)
    queue = db.review_queue()
    assert len(queue) == 1 and queue[0]["review_tag"] == "fp"
    with pytest.raises(ValueError):
        db.tag_instance(1, "bogus")


def test_api_endpoints(pipeline, flat_image, tmp_path):
    httpx = pytest.importorskip("fastapi.testclient")
    from cellseg.service.app import create_app
    app = create_app(db_path=tmp_path / "db.sqlite",
                     registry_path=tmp_path / "reg.json", pipeline=pipeline)
    client = httpx.TestClient(app)

    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/schema").json()["rois"] == [
        "background", "electrode", "insulation", "tab"]

    buf = io.BytesIO()
    Image.fromarray(flat_image).save(buf, "PNG")
    buf.seek(0)
    r = client.post("/api/inspect", files={"file": ("a.png", buf, "image/png")})
    assert r.status_code == 200
    assert r.json()["verdict"] in ("OK", "NG", "RECHECK")

    # 룰 즉시 적용 (INF-06)
    rules = client.get("/api/rules").json()
    r = client.put("/api/rules", json={"version": rules["version"] + 1,
                                       "rules": rules["rules"], "author": "kim"})
    assert r.json()["ok"]
    assert client.get("/api/health").json()["rule_version"] == rules["version"] + 1
