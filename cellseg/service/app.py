"""FastAPI 서비스 레이어 (기획서 3.1 Service Layer).

운영/엔지니어/관리자 화면(React)이 사용할 REST API. 실시간 검사 엔진은 별도
프로세스가 원칙(3.2)이며, 이 앱은 데모/개발용으로 파이프라인을 인프로세스
구동하는 시뮬레이션 모드(SYS-09)도 제공한다.

실행: uvicorn cellseg.service.app:create_app --factory
"""
from __future__ import annotations

import asyncio
import io
from pathlib import Path

import numpy as np
from fastapi import (Depends, FastAPI, File, HTTPException, UploadFile,
                     WebSocket, WebSocketDisconnect)
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pydantic import BaseModel

from cellseg import CONFIG_ROOT
from cellseg.config import load_class_schema, load_config
from cellseg.inference import RuleEngine, RuleTable
from cellseg.registry import ModelVersionRegistry
from cellseg.service.alarms import AlarmMonitor
from cellseg.service.dashboard import DASHBOARD_HTML
from cellseg.service.db import InspectionDB


class RuleUpdateRequest(BaseModel):
    version: int
    rules: list[dict]
    author: str
    reason: str = ""
    default_verdict: str = "OK"
    fail_safe_verdict: str = "RECHECK"


class TransitionRequest(BaseModel):
    to_state: str
    approved_by: str
    reason: str = ""


def create_app(
    config_path: str | Path | None = None,
    db_path: str | Path = ":memory:",
    registry_path: str | Path | None = None,
    pipeline=None,
    pyramid_root: str | Path | None = None,
    label_root: str | Path | None = None,
    auth_keys_path: str | Path | None = None,
    open_auth: bool = True,   # 개발/데모 기본. 운영 배포는 False + 키 발급
    audit_log_path: str | Path | None = None,
) -> FastAPI:
    cfg = load_config(config_path or CONFIG_ROOT / "system_default.yaml")
    schema = load_class_schema()
    db = InspectionDB(db_path)
    registry = ModelVersionRegistry(registry_path or "./data/registry.json")
    rule_engine = (pipeline.rules if pipeline
                   else RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml")))

    app = FastAPI(title="CellSeg Inspector API", version="0.1.0")
    app.state.pipeline = pipeline
    app.state.db = db
    app.state.rule_engine = rule_engine
    app.state.alarms = AlarmMonitor(
        latency_budget_ms=float(cfg.get_path("runtime.e2e_budget_ms", 30)))
    from cellseg.data.pyramid import PyramidStore
    from cellseg.data.labels import LabelStore
    from cellseg.service.audit import AuditLog
    from cellseg.service.auth import ApiKeyStore, make_role_guard
    data_root = Path(cfg.get_path("storage.data_root", "./data"))
    app.state.pyramids = PyramidStore(pyramid_root or data_root / "pyramids")
    app.state.labels = LabelStore(label_root or data_root / "labels")
    app.state.audit = AuditLog(audit_log_path or data_root / "audit.jsonl")
    app.state.keys = ApiKeyStore(auth_keys_path or data_root / "api_keys.json")
    require = make_role_guard(app.state.keys, open_mode=open_auth)  # SYS-07

    # --- 헬스/통계 (INF-10, RES-02) ---
    @app.get("/api/health")
    def health():
        pl = app.state.pipeline
        return {
            "status": "ok",
            "engine_loaded": pl is not None,
            "latency": pl.profiler.summary() if pl else None,
            "model_version": pl.model_version if pl else None,
            "rule_version": app.state.rule_engine.table.version,
        }

    @app.get("/api/stats")
    def stats():
        return app.state.db.statistics()

    # --- 검사 (시뮬레이션/데모 경로) ---
    @app.post("/api/inspect")
    async def inspect(file: UploadFile = File(...)):
        pl = app.state.pipeline
        if pl is None:
            raise HTTPException(503, "검사 엔진이 로드되지 않았습니다")
        data = await file.read()
        image = np.asarray(Image.open(io.BytesIO(data)).convert("L"))
        image_id = Path(file.filename or "upload").stem
        result = pl.inspect(image, image_id)
        app.state.db.record_inspection(result)
        app.state.alarms.on_inspection(result.verdict,
                                       result.latency_ms.get("total"))
        rec = result.to_record()
        rec.pop("instances", None)  # 응답 경량화 — 상세는 검색 API로
        return rec

    @app.get("/api/inspections")
    def inspections(verdict: str | None = None, lot: str | None = None,
                    defect_class: str | None = None, limit: int = 100):
        return app.state.db.search_inspections(verdict, lot, defect_class, limit)

    @app.post("/api/instances/{instance_id}/tag")
    def tag_instance(instance_id: int, review_tag: str):
        try:
            app.state.db.tag_instance(instance_id, review_tag)
        except ValueError as e:
            raise HTTPException(400, str(e))
        # 미검/과검 태깅 → 라벨링 큐 상단 유입 (RES-14 → LBL-09)
        if review_tag in ("fp", "fn", "reclass"):
            row = app.state.db.conn.execute(
                "SELECT i.image_id FROM defect_instances d"
                " JOIN inspections i ON d.inspection_id=i.id WHERE d.id=?",
                (instance_id,)).fetchone()
            if row:
                app.state.labels.enqueue_from_review(row["image_id"], review_tag)
        return {"ok": True}

    @app.get("/api/review-queue")
    def review_queue():
        return app.state.db.review_queue()

    # --- 룰 엔진 (INF-06: 편집·버전·즉시 적용) ---
    @app.get("/api/rules")
    def get_rules():
        return app.state.rule_engine.table.to_dict()

    @app.put("/api/rules")
    def put_rules(req: RuleUpdateRequest, user=Depends(require("admin"))):
        from cellseg.inference.rules import Rule, RuleTable as RT
        table = RT(version=req.version,
                   rules=[Rule(**r) for r in req.rules],
                   default_verdict=req.default_verdict,
                   fail_safe_verdict=req.fail_safe_verdict)
        app.state.rule_engine.update_table(table, req.author, req.reason)
        app.state.db.save_rule_version(req.version, table.to_dict(), req.author)
        app.state.audit.write("rule_change", user.username,
                              {"version": req.version, "reason": req.reason})
        return {"ok": True, "version": req.version}

    # --- 모델 레지스트리 (MDL-06) ---
    @app.get("/api/models")
    def list_models(line: str | None = None, state: str | None = None):
        return registry.list_versions(line, state)

    @app.post("/api/models/{version_id}/transition")
    def transition(version_id: str, req: TransitionRequest,
                   user=Depends(require("admin"))):
        from cellseg.registry.model_registry import RegistryError
        try:
            result = registry.transition(version_id, req.to_state,
                                         approved_by=req.approved_by, reason=req.reason)
        except RegistryError as e:
            raise HTTPException(409, str(e))
        app.state.audit.write("model_transition", user.username,
                              {"version_id": version_id, "to": req.to_state,
                               "reason": req.reason})
        return result

    @app.post("/api/models/rollback")
    def rollback(approved_by: str, line: str = "default", reason: str = "",
                 user=Depends(require("admin"))):
        from cellseg.registry.model_registry import RegistryError
        try:
            result = registry.rollback(line, approved_by=approved_by, reason=reason)
        except RegistryError as e:
            raise HTTPException(409, str(e))
        app.state.audit.write("model_transition", user.username,
                              {"action": "rollback", "line": line, "reason": reason})
        return result

    # --- 수동 재판정 (RES-19) + 감사/인증 관리 ---
    @app.post("/api/inspections/{inspection_id}/override")
    def override(inspection_id: int, to_verdict: str, reason: str,
                 user=Depends(require("engineer"))):
        try:
            result = app.state.db.override_verdict(
                inspection_id, to_verdict, actor=user.username, reason=reason)
        except (ValueError, LookupError) as e:
            raise HTTPException(400, str(e))
        app.state.audit.write("override", user.username,
                              {"inspection_id": inspection_id,
                               "from": result["from"], "to": to_verdict,
                               "reason": reason})
        return result

    @app.get("/api/inspections/{inspection_id}/overrides")
    def override_history(inspection_id: int):
        return {"effective_verdict": app.state.db.effective_verdict(inspection_id),
                "history": app.state.db.override_history(inspection_id)}

    @app.get("/api/audit")
    def audit_query(event: str | None = None, actor: str | None = None,
                    limit: int = 200, user=Depends(require("admin"))):
        return app.state.audit.query(event, actor, limit)

    @app.post("/api/auth/keys")
    def issue_key(username: str, role: str, user=Depends(require("admin"))):
        try:
            key = app.state.keys.issue(username, role)
        except ValueError as e:
            raise HTTPException(400, str(e))
        app.state.audit.write("auth", user.username,
                              {"action": "issue", "username": username, "role": role})
        return {"api_key": key, "role": role}  # 원문은 이 응답 1회만

    @app.get("/api/models/{version_id}/card")
    def model_card(version_id: str):
        return {"markdown": registry.model_card(version_id)}

    # --- 리뷰 뷰어 (7.2) ---
    @app.get("/api/pyramids/{image_id}/info")
    def pyramid_info(image_id: str):
        try:
            return app.state.pyramids.info(image_id)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))

    @app.get("/api/pyramids/{image_id}/tile/{level}/{tx}/{ty}")
    def pyramid_tile(image_id: str, level: int, tx: int, ty: int):
        path = app.state.pyramids.tile_path(image_id, level, tx, ty)
        if not path.exists():
            raise HTTPException(404, "타일 없음")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/images/{image_id}/instances")
    def image_instances(image_id: str):
        """최신 검사 인스턴스 + (GT 있으면) TP/FP/FN 상태 (RES-12/15/17)."""
        import json as _json
        insp = app.state.db.latest_inspection_of_image(image_id)
        if insp is None:
            return {"verdict": None, "instances": [], "gt_misses": []}
        reasons_by_class: dict[str, str] = {}
        instances = []
        for d in insp["instances"]:
            bbox = _json.loads(d["bbox"]) if isinstance(d["bbox"], str) else d["bbox"]
            instances.append({
                "id": d["id"], "roi": d["roi"], "label": d["class"],
                "area_px": d["area_px"], "score": d["score"],
                "bbox": bbox, "structural": bool(d["structural"]),
                "reason": (f"area {d['area_px']}px, score {d['score']:.2f}"
                           if not d["structural"] else "구조 판정"),
                "status": None,
            })
        # GT 비교 (RES-15): 라벨 저장소에 승인 라벨이 있으면 매칭 채색
        gt_misses = []
        try:
            from cellseg.evaluate.matching import gt_instances_from_label, match_instances
            from cellseg.inference.blob import DefectInstance
            for roi in schema.defect_classes:
                gt_label = app.state.labels.load_defect_label(image_id, roi)
                if gt_label is None:
                    continue
                gts, _ = gt_instances_from_label(gt_label.astype(np.int64))
                preds = [DefectInstance(
                    roi=roi, defect_class=i["label"], class_index=0,
                    area_px=i["area_px"], bbox=tuple(i["bbox"]),
                    centroid=((i["bbox"][0] + i["bbox"][2]) / 2,
                              (i["bbox"][1] + i["bbox"][3]) / 2),
                    score_mean=i["score"] or 0, score_max=i["score"] or 0,
                    elongation=1.0)
                    for i in instances if i["roi"] == roi and not i["structural"]]
                idx_map = [i for i in instances if i["roi"] == roi and not i["structural"]]
                m = match_instances(gts, preds)
                for gi, pi in m.tp:
                    idx_map[pi]["status"] = "tp"
                for pi in m.fp:
                    idx_map[pi]["status"] = "fp"
                for gi in m.fn:
                    g = gts[gi]
                    gt_misses.append({"bbox": list(g.bbox), "area_px": g.area,
                                      "label": schema.defect_name(roi, g.class_index)
                                      if g.class_index <= len(schema.defect_classes[roi])
                                      else str(g.class_index)})
        except Exception:
            pass  # GT 없음/파싱 실패 시 미평가 색상 유지
        try:
            latency = _json.loads(insp.get("latency_ms_breakdown") or "{}")
        except Exception:
            latency = {}
        return {"verdict": insp["verdict"], "instances": instances,
                "gt_misses": gt_misses,
                "model_version": insp["model_version_id"],
                "rule_version": insp["rule_version_id"],
                "latency_ms": latency}

    @app.get("/viewer/{image_id}", response_class=HTMLResponse)
    def viewer(image_id: str):
        from cellseg.service.viewer import render_viewer
        return render_viewer(image_id)

    # --- 모델 비교 뷰 (RES-16) ---
    @app.get("/api/images/{image_id}/compare")
    def compare_data(image_id: str, left: str, right: str):
        import json as _json

        def side(model_version: str):
            insp = app.state.db.inspection_of_image_by_model(image_id, model_version)
            if insp is None:
                return None
            return {"verdict": insp["verdict"],
                    "model_version": model_version,
                    "instances": [
                        {"label": d["class"], "roi": d["roi"],
                         "area_px": d["area_px"], "score": d["score"],
                         "bbox": (_json.loads(d["bbox"])
                                  if isinstance(d["bbox"], str) else d["bbox"])}
                        for d in insp["instances"] if not d["structural"]]}
        return {"left": side(left), "right": side(right)}

    @app.get("/compare/{image_id}", response_class=HTMLResponse)
    def compare(image_id: str, left: str, right: str):
        from cellseg.service.compare import render_compare
        return render_compare(image_id, left, right)

    # --- 라벨 워크플로 (LBL-06/09/10) + 에디터 (LBL-02/03) ---
    @app.get("/editor/{image_id}", response_class=HTMLResponse)
    def editor(image_id: str):
        from cellseg.service.editor import render_editor
        return render_editor(image_id)

    @app.get("/api/labels/{image_id}/roi")
    def get_roi_label(image_id: str):
        """Layer A(ROI 영역) 라벨. 픽셀값 = ROI 인덱스(0=bg,1=electrode,...)."""
        label = app.state.labels.load_roi_label(image_id)
        if label is None:
            raise HTTPException(404, "ROI 라벨 없음")
        path = app.state.labels.root / image_id / "roi.png"
        return FileResponse(path, media_type="image/png")

    @app.put("/api/labels/{image_id}/roi")
    async def put_roi_label(image_id: str, author: str = "editor",
                            file: UploadFile = File(...)):
        """에디터 Layer A 저장: PNG R채널 = ROI 인덱스."""
        data = await file.read()
        arr = np.asarray(Image.open(io.BytesIO(data)))
        mask = arr[..., 0] if arr.ndim == 3 else arr  # R채널 규약
        n_roi = len(schema.roi_names)
        if int(mask.max()) >= n_roi:
            raise HTTPException(400, f"ROI 인덱스는 0..{n_roi - 1} 범위여야 합니다")
        app.state.labels.save_roi_label(image_id, mask, author=author)
        meta = app.state.labels.meta(image_id)
        return {"ok": True, "version": meta["version"],
                "rois": {r: int((mask == i).sum())
                         for i, r in enumerate(schema.roi_names)}}

    @app.get("/api/labels/{image_id}/defect/{roi}")
    def get_defect_label(image_id: str, roi: str):
        label = app.state.labels.load_defect_label(image_id, roi)
        if label is None:
            raise HTTPException(404, "라벨 없음")
        path = app.state.labels.root / image_id / f"defect_{roi}.png"
        return FileResponse(path, media_type="image/png")

    @app.put("/api/labels/{image_id}/defect/{roi}")
    async def put_defect_label(image_id: str, roi: str, author: str = "editor",
                               file: UploadFile = File(...)):
        """에디터 저장: PNG R채널 = 클래스 인덱스. 저장 후 라벨 린트 실행."""
        if roi not in schema.defect_classes:
            raise HTTPException(400, f"알 수 없는 ROI: {roi}")
        data = await file.read()
        arr = np.asarray(Image.open(io.BytesIO(data)))
        label = arr[..., 0] if arr.ndim == 3 else arr  # R채널 규약
        app.state.labels.save_defect_label(image_id, roi, label, author=author)

        # 라벨 린트 (LBL-10): ROI 라벨이 있으면 함께 검사
        from cellseg.data.labels import lint_labels
        roi_mask = app.state.labels.load_roi_label(image_id)
        issues = []
        if roi_mask is not None and roi_mask.shape == label.shape:
            issues = lint_labels(np.asarray(roi_mask), {roi: label.astype(np.int64)},
                                 schema)
        meta = app.state.labels.meta(image_id)
        return {"ok": True, "version": meta["version"],
                "lint_issues": [{"kind": i.kind, "message": i.message,
                                 "location": i.location} for i in issues]}

    @app.get("/api/labels/queue")
    def label_queue():
        return app.state.labels.queue()

    @app.post("/api/labels/{image_id}/transition")
    def label_transition(image_id: str, to_state: str, actor: str, reason: str = ""):
        try:
            return app.state.labels.transition(image_id, to_state,
                                               actor=actor, reason=reason)
        except ValueError as e:
            raise HTTPException(400, str(e))

    # --- 운영 모니터 (7.1) ---
    @app.get("/api/alarms")
    def alarms():
        return app.state.alarms.snapshot()

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard():
        return DASHBOARD_HTML

    @app.websocket("/ws/health")
    async def ws_health(ws: WebSocket):
        """1초 주기 헬스비트 발행 (INF-10)."""
        await ws.accept()
        try:
            while True:
                pl = app.state.pipeline
                await ws.send_json({
                    "engine_loaded": pl is not None,
                    "latency": pl.profiler.summary() if pl else None,
                    "model_version": pl.model_version if pl else None,
                    "rule_version": app.state.rule_engine.table.version,
                    "alarms": len(app.state.alarms.active),
                })
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            pass

    @app.get("/api/schema")
    def get_schema():
        return {
            "rois": schema.roi_names,
            "defect_classes": schema.defect_classes,
            "structural_defects": schema.structural_defects,
            "heads": schema.heads(),
        }

    # --- E2E 워크플로 (이미지→데이터셋→학습→추론) : 홈 페이지 "/" 포함 ---
    app.state.registry = registry
    from cellseg.service.workflow import register_workflow_routes
    register_workflow_routes(app, schema, cfg)

    return app
