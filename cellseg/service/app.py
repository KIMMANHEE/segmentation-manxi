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
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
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
        return {"ok": True}

    @app.get("/api/review-queue")
    def review_queue():
        return app.state.db.review_queue()

    # --- 룰 엔진 (INF-06: 편집·버전·즉시 적용) ---
    @app.get("/api/rules")
    def get_rules():
        return app.state.rule_engine.table.to_dict()

    @app.put("/api/rules")
    def put_rules(req: RuleUpdateRequest):
        from cellseg.inference.rules import Rule, RuleTable as RT
        table = RT(version=req.version,
                   rules=[Rule(**r) for r in req.rules],
                   default_verdict=req.default_verdict,
                   fail_safe_verdict=req.fail_safe_verdict)
        app.state.rule_engine.update_table(table, req.author, req.reason)
        app.state.db.save_rule_version(req.version, table.to_dict(), req.author)
        return {"ok": True, "version": req.version}

    # --- 모델 레지스트리 (MDL-06) ---
    @app.get("/api/models")
    def list_models(line: str | None = None, state: str | None = None):
        return registry.list_versions(line, state)

    @app.post("/api/models/{version_id}/transition")
    def transition(version_id: str, req: TransitionRequest):
        from cellseg.registry.model_registry import RegistryError
        try:
            return registry.transition(version_id, req.to_state,
                                       approved_by=req.approved_by, reason=req.reason)
        except RegistryError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/models/rollback")
    def rollback(approved_by: str, line: str = "default", reason: str = ""):
        from cellseg.registry.model_registry import RegistryError
        try:
            return registry.rollback(line, approved_by=approved_by, reason=reason)
        except RegistryError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/models/{version_id}/card")
    def model_card(version_id: str):
        return {"markdown": registry.model_card(version_id)}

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

    return app
