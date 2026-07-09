"""E2E 워크플로 라우트 + 학습 데이터 빌더 (기획서 4~7장 통합 흐름).

내 이미지로 이미지작업→데이터셋→학습→추론→확인을 UI에서 구동한다. 기존
LabelStore/DatasetManager/Trainer/Registry/Pipeline을 하나로 배선한다.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi import HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pydantic import BaseModel

from cellseg.data.image_io import load_image, save_image
from cellseg.data.dataset import DatasetItem, DatasetManager
from cellseg.service import pages

Image.MAX_IMAGE_PIXELS = None


class DatasetBuildRequest(BaseModel):
    dataset_id: str
    image_ids: list[str]
    val_ratio: float = 0.15
    test_ratio: float = 0.15


class TrainRequest(BaseModel):
    dataset_id: str
    version: int
    target: str = "defect"        # defect(M2 멀티헤드) | roi(M1 4클래스 분할)
    max_iters: int = 500
    crop_size: int = 256
    width: int = 16
    lr: float = 3.0e-3
    defect_class_weight: float = 100.0
    downscale: int = 4            # roi 학습 시 M1 추론 스케일과 일치
    roi_boundary_ignore: int = 0  # roi 학습 시 경계 ±N px를 손실에서 무시(0=off)


class LoadModelReq(BaseModel):
    model_version_id: str
    roi: str = "electrode"        # M1 미제공 시 전체를 이 ROI로 간주(폴백)
    width: int | None = None
    m1_model_version_id: str | None = None   # 제공 시 실제 M1 ROI 분할 사용
    # ROI 마스크 출처: auto(라벨 roi.png 있으면 사용, 없으면 M1/폴백) | label(라벨 강제)
    # | m1(모델 강제). 결함은 ROI 밖(배경)에서 항상 억제되므로, 정확한 라벨을 쓰면
    # 배경 오검출이 구조적으로 제거된다.
    roi_source: str = "auto"


class RoiTemplateRegion(BaseModel):
    roi: str
    shape: str = "rect"           # rect | poly
    coords: list                  # rect: [x0,y0,x1,y1], poly: [[x,y],...] (정규화 0..1)


class RoiTemplateReq(BaseModel):
    process: str
    model: str
    regions: list[RoiTemplateRegion]
    ref_image_id: str | None = None
    coord_mode: str = "norm"      # norm(0..1) | px(절대 픽셀 → 참조 이미지 크기로 정규화)
    ref_wh: list[int] | None = None   # px 모드에서 참조 이미지가 없을 때 [W,H] 직접 지정


class ApplyTemplateReq(BaseModel):
    image_ids: list[str] | None = None   # None이면 전체 이미지
    dx: float | None = None
    dy: float | None = None
    scale: float | None = None
    author: str = "template"
    save_adjust: bool = False            # 조정값을 템플릿에 저장(다음 적용 기본값)
    auto_align: bool = False             # 이미지별 밝기 프로파일로 dx/dy 자동 정렬
    max_shift: int = 120                 # 자동 정렬 탐색 범위(px)


def register_workflow_routes(app, schema, cfg) -> None:
    """워크플로 라우트를 app에 등록하고 app.state에 저장소를 배치한다."""
    from cellseg.data.pyramid import PyramidStore  # noqa: F401 (app.state.pyramids 사용)
    from cellseg.service.jobs import TrainingJobManager

    data_root = Path(cfg.get_path("storage.data_root", "./data"))
    raw_dir = data_root / "raw"
    thumb_dir = data_root / "thumbs"
    roi_pred_dir = data_root / "roi_pred"   # 추론에 사용된 ROI 마스크(라벨/M1) 보존
    heat_dir = data_root / "defect_heat"    # 픽셀별 결함 score 히트맵 보존
    raw_dir.mkdir(parents=True, exist_ok=True)
    thumb_dir.mkdir(parents=True, exist_ok=True)
    roi_pred_dir.mkdir(parents=True, exist_ok=True)
    heat_dir.mkdir(parents=True, exist_ok=True)
    app.state.raw_dir = raw_dir
    app.state.thumb_dir = thumb_dir
    app.state.datasets = DatasetManager(data_root / "datasets")
    app.state.jobs = TrainingJobManager(data_root / "runs", app.state.registry)
    from cellseg.service.roi_template import RoiTemplateStore
    app.state.roi_templates = RoiTemplateStore(data_root / "roi_templates.json")

    # ---------- 유틸 ----------
    def _register_image(image_id: str, arr: np.ndarray, path: Path) -> None:
        h, w = arr.shape[:2]
        bit = 16 if arr.dtype == np.uint16 else 8
        app.state.db.upsert_image(image_id, str(path), w=w, h=h, bit=bit)
        # 썸네일 + 딥줌 피라미드(에디터/뷰어용)
        from cellseg.data.image_io import to_uint8
        thumb = to_uint8(arr) if arr.dtype != np.uint8 else arr
        im = Image.fromarray(thumb)
        im.thumbnail((256, 256))
        im.save(thumb_dir / f"{image_id}.png")
        try:
            if not app.state.pyramids.exists(image_id):
                app.state.pyramids.build(image_id, thumb)
        except Exception:
            pass

    def _is_labeled(image_id: str) -> bool:
        for roi in schema.defect_classes:
            if app.state.labels.load_defect_label(image_id, roi) is not None:
                return True
        return False

    # ---------- 이미지 인제스트 (B1) ----------
    @app.post("/api/images/ingest")
    async def ingest(files: list[UploadFile]):
        n = 0
        for f in files:
            data = await f.read()
            stem = Path(f.filename or f"img{n}").stem
            try:
                arr = np.asarray(Image.open(io.BytesIO(data)).convert("L"))
            except Exception:
                continue
            path = raw_dir / f"{stem}.png"
            save_image(arr, path)
            _register_image(stem, arr, path)
            n += 1
        return {"ingested": n}

    @app.post("/api/images/ingest_folder")
    def ingest_folder(path: str, recursive: bool = True):
        folder = Path(path)
        if not folder.is_dir():
            return {"ingested": 0, "error": "폴더를 찾을 수 없습니다"}
        from cellseg.data.sources import ListSource
        n = 0
        for image_id, arr in ListSource(folder=folder, recursive=recursive):
            dst = raw_dir / f"{image_id}.png"
            save_image(arr if arr.dtype == np.uint8 else arr, dst)
            _register_image(image_id, arr, dst)
            n += 1
        return {"ingested": n}

    @app.get("/api/images")
    def list_images():
        out = []
        for im in app.state.db.list_images():
            im["defect_labeled"] = _is_labeled(im["id"])
            im["labeled"] = im["defect_labeled"]   # 하위호환(데이터셋 페이지 필터)
            im["roi_labeled"] = (app.state.labels.root / im["id"] / "roi.png").exists()
            insp = app.state.db.latest_inspection_of_image(im["id"])
            im["verdict"] = insp["verdict"] if insp else None
            out.append(im)
        return out

    @app.get("/api/images/{image_id}/thumb")
    def thumb(image_id: str):
        p = thumb_dir / f"{image_id}.png"
        if not p.exists():
            raise HTTPException(404, "썸네일 없음")
        return FileResponse(p, media_type="image/png")

    @app.get("/api/images/{image_id}/raw")
    def raw(image_id: str):
        p = raw_dir / f"{image_id}.png"
        if not p.exists():
            raise HTTPException(404, "이미지 없음")
        return FileResponse(p, media_type="image/png")

    # ---------- 데이터셋 (B2) ----------
    @app.post("/api/datasets")
    def build_dataset(req: DatasetBuildRequest):
        items = []
        for image_id in req.image_ids:
            path = raw_dir / f"{image_id}.png"
            items.append(DatasetItem(
                image_id=image_id, image_path=str(path),
                roi_label_path=str(app.state.labels.root / image_id / "roi.png"),
                defect_label_path=str(app.state.labels.root / image_id),
                lot=image_id))
        if not items:
            raise HTTPException(400, "이미지가 없습니다")
        manifest = app.state.datasets.create_version(
            req.dataset_id, items, val_ratio=req.val_ratio, test_ratio=req.test_ratio,
            created_by="workflow")
        return {"dataset_id": req.dataset_id, "version": manifest["version"],
                "num_items": manifest["num_items"],
                "splits": {k: len(v) for k, v in manifest["splits"].items()}}

    @app.get("/api/datasets")
    def list_datasets():
        out = []
        root = app.state.datasets.root
        if root.exists():
            for ds_dir in sorted(root.iterdir()):
                if not ds_dir.is_dir():
                    continue
                latest = app.state.datasets.latest_version(ds_dir.name)
                for v in range(1, latest + 1):
                    try:
                        m = app.state.datasets.load_version(ds_dir.name, v)
                    except FileNotFoundError:
                        continue
                    out.append({"dataset_id": ds_dir.name, "version": v,
                                "num_items": m["num_items"], "created_at": m.get("created_at"),
                                "splits": {k: len(x) for k, x in m["splits"].items()}})
        return out

    # ---------- 학습 (B3) ----------
    @app.post("/api/train")
    def train(req: TrainRequest):
        try:
            manifest = app.state.datasets.load_version(req.dataset_id, req.version)
        except FileNotFoundError:
            raise HTTPException(404, "데이터셋 버전 없음")

        if req.target not in ("defect", "roi"):
            raise HTTPException(400, "target은 defect 또는 roi 여야 합니다")

        if req.target == "roi":
            model_name = "roi_parser_fastscnn"
            n_roi = len(schema.roi_names)

            def build_batch_fn():
                return _make_roi_batch_fn(app, schema, manifest, req)

            def model_factory():
                from cellseg.models import build_model
                return build_model({"model": {"name": "roi_parser_fastscnn",
                                              "num_classes": n_roi, "width": req.width}})
        else:
            model_name = "unet_slim_d8"

            def build_batch_fn():
                return _make_batch_fn(app, schema, manifest, req)

            def model_factory():
                from cellseg.models import build_model
                return build_model({"model": {"name": "unet_slim_d8", "width": req.width,
                                              "heads": schema.heads()}})

        import torch
        loss_cfg = {"ce_weight": 1.0, "dice_weight": 1.0, "tversky_beta": 0.7}
        if req.target == "roi" and req.roi_boundary_ignore > 0:
            loss_cfg["ignore_index"] = 255   # 경계 밴드(255) 무시
        train_cfg = {
            "train": {"max_iters": req.max_iters, "eval_interval": max(50, req.max_iters // 8),
                      "seed": 42, "amp": torch.cuda.is_available()},
            "optim": {"lr": req.lr, "warmup_iters": 30},
            "loss": loss_cfg,
        }
        try:
            job = app.state.jobs.submit(
                dataset_id=req.dataset_id, dataset_version=req.version,
                build_batch_fn=build_batch_fn, model_factory=model_factory,
                train_cfg=train_cfg, model_name=model_name)
        except RuntimeError as e:
            return {"error": str(e)}
        return {"job_id": job.job_id}

    @app.get("/api/train/jobs")
    def list_jobs():
        return app.state.jobs.list_jobs()

    @app.get("/api/train/jobs/{job_id}")
    def job_status(job_id: str):
        job = app.state.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "잡 없음")
        d = job.summary()
        d["metrics"] = job.metrics
        return d

    @app.post("/api/train/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        return {"cancelled": app.state.jobs.cancel(job_id)}

    # ---------- 추론 (B4) ----------
    @app.post("/api/inference/load")
    def load_model(req: LoadModelReq):
        import torch
        from cellseg.config import load_config
        from cellseg.inference import InspectionPipeline, RuleEngine, RuleTable
        from cellseg.models import build_model
        from cellseg import CONFIG_ROOT

        rec = app.state.registry.get(req.model_version_id)
        ckpt = rec.get("ckpt_path")
        if not ckpt or not Path(ckpt).exists():
            raise HTTPException(404, "체크포인트 없음")
        state = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
        width = req.width or int(state["stem.0.weight"].shape[0])
        m2 = build_model({"model": {"name": "unet_slim_d8", "width": width,
                                    "heads": schema.heads()}})
        m2.load_state_dict(state)

        # M1: 학습된 ROI 파서가 지정되면 실제 2-스테이지 분할, 아니면 단일 ROI 폴백
        n_roi = len(schema.roi_names)
        m1_loaded = None
        if req.m1_model_version_id:
            m1_rec = app.state.registry.get(req.m1_model_version_id)
            m1_ckpt = m1_rec.get("ckpt_path")
            if not m1_ckpt or not Path(m1_ckpt).exists():
                raise HTTPException(404, "M1 체크포인트 없음")
            m1_state = torch.load(m1_ckpt, map_location="cpu", weights_only=True)["model"]
            m1_width = int(m1_state["down.0.0.weight"].shape[0])
            m1_nc = int(m1_state["classifier.weight"].shape[0])
            m1 = build_model({"model": {"name": "roi_parser_fastscnn",
                                        "num_classes": m1_nc, "width": m1_width}})
            m1.load_state_dict(m1_state)
            m1_loaded = req.m1_model_version_id
        else:
            m1 = build_model({"model": {"name": "roi_parser_fastscnn",
                                        "num_classes": n_roi, "width": 8}})

        icfg = load_config(CONFIG_ROOT / "system_default.yaml")
        # 내 이미지 스케일에 맞춰 타일 축소(작은 이미지도 동작)
        icfg["stage2"]["tile_size"] = 256
        icfg["stage2"]["tile_overlap"] = 32
        rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
        pipe = InspectionPipeline(m1, m2, schema, rules, icfg,
                                  model_version=req.model_version_id)
        if m1_loaded is None:
            # M1 미제공 → 전체 이미지를 지정 ROI로 간주(사용자가 그 ROI를 라벨함)
            roi_idx = schema.roi_index(req.roi)
            d = pipe.downscale

            def _full_roi(tensor, _idx=roi_idx, _d=d):
                _, _, H, W = tensor.shape
                return np.full((H // _d, W // _d), _idx, dtype=np.uint8)
            pipe._stage1 = _full_roi
        pipe.warmup((256, 256))
        app.state.pipeline = pipe
        app.state.rule_engine = rules
        app.state.roi_source = req.roi_source
        app.state._pipe_base_stage1 = pipe._stage1   # M1(실제) 또는 단일 ROI 폴백
        return {"loaded": req.model_version_id, "width": width, "roi": req.roi,
                "m1": m1_loaded, "mode": "2-stage" if m1_loaded else "single-roi",
                "roi_source": req.roi_source}

    def _apply_stage1_for(image_id: str) -> str:
        """이 이미지의 Stage-1 ROI 마스크 출처를 정한다.

        roi_source가 label/auto이고 이미지에 roi.png가 있으면 **그 라벨을 ROI
        마스크로** 사용한다(정확·모델 독립 → 결함이 electrode/insulation/tab 안으로만,
        배경은 깨끗). 없으면 M1/폴백(base)로 되돌린다. 반환: 실제 사용 출처.
        """
        import torch
        import torch.nn.functional as F
        pl = app.state.pipeline
        src = getattr(app.state, "roi_source", "auto")
        seg = app.state.labels.load_roi_label(image_id) if src in ("auto", "label") else None
        if seg is not None:
            seg = np.asarray(seg)
            seg = (seg[..., 0] if seg.ndim == 3 else seg).astype(np.float32)

            def _label_stage1(tensor, _seg=seg):
                _, _, H, W = tensor.shape
                d = pl.downscale
                t = torch.from_numpy(_seg)[None, None]
                small = F.interpolate(t, size=(H // d, W // d), mode="nearest")
                return small[0, 0].numpy().astype(np.uint8)
            pl._stage1 = _label_stage1
            return "label"
        pl._stage1 = app.state._pipe_base_stage1
        return "m1" if getattr(app.state, "_pipe_base_stage1", None) else "fallback"

    def _save_roi_pred(image_id: str, res) -> None:
        """추론에 실제 사용된 ROI 마스크 + 픽셀별 결함 히트맵을 보존(뷰어 오버레이용)."""
        try:
            if getattr(res, "roi_mask", None) is not None:
                Image.fromarray(np.asarray(res.roi_mask).astype(np.uint8)).save(
                    roi_pred_dir / f"{image_id}.png")
            hp = heat_dir / f"{image_id}.png"
            if getattr(res, "defect_heat", None) is not None:
                Image.fromarray(np.asarray(res.defect_heat).astype(np.uint8)).save(hp)
            elif hp.exists():
                hp.unlink()   # 이번 추론에 결함 없음 → 이전 히트맵 제거
        except Exception:
            pass

    @app.post("/api/images/{image_id}/inspect")
    def inspect_image(image_id: str):
        pl = app.state.pipeline
        if pl is None:
            raise HTTPException(503, "먼저 모델을 로드하세요 (/api/inference/load)")
        p = raw_dir / f"{image_id}.png"
        if not p.exists():
            raise HTTPException(404, "이미지 없음")
        used = _apply_stage1_for(image_id)
        res = pl.inspect(load_image(p), image_id)
        app.state.db.record_inspection(res)
        _save_roi_pred(image_id, res)
        rec = res.to_record()
        rec.pop("instances", None)
        rec["roi_source_used"] = used
        return rec

    @app.post("/api/inference/run_all")
    def run_all():
        pl = app.state.pipeline
        if pl is None:
            raise HTTPException(503, "먼저 모델을 로드하세요")
        from collections import Counter
        verdicts = Counter()
        per_image = []
        for im in app.state.db.list_images():
            p = raw_dir / f"{im['id']}.png"
            if not p.exists():
                continue
            _apply_stage1_for(im["id"])
            res = pl.inspect(load_image(p), im["id"])
            app.state.db.record_inspection(res)
            _save_roi_pred(im["id"], res)
            verdicts[res.verdict] += 1
            lat = {k: round(float(v), 2) for k, v in (res.latency_ms or {}).items()}
            per_image.append({"image_id": im["id"], "verdict": res.verdict, "latency_ms": lat})
        # 단계별·전체 지연 집계(평균/최대)
        stages = [k for k in (per_image[0]["latency_ms"] if per_image else {})]
        summary = {}
        for s in stages:
            vals = [it["latency_ms"].get(s, 0.0) for it in per_image]
            summary[s] = {"mean": round(sum(vals) / max(1, len(vals)), 2),
                          "max": round(max(vals), 2) if vals else 0.0}
        return {"inspected": sum(verdicts.values()), "verdicts": dict(verdicts),
                "latency": {"n": len(per_image), "summary": summary, "per_image": per_image}}

    @app.get("/api/images/{image_id}/roi_overlay")
    def roi_overlay(image_id: str):
        """추론에 쓰인 ROI 마스크(없으면 라벨 roi.png)를 ROI별 색 RGBA로 반환.

        electrode=청록, insulation=초록, tab=빨강, background=투명. 뷰어에서
        결함과 함께 ROI 영역을 겹쳐 보기 위한 오버레이.
        """
        p = roi_pred_dir / f"{image_id}.png"
        if p.exists():
            idx = np.asarray(Image.open(p))
        else:
            seg = app.state.labels.load_roi_label(image_id)
            if seg is None:
                raise HTTPException(404, "ROI 마스크 없음(추론 또는 ROI 라벨 필요)")
            idx = np.asarray(seg)
        idx = (idx[..., 0] if idx.ndim == 3 else idx).astype(np.int64)
        palette = np.array([[0, 0, 0, 0], [78, 205, 230, 120], [46, 204, 113, 120],
                            [231, 76, 60, 120], [241, 196, 15, 120]], np.uint8)
        rgba = palette[np.clip(idx, 0, len(palette) - 1)]
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, "PNG")
        buf.seek(0)
        from fastapi.responses import Response
        return Response(buf.getvalue(), media_type="image/png")

    @app.get("/api/images/{image_id}/defect_heatmap")
    def defect_heatmap(image_id: str):
        """픽셀별 결함 score 히트맵 RGBA(jet 컬러, score∝밝기/알파). 실제 결함 모양."""
        p = heat_dir / f"{image_id}.png"
        if not p.exists():
            raise HTTPException(404, "결함 히트맵 없음(추론 결과 없음/결함 없음)")
        v = np.asarray(Image.open(p)).astype(np.float32) / 255.0
        v = v[..., 0] if v.ndim == 3 else v
        # jet 컬러맵(파랑→초록→노랑→빨강) + score 비례 알파
        t = np.clip(v, 0, 1)
        r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
        a = np.clip(t * 1.6, 0, 1)   # score 낮으면 투명, 높으면 진하게
        rgba = np.stack([r * 255, g * 255, b * 255, a * 255], axis=-1).astype(np.uint8)
        rgba[v <= 0.0, 3] = 0        # 결함 없는 픽셀 완전 투명
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, "PNG")
        buf.seek(0)
        from fastapi.responses import Response
        return Response(buf.getvalue(), media_type="image/png")

    # ---------- ROI 템플릿 (공정·모델 기반 반자동 ROI 라벨) ----------
    @app.get("/api/processes")
    def list_processes():
        from cellseg.service.roi_template import processes_with_rois
        return processes_with_rois()

    def _process_rois(process: str | None) -> list[str]:
        """공정의 ROI 세트(background 포함). 미정의 공정은 전역으로 폴백."""
        from cellseg.service.roi_template import load_process_rois
        rois = load_process_rois().get(process or "")
        return ["background"] + rois if rois else list(schema.roi_names)

    @app.get("/api/roi-templates")
    def list_templates(process: str | None = None):
        return app.state.roi_templates.list(process)

    @app.get("/api/roi-templates/{tid}")
    def get_template(tid: str):
        rec = app.state.roi_templates.get(tid)
        if rec is None:
            raise HTTPException(404, "템플릿 없음")
        return rec

    @app.post("/api/roi-templates")
    def upsert_template(req: RoiTemplateReq):
        allowed = _process_rois(req.process)   # 공정별 ROI 세트(미정의 시 전역)
        for r in req.regions:
            if r.roi not in allowed:
                raise HTTPException(
                    400, f"'{req.process}' 공정 ROI가 아닙니다: {r.roi} (허용: {allowed})")
            if r.shape not in ("rect", "poly"):
                raise HTTPException(400, "shape는 rect 또는 poly")

        regions = [r.model_dump() for r in req.regions]
        # 절대 픽셀 좌표 → 참조 이미지(또는 지정 ref_wh) 크기로 정규화(0..1)
        if req.coord_mode == "px":
            if req.ref_wh and len(req.ref_wh) == 2:
                W, H = int(req.ref_wh[0]), int(req.ref_wh[1])
            elif req.ref_image_id:
                W, H = _image_wh(req.ref_image_id)
            else:
                raise HTTPException(400, "px 모드는 ref_image_id 또는 ref_wh가 필요합니다")
            if W <= 0 or H <= 0:
                raise HTTPException(400, "참조 이미지 크기가 올바르지 않습니다")
            for g in regions:
                if g["shape"] == "rect":
                    x0, y0, x1, y1 = g["coords"]
                    g["coords"] = [x0 / W, y0 / H, x1 / W, y1 / H]
                else:
                    g["coords"] = [[x / W, y / H] for x, y in g["coords"]]
            g_ref = [W, H]
        else:
            g_ref = None

        rec = app.state.roi_templates.upsert(req.process, req.model, regions,
                                             ref_image_id=req.ref_image_id)
        if g_ref:
            rec = app.state.roi_templates.get(rec["id"])
            rec["ref_wh"] = g_ref
            app.state.roi_templates._data[rec["id"]] = rec
            app.state.roi_templates._flush()
        return rec

    @app.delete("/api/roi-templates/{tid}")
    def delete_template(tid: str):
        return {"deleted": app.state.roi_templates.delete(tid)}

    def _image_wh(image_id: str) -> tuple[int, int]:
        p = raw_dir / f"{image_id}.png"
        if not p.exists():
            raise HTTPException(404, "이미지 없음")
        with Image.open(p) as im:
            return im.width, im.height

    @app.get("/api/roi-templates/{tid}/preview/{image_id}")
    def preview_template(tid: str, image_id: str,
                         dx: float = 0.0, dy: float = 0.0, scale: float = 1.0,
                         auto: bool = False, max_shift: int = 120):
        """템플릿을 특정 이미지에 적용한 컬러 오버레이 PNG(에디터 미리보기용).

        auto=True면 이 이미지의 밝기 프로파일로 dx/dy를 자동 정렬해 오버레이한다
        (실제 이미지에서 자동 정렬이 맞는지 눈으로 확인하는 용도).
        """
        from cellseg.service.roi_template import render_mask, estimate_offset
        rec = app.state.roi_templates.get(tid)
        if rec is None:
            raise HTTPException(404, "템플릿 없음")
        W, H = _image_wh(image_id)
        if auto:
            arr = np.asarray(load_image(raw_dir / f"{image_id}.png"))
            arr = arr[..., 0] if arr.ndim == 3 else arr
            adx, ady = estimate_offset(arr, rec["regions"], schema.roi_index,
                                       max_shift=max_shift)
            dx, dy = dx + adx, dy + ady
        mask = render_mask(rec["regions"], W, H, schema.roi_index, dx, dy, scale)
        # ROI별 색으로 채색(배경 투명)
        palette = np.array([[0, 0, 0, 0], [78, 205, 230, 130], [46, 204, 113, 130],
                            [231, 76, 60, 130], [241, 196, 15, 130]], np.uint8)
        rgba = palette[np.clip(mask, 0, len(palette) - 1)]
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, "PNG")
        buf.seek(0)
        from fastapi.responses import Response
        return Response(buf.getvalue(), media_type="image/png")

    @app.get("/api/roi-templates/{tid}/align/{image_id}")
    def align_estimate(tid: str, image_id: str, max_shift: int = 120):
        """이미지별 자동 정렬 추정값(dx, dy)만 반환(적용 전 미리보기)."""
        from cellseg.service.roi_template import estimate_offset
        rec = app.state.roi_templates.get(tid)
        if rec is None:
            raise HTTPException(404, "템플릿 없음")
        p = raw_dir / f"{image_id}.png"
        if not p.exists():
            raise HTTPException(404, "이미지 없음")
        arr = np.asarray(load_image(p))
        arr = arr[..., 0] if arr.ndim == 3 else arr
        dx, dy = estimate_offset(arr, rec["regions"], schema.roi_index, max_shift=max_shift)
        return {"dx": dx, "dy": dy}

    @app.post("/api/roi-templates/{tid}/apply")
    def apply_template(tid: str, req: ApplyTemplateReq):
        """템플릿을 이미지들에 일괄 적용해 roi.png 라벨을 생성/덮어쓴다.

        dx/dy/scale은 일괄 조정값(모델 공통 오프셋). 개별 미세조정은 이미지별로
        다시 호출하거나 에디터 Layer A로 손보정한다.
        """
        from cellseg.service.roi_template import render_mask, estimate_offset
        rec = app.state.roi_templates.get(tid)
        if rec is None:
            raise HTTPException(404, "템플릿 없음")
        adj = rec.get("adjust", {})
        base_dx = req.dx if req.dx is not None else adj.get("dx", 0.0)
        base_dy = req.dy if req.dy is not None else adj.get("dy", 0.0)
        scale = req.scale if req.scale is not None else adj.get("scale", 1.0)
        ids = req.image_ids or [im["id"] for im in app.state.db.list_images()]
        out = []
        for image_id in ids:
            p = raw_dir / f"{image_id}.png"
            if not p.exists():
                continue
            arr = np.asarray(load_image(p))
            arr = arr[..., 0] if arr.ndim == 3 else arr
            H, W = arr.shape
            dx, dy = base_dx, base_dy
            align = None
            if req.auto_align:
                # 이미지별 밝기 정렬량을 base 조정에 더한다
                adx, ady = estimate_offset(arr, rec["regions"], schema.roi_index,
                                           max_shift=req.max_shift)
                dx, dy = base_dx + adx, base_dy + ady
                align = {"dx": adx, "dy": ady}
            mask = render_mask(rec["regions"], W, H, schema.roi_index, dx, dy, scale)
            app.state.labels.save_roi_label(image_id, mask, author=req.author)
            item = {"image_id": image_id,
                    "rois": {r: int((mask == i).sum())
                             for i, r in enumerate(schema.roi_names) if (mask == i).any()}}
            if align:
                item["align"] = align
            out.append(item)
        if req.save_adjust:
            app.state.roi_templates.set_adjust(tid, base_dx, base_dy, scale)
        return {"applied": len(out), "dx": base_dx, "dy": base_dy, "scale": scale,
                "auto_align": req.auto_align, "items": out}

    # ---------- 워크플로 요약 + 페이지 ----------
    @app.get("/api/workflow/summary")
    def summary():
        imgs = app.state.db.list_images()
        labeled = sum(1 for im in imgs if _is_labeled(im["id"]))
        stats = app.state.db.statistics()
        return {"images": len(imgs), "labeled": labeled,
                "datasets": len(list_datasets()),
                "models": len(app.state.registry.list_versions()),
                "inspections": stats.get("num_inspections", 0)}

    @app.get("/", response_class=HTMLResponse)
    def home():
        return pages.home_page()

    @app.get("/roi-templates", response_class=HTMLResponse)
    def roi_templates_page():
        return pages.roi_templates_page()

    @app.get("/datasets", response_class=HTMLResponse)
    def datasets_page():
        return pages.datasets_page()

    @app.get("/train", response_class=HTMLResponse)
    def train_page():
        return pages.train_page()


def _make_batch_fn(app, schema, manifest, req: "TrainRequest"):
    """데이터셋 매니페스트 + LabelStore에서 학습 batch_fn과 클래스 가중을 만든다.

    각 이미지의 결함 라벨(defect_{roi}.png, R채널=클래스)을 로드해 결함 중심 crop
    샘플러로 (이미지 crop, {roi: 결함 클래스맵}) 배치를 공급한다(5.2 TRN-01).
    """
    import torch

    from cellseg.data.sampler import DefectCropSampler

    ds = app.state.datasets
    items = ds.items_of(manifest, "train") or ds.items_of(manifest, "val")
    images: dict[str, np.ndarray] = {}
    per_roi: dict[str, dict[str, np.ndarray]] = {}
    roi_seg: dict[str, np.ndarray] = {}   # ROI 분할(roi.png) — GOOD 이미지 네거티브 라우팅용
    for it in items:
        p = app.state.raw_dir / f"{it.image_id}.png"
        if not p.exists():
            continue
        img = load_image(p)
        if img.dtype != np.uint8:
            from cellseg.data.image_io import to_uint8
            img = to_uint8(img)
        images[it.image_id] = img
        roi_labels = {}
        for roi in schema.defect_classes:
            lbl = app.state.labels.load_defect_label(it.image_id, roi)
            if lbl is not None:
                arr = np.asarray(lbl)
                roi_labels[roi] = (arr[..., 0] if arr.ndim == 3 else arr).astype(np.int64)
        per_roi[it.image_id] = roi_labels
        seg = app.state.labels.load_roi_label(it.image_id)
        if seg is not None:
            seg = np.asarray(seg)
            roi_seg[it.image_id] = (seg[..., 0] if seg.ndim == 3 else seg).astype(np.int64)

    if not images:
        raise RuntimeError("학습 이미지를 로드할 수 없습니다")
    # 결함 중심 crop 좌표를 위해 통합 결함 맵 구성
    combined = {}
    for iid, labels in per_roi.items():
        if labels:
            combined[iid] = np.maximum.reduce(list(labels.values()))
        else:
            combined[iid] = np.zeros(images[iid].shape, np.int64)
    sampler = DefectCropSampler(images, combined, crop_size=req.crop_size,
                               defect_crop_ratio=0.9, jitter_px=req.crop_size // 6, seed=42)
    rng = np.random.default_rng(1)
    c = req.crop_size

    def sample_crop():
        if sampler.instances and rng.random() < 0.9:
            ref = sampler.instances[int(rng.integers(len(sampler.instances)))]
            iid = ref.image_id
            cy = ref.center_y + int(rng.integers(-c // 6, c // 6 + 1))
            cx = ref.center_x + int(rng.integers(-c // 6, c // 6 + 1))
        else:
            iid = list(images)[int(rng.integers(len(images)))]
            cy = int(rng.integers(images[iid].shape[0]))
            cx = int(rng.integers(images[iid].shape[1]))
        h, w = images[iid].shape
        y0 = int(np.clip(cy - c // 2, 0, max(0, h - c)))
        x0 = int(np.clip(cx - c // 2, 0, max(0, w - c)))
        img = images[iid][y0:y0 + c, x0:x0 + c]
        if img.shape != (c, c):
            pad = np.zeros((c, c), np.uint8)
            pad[:img.shape[0], :img.shape[1]] = img
            img = pad
        def _crop(a):
            sub = a[y0:y0 + c, x0:x0 + c]
            if sub.shape != (c, c):
                p2 = np.zeros((c, c), np.int64)
                p2[:sub.shape[0], :sub.shape[1]] = sub
                sub = p2
            return sub

        tgt = {}
        seg = roi_seg.get(iid)
        if seg is not None:
            # ROI 분할이 있으면: 결함 라벨 있는 head는 결함맵, 크롭에 존재하는 ROI head는
            # 배경(0) 타깃 → GOOD/정상 크롭이 해당 head의 네거티브가 되어 과검을 억제.
            sub_seg = _crop(seg)
            for roi in schema.defect_classes:
                base = per_roi[iid].get(roi)
                if base is not None:
                    tgt[roi] = _crop(base)
                elif (sub_seg == schema.roi_index(roi)).any():
                    tgt[roi] = np.zeros((c, c), np.int64)
        else:
            # roi.png 없으면 기존 방식(결함 라벨만)
            for roi, lbl in per_roi[iid].items():
                tgt[roi] = _crop(lbl)
        return img, tgt

    def batch_fn():
        bs = 4
        crops = [sample_crop() for _ in range(bs)]
        xs = [torch.from_numpy(img.copy()).float().div(255)[None] for img, _ in crops]
        # 배치 내 존재 ROI만 타깃 구성 (LossCombiner가 존재 head만 손실 계산)
        targets = {}
        for roi in schema.defect_classes:
            if any(roi in tgt for _, tgt in crops):
                stack = [torch.from_numpy(tgt.get(roi, np.zeros((c, c), np.int64)).copy()).long()
                         for _, tgt in crops]
                targets[roi] = torch.stack(stack)
        if not targets:   # 전부 배경(정상)만인 배치 안전장치 → 첫 head를 배경 타깃으로
            roi0 = next(iter(schema.defect_classes))
            targets[roi0] = torch.zeros((bs, c, c), dtype=torch.long)
        return torch.stack(xs), targets

    w = req.defect_class_weight
    class_weights = {roi: torch.tensor([1.0] + [w] * (n - 1))
                     for roi, n in schema.heads().items()}
    return batch_fn, class_weights


def _make_roi_batch_fn(app, schema, manifest, req: "TrainRequest"):
    """데이터셋 매니페스트 + LabelStore ROI 라벨(roi.png)에서 M1 학습 batch_fn을 만든다.

    이미지와 ROI 마스크를 M1 추론 스케일(1/downscale)로 축소해 랜덤 크롭으로 공급한다
    (5.1 M1: 원본 1/4 축소 입력의 4클래스 분할). target은 단일 텐서(B,H,W)이며
    LossCombiner의 단일 출력 경로로 학습된다.
    """
    import torch
    import torch.nn.functional as F

    from cellseg.data.image_io import to_uint8

    ds = app.state.datasets
    items = ds.items_of(manifest, "train") or ds.items_of(manifest, "val")
    d = max(1, int(req.downscale))
    images: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for it in items:
        p = app.state.raw_dir / f"{it.image_id}.png"
        roi_lbl = app.state.labels.load_roi_label(it.image_id)
        if not p.exists() or roi_lbl is None:
            continue
        img = load_image(p)
        img = to_uint8(img) if img.dtype != np.uint8 else img
        roi_lbl = np.asarray(roi_lbl)
        roi_lbl = roi_lbl[..., 0] if roi_lbl.ndim == 3 else roi_lbl
        if roi_lbl.shape != img.shape:
            continue
        # 1/d 축소: 이미지 area, 라벨 nearest
        t_img = torch.from_numpy(np.array(img, dtype=np.float32))[None, None]
        t_lbl = torch.from_numpy(np.array(roi_lbl, dtype=np.float32))[None, None]
        H, W = img.shape
        h, w = max(1, H // d), max(1, W // d)
        small_img = F.interpolate(t_img, size=(h, w), mode="area")[0, 0].numpy()
        small_lbl = F.interpolate(t_lbl, size=(h, w), mode="nearest")[0, 0].numpy().astype(np.int64)
        images[it.image_id] = small_img.astype(np.uint8)
        masks[it.image_id] = small_lbl

    if not images:
        raise RuntimeError("ROI 라벨이 있는 학습 이미지를 로드할 수 없습니다 "
                           "(에디터 Layer A로 ROI 영역을 먼저 라벨하세요)")

    ids = list(images)
    rng = np.random.default_rng(7)
    c = req.crop_size

    # 경계 무시 밴드: ROI 라벨 경계 ±N px를 255로 표시(손실에서 ignore_index로 제외).
    # 템플릿 자동정렬 잔차·수작업 경계 오차가 학습을 오염시키지 않게 한다.
    bands: dict[str, np.ndarray] = {}
    N = int(req.roi_boundary_ignore)
    if N > 0:
        from scipy.ndimage import binary_dilation
        for iid, lbl in masks.items():
            edge = np.zeros(lbl.shape, bool)
            edge[:-1, :] |= lbl[:-1, :] != lbl[1:, :]
            edge[1:, :] |= lbl[:-1, :] != lbl[1:, :]
            edge[:, :-1] |= lbl[:, :-1] != lbl[:, 1:]
            edge[:, 1:] |= lbl[:, :-1] != lbl[:, 1:]
            bands[iid] = binary_dilation(edge, iterations=N)

    def sample_crop():
        iid = ids[int(rng.integers(len(ids)))]
        img, lbl = images[iid], masks[iid]
        h, w = img.shape
        cy = int(rng.integers(h))
        cx = int(rng.integers(w))
        y0 = int(np.clip(cy - c // 2, 0, max(0, h - c)))
        x0 = int(np.clip(cx - c // 2, 0, max(0, w - c)))
        sub_i = img[y0:y0 + c, x0:x0 + c]
        sub_l = lbl[y0:y0 + c, x0:x0 + c].copy()
        if bands:
            sub_l[bands[iid][y0:y0 + c, x0:x0 + c]] = 255
        if sub_i.shape != (c, c):
            pi = np.zeros((c, c), np.uint8); pi[:sub_i.shape[0], :sub_i.shape[1]] = sub_i
            pl = np.zeros((c, c), np.int64); pl[:sub_l.shape[0], :sub_l.shape[1]] = sub_l
            sub_i, sub_l = pi, pl
        return sub_i, sub_l

    def batch_fn():
        bs = 4
        crops = [sample_crop() for _ in range(bs)]
        xs = [torch.from_numpy(i.copy()).float().div(255)[None] for i, _ in crops]
        ys = [torch.from_numpy(l.copy()).long() for _, l in crops]
        return torch.stack(xs), torch.stack(ys)

    # 배경 픽셀이 다수 → 전경 ROI 가중(불균형 완화). 단일 텐서 class_weights.
    class_weights = torch.tensor([1.0] + [5.0] * (len(schema.roi_names) - 1))
    return batch_fn, class_weights
