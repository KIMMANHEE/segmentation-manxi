"""CellSeg Inspector CLI.

  cellseg demo       — 시뮬레이션 모드 E2E 데모 (SYS-09)
  cellseg benchmark  — 등록 모델 벤치마크 하니스 (MDL-04)
  cellseg batch      — 폴더 대상 배치 추론 (BAT-01)
  cellseg serve      — FastAPI 서비스 기동
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cellseg", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="시뮬레이션 E2E 데모")
    p_demo.add_argument("--out", default="./runs/demo")
    p_demo.add_argument("--n-train", type=int, default=24)
    p_demo.add_argument("--n-golden", type=int, default=12)

    p_bench = sub.add_parser("benchmark", help="모델 벤치마크")
    p_bench.add_argument("--tile", type=int, default=256)
    p_bench.add_argument("--batch", type=int, default=4)

    p_batch = sub.add_parser("batch", help="폴더 배치 추론")
    p_batch.add_argument("--folder", required=True)
    p_batch.add_argument("--demo-dir", default="./runs/demo",
                         help="demo가 생성한 체크포인트 디렉터리")
    p_batch.add_argument("--out", default="./runs/batch")

    p_serve = sub.add_parser("serve", help="API 서버")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--db", default="./data/inspections.db",
                         help="검사/이미지 DB 경로 (기본 영속). :memory: 지정 시 휘발성")
    p_serve.add_argument("--registry", default="./data/registry.json",
                         help="모델 레지스트리 경로")

    p_rep = sub.add_parser("report", help="검사 리포트 내보내기 (RES-18)")
    p_rep.add_argument("--db", required=True, help="inspections.db 경로")
    p_rep.add_argument("--out", default="./report.html")
    p_rep.add_argument("--csv", help="CSV도 함께 내보낼 경로")
    p_rep.add_argument("--verdict", choices=["OK", "NG", "RECHECK"])
    p_rep.add_argument("--lot")
    p_rep.add_argument("--images-folder", help="crop 썸네일용 원본 이미지 폴더")

    # --- GPU 장비 전용 (검사기/학습 서버에서 실행) ---
    p_tb = sub.add_parser("trt-build", help="ONNX → TensorRT 엔진 빌드 (GPU 장비)")
    p_tb.add_argument("--onnx", required=True)
    p_tb.add_argument("--engine", required=True)
    p_tb.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "int8"])
    p_tb.add_argument("--tile", type=int, default=1024)
    p_tb.add_argument("--min-batch", type=int, default=1)
    p_tb.add_argument("--opt-batch", type=int, default=8)
    p_tb.add_argument("--max-batch", type=int, default=16)
    p_tb.add_argument("--calib-folder", help="INT8 캘리브레이션 이미지 폴더 (500장+)")

    sub.add_parser("trt-doctor", help="설치된 TensorRT의 API 표면 진단 덤프")

    p_tbench = sub.add_parser("trt-bench", help="TRT 엔진 레이턴시 실측 (GPU 장비)")
    p_tbench.add_argument("--engine", required=True)
    p_tbench.add_argument("--batch", type=int, default=8)
    p_tbench.add_argument("--tile", type=int, default=1024)

    p_rt = sub.add_parser("realtime-bench",
                          help="실측 스케일 E2E 파이프라인 벤치 (KPI-01, GPU 권장)")
    p_rt.add_argument("--width", type=int, default=16384)
    p_rt.add_argument("--height", type=int, default=1000)
    p_rt.add_argument("--images", type=int, default=30)
    p_rt.add_argument("--stage2-onnx", help="Stage2를 ONNX Runtime 백엔드로 실행")
    p_rt.add_argument("--stage2-engine", help="Stage2를 TensorRT 엔진으로 실행")
    p_rt.add_argument("--demo-dir", help="demo 학습 체크포인트 로드(선택)")
    p_rt.add_argument("--fp16", action="store_true",
                      help="PyTorch 백엔드를 CUDA autocast FP16으로 실행(설계 기본 운용점)")
    p_rt.add_argument("--roi-ratio", type=float, default=1.0,
                      help="ROI가 이미지에서 차지하는 비율 가정(0~1). "
                           "M1 미학습 시 전체를 ROI로 보므로, 배경 타일 제외 효과를 "
                           "근사하려면 0.6 등으로 지정")
    p_rt.add_argument("--m1-width", type=int, default=24,
                      help="Stage1 모델 width(--demo-dir 시 체크포인트에서 자동 추론)")
    p_rt.add_argument("--m2-width", type=int, default=32,
                      help="Stage2 모델 width. 채널 슬리밍 실험(예: 16)에 사용"
                           "(--demo-dir 시 체크포인트에서 자동 추론)")

    p_ex = sub.add_parser("export", help="학습 모델 → ONNX 마스터 내보내기 (MDL-05)")
    p_ex.add_argument("--demo-dir", help="demo 체크포인트 디렉터리(width 자동 추론)")
    p_ex.add_argument("--out", default="./engines", help="ONNX 출력 디렉터리")
    p_ex.add_argument("--tile", type=int, default=1024)
    p_ex.add_argument("--m2-width", type=int, default=32,
                      help="--demo-dir 없을 때 Stage2 width")
    p_ex.add_argument("--m1-width", type=int, default=24,
                      help="--demo-dir 없을 때 Stage1 width")
    p_ex.add_argument("--stage1", action="store_true",
                      help="M1(ROI parser)도 함께 내보내기")
    p_ex.add_argument("--fp16", action="store_true",
                      help="FP16 ONNX로 변환(TRT 11 강타입 FP16 빌드용). "
                           "onnxconverter-common 필요")

    args = parser.parse_args(argv)

    if args.command == "demo":
        from cellseg.demo import run_demo
        summary = run_demo(args.out, args.n_train, args.n_golden)
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
        return 0

    if args.command == "benchmark":
        from cellseg.config import load_class_schema
        from cellseg.export.onnx_export import benchmark_models, format_benchmark_table
        from cellseg.models import MODEL_REGISTRY, build_model
        schema = load_class_schema()
        models = {
            "roi_parser_fastscnn": build_model(
                {"model": {"name": "roi_parser_fastscnn", "num_classes": 4}}),
            "unet_slim_d8": build_model(
                {"model": {"name": "unet_slim_d8", "heads": schema.heads()}}),
        }
        rows = benchmark_models(models, input_spec=(args.batch, 1, args.tile, args.tile))
        print(format_benchmark_table(rows))
        return 0

    if args.command == "batch":
        import torch
        from cellseg import CONFIG_ROOT
        from cellseg.config import load_class_schema, load_config
        from cellseg.data.sources import ListSource
        from cellseg.demo import DEMO
        from cellseg.inference import (BatchInferenceRunner, InspectionPipeline,
                                       RuleEngine, RuleTable)
        from cellseg.models import build_model
        schema = load_class_schema()
        cfg = load_config(CONFIG_ROOT / "system_default.yaml")
        cfg["stage2"]["tile_size"] = DEMO["tile_size"]
        cfg["stage2"]["tile_overlap"] = DEMO["tile_overlap"]
        m1 = build_model({"model": {"name": "roi_parser_fastscnn",
                                    "num_classes": 4, "width": DEMO["m1_width"]}})
        m2 = build_model({"model": {"name": "unet_slim_d8", "width": DEMO["m2_width"],
                                    "heads": schema.heads()}})
        demo_dir = Path(args.demo_dir)
        for model, sub_dir in ((m1, "m1"), (m2, "m2")):
            ckpt = demo_dir / sub_dir / "ckpt_best.pt"
            if ckpt.exists():
                state = torch.load(ckpt, map_location="cpu", weights_only=True)
                model.load_state_dict(state["model"])
        rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
        pipeline = InspectionPipeline(m1, m2, schema, rules, cfg)
        runner = BatchInferenceRunner(pipeline, out_dir=args.out)
        results = runner.run(ListSource(folder=args.folder),
                             progress=lambda i, iid: print(f"  [{i}] {iid}"))
        print(json.dumps(runner.summarize(results), indent=2, ensure_ascii=False))
        return 0

    if args.command == "serve":
        import uvicorn
        from pathlib import Path
        from cellseg.service.app import create_app
        if args.db != ":memory:":
            Path(args.db).parent.mkdir(parents=True, exist_ok=True)
        app = create_app(db_path=args.db, registry_path=args.registry)
        print(f"[serve] http://{args.host}:{args.port}  (db={args.db})")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "report":
        from cellseg.service.db import InspectionDB
        from cellseg.service.report import export_csv, export_html
        db = InspectionDB(args.db)
        images = None
        if args.images_folder:
            from cellseg.data.sources import ListSource
            images = {iid: img for iid, img in ListSource(folder=args.images_folder)}
        n = export_html(db, args.out, images=images,
                        verdict=args.verdict, lot=args.lot)
        print(f"HTML 리포트: {args.out} ({n}건)")
        if args.csv:
            n = export_csv(db, args.csv, verdict=args.verdict, lot=args.lot)
            print(f"CSV: {args.csv} ({n}건)")
        return 0

    if args.command == "export":
        import torch
        from pathlib import Path as _P
        from cellseg.config import load_class_schema
        from cellseg.export import export_model
        from cellseg.models import build_model
        schema = load_class_schema()

        def _ckpt(sub_dir):
            if not args.demo_dir:
                return None
            p = _P(args.demo_dir) / sub_dir / "ckpt_best.pt"
            return (torch.load(p, map_location="cpu", weights_only=True)["model"]
                    if p.exists() else None)

        m2_state = _ckpt("m2")
        m2_width = (m2_state["stem.0.weight"].shape[0] if m2_state else args.m2_width)
        m2 = build_model({"model": {"name": "unet_slim_d8", "width": m2_width,
                                    "heads": schema.heads()}})
        if m2_state:
            m2.load_state_dict(m2_state)
        info = export_model(m2, args.out, input_spec=(1, 1, args.tile, args.tile),
                            fp16=args.fp16)
        print(f"Stage2 ONNX: {info['onnx_path']} (width={m2_width}, "
              f"fp16={args.fp16})")
        print(f"TRT 빌드 명령: {info['trt_build_cmd']}")
        if args.stage1:
            m1_state = _ckpt("m1")
            m1_width = (m1_state["down.0.0.weight"].shape[0] if m1_state else args.m1_width)
            m1 = build_model({"model": {"name": "roi_parser_fastscnn",
                                        "num_classes": 4, "width": m1_width}})
            if m1_state:
                m1.load_state_dict(m1_state)
            i1 = export_model(m1, args.out,
                              input_spec=(1, 1, args.tile // 4, args.tile // 4),
                              fp16=args.fp16)
            print(f"Stage1 ONNX: {i1['onnx_path']} (width={m1_width})")
        return 0

    if args.command == "trt-doctor":
        import tensorrt as trt

        def _members(obj):
            return [a for a in dir(obj) if not a.startswith("_")]
        print(f"tensorrt.__version__ = {trt.__version__}")
        print(f"module = {trt.__file__}")
        for enum_name in ("BuilderFlag", "NetworkDefinitionCreationFlag",
                          "MemoryPoolType", "TensorIOMode", "DataType"):
            e = getattr(trt, enum_name, None)
            print(f"\n{enum_name}: {_members(e) if e else '(없음)'}")
        # 주요 클래스 메서드 존재 여부
        for cls_name in ("Builder", "IBuilderConfig", "Runtime",
                         "ICudaEngine", "IExecutionContext", "OnnxParser"):
            cls = getattr(trt, cls_name, None)
            if cls:
                print(f"\n{cls_name} methods: {_members(cls)}")
        return 0

    if args.command == "trt-build":
        from cellseg.data.sources import ListSource
        from cellseg.inference.trt import build_engine
        calib = None
        if args.calib_folder:
            calib = [img for _, img in ListSource(folder=args.calib_folder)]
        meta = build_engine(args.onnx, args.engine, precision=args.precision,
                            min_batch=args.min_batch, opt_batch=args.opt_batch,
                            max_batch=args.max_batch, tile=args.tile,
                            calib_images=calib)
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0

    if args.command == "trt-bench":
        from cellseg.inference.trt import benchmark_engine
        print(json.dumps(benchmark_engine(args.engine, args.batch, args.tile),
                         indent=2))
        return 0

    if args.command == "realtime-bench":
        return _realtime_bench(args)

    return 1


def _realtime_bench(args) -> int:
    """실측 스케일 E2E 벤치 (KPI-01: p99 ≤ 30ms는 GPU+TRT 경로 기준)."""
    import torch
    from cellseg import CONFIG_ROOT
    from cellseg.config import load_class_schema, load_config
    from cellseg.data.simulate import CellSimulator
    from cellseg.inference import InspectionPipeline, RuleEngine, RuleTable
    from cellseg.inference.backends import OrtBackend, TensorRTBackend
    from cellseg.models import build_model

    schema = load_class_schema()
    cfg = load_config(CONFIG_ROOT / "system_default.yaml")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}, image={args.width}x{args.height}, "
          f"tile={cfg.get_path('stage2.tile_size')}")
    if device == "cpu":
        print("경고: GPU 미검출 — CPU에서는 30ms KPI 측정이 무의미합니다. "
              "검사기 GPU 장비에서 실행하세요.")

    from pathlib import Path as _P

    def _load_ckpt(sub_dir: str):
        if not args.demo_dir:
            return None
        ckpt = _P(args.demo_dir) / sub_dir / "ckpt_best.pt"
        if not ckpt.exists():
            return None
        return torch.load(ckpt, map_location="cpu", weights_only=True)["model"]

    # 체크포인트가 있으면 width를 텐서 형상에서 추론해 모델을 그 크기로 만든다
    # (demo는 작은 width로 학습되므로 벤치 기본 width와 불일치 방지).
    m1_state = _load_ckpt("m1")
    m2_state = _load_ckpt("m2")
    m1_width = (m1_state["down.0.0.weight"].shape[0] if m1_state
                else args.m1_width)
    m2_width = (m2_state["stem.0.weight"].shape[0] if m2_state
                else args.m2_width)
    print(f"m1_width={m1_width}, m2_width={m2_width}")

    m1 = build_model({"model": {"name": "roi_parser_fastscnn", "num_classes": 4,
                                "width": m1_width}})
    stage2 = build_model({"model": {"name": "unet_slim_d8", "width": m2_width,
                                    "heads": schema.heads()}})
    if m1_state:
        m1.load_state_dict(m1_state)
    if m2_state:
        stage2.load_state_dict(m2_state)
    if args.stage2_engine:
        stage2 = TensorRTBackend(args.stage2_engine)   # TRT 엔진은 이미 FP16/INT8
    elif args.stage2_onnx:
        stage2 = OrtBackend(args.stage2_onnx)

    rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"))
    pipe = InspectionPipeline(m1, stage2, schema, rules, cfg, device=device,
                              fp16=args.fp16)
    print(f"precision={'fp16(autocast)' if args.fp16 else 'fp32'}, "
          f"backend={pipe.m2.name}")
    sim = CellSimulator(args.width, args.height, seed=0)
    cells = [sim.generate(f"rt{i}") for i in range(min(4, args.images))]
    # M1 미학습 상태에서는 ROI가 이미지 전체로 나와 타일 수가 상한이 된다.
    # roi_ratio<1이면 우측 일부를 배경으로 강제해 배경 타일 제외 효과를 근사한다.
    if args.roi_ratio < 1.0:
        cut = int(args.width * args.roi_ratio)
        orig_stage1 = pipe._stage1
        def _roi_capped(tensor, _orig=orig_stage1, _cut=cut):
            mask = _orig(tensor)
            mask[:, _cut // pipe.downscale:] = 0
            return mask
        pipe._stage1 = _roi_capped
    pipe.warmup((args.height, args.width))
    pipe.profiler.history.clear()
    for i in range(args.images):
        pipe.inspect(cells[i % len(cells)].image, f"bench_{i}")
    summary = pipe.profiler.summary()
    budget = float(cfg.get_path("runtime.e2e_budget_ms", 30))
    stages = {}
    for h in pipe.profiler.history:
        for k, v in h.items():
            stages.setdefault(k, []).append(v)
    print(json.dumps({
        "summary": summary,
        "budget_ms": budget,
        "kpi01_pass": summary["p99_ms"] <= budget,
        "stage_mean_ms": {k: round(sum(v) / len(v), 2) for k, v in stages.items()},
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
