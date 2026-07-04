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
        from cellseg.service.app import create_app
        uvicorn.run(create_app(), host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
