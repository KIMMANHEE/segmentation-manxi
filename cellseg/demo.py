"""E2E 시뮬레이션 데모 (기획서 SYS-09, 12장 P1 DoD).

설비 없이 전체 수명주기를 축소 스케일로 시연한다:
  합성 데이터 생성 → M1/M2 학습 → Golden Set 게이트 → 레지스트리 등록/승격
  → 실시간 파이프라인 검사 → 판정/통계 리포트

CPU에서 수 분 내 완료되도록 이미지/모델/반복수를 축소했으며, 실측 스케일
(16384×1000, TensorRT)은 config 교체만으로 동일 코드가 담당한다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cellseg import CONFIG_ROOT
from cellseg.config import load_class_schema, load_config
from cellseg.data.sampler import DefectCropSampler
from cellseg.data.simulate import CellSimulator, SimulatedCell
from cellseg.evaluate import GoldenSetGate
from cellseg.evaluate.golden import GateCriteria
from cellseg.inference import (BatchInferenceRunner, InspectionPipeline,
                               RuleEngine, RuleTable)
from cellseg.models import build_model
from cellseg.registry import ModelVersionRegistry
from cellseg.service.db import InspectionDB
from cellseg.training import ExperimentTracker, Trainer

# 데모 스케일 (실측: width=16384, height=1000, tile=1024, downscale=4)
DEMO = {
    "width": 1024, "height": 128,
    "tile_size": 256, "tile_overlap": 32, "downscale": 4,
    "m1_width": 16, "m2_width": 16,
    "m1_iters": 240, "m2_iters": 2000,
    "crop_size": 128, "batch_size": 4,
    "defect_class_weight": 100.0,  # 극단 불균형(결함 픽셀 ~0.2%) 대응
}


def _train_m1(cells: list[SimulatedCell], cfg: dict, work_dir: Path,
              tracker: ExperimentTracker) -> torch.nn.Module:
    """M1 ROI Parser 학습: 1/4 축소 이미지 → ROI 4클래스."""
    d = DEMO["downscale"]
    images = [c.image[::d, ::d].copy() for c in cells]
    labels = [c.roi_label[::d, ::d].copy() for c in cells]
    rng = np.random.default_rng(0)

    def batch_fn():
        idx = rng.integers(0, len(images), size=DEMO["batch_size"])
        x = torch.stack([torch.from_numpy(images[i]).float().div(255)[None] for i in idx])
        y = torch.stack([torch.from_numpy(labels[i]).long() for i in idx])
        return x, y

    m1 = build_model({"model": {"name": "roi_parser_fastscnn",
                                "num_classes": 4, "width": DEMO["m1_width"]}})
    trainer = Trainer(
        m1, {"train": {"max_iters": DEMO["m1_iters"], "eval_interval": 80,
                       "seed": 42, "amp": False},
             "optim": {"lr": 3e-3, "warmup_iters": 20},
             "loss": {"ce_weight": 1.0, "dice_weight": 1.0}},
        batch_fn, tracker=tracker, work_dir=work_dir / "m1")
    state = trainer.train()
    print(f"  M1 학습 완료: {state.iteration} iters, 최종 loss "
          f"{state.history[-1]['loss']:.4f}")
    return m1


def _train_m2(cells: list[SimulatedCell], schema, cfg: dict, work_dir: Path,
              tracker: ExperimentTracker) -> torch.nn.Module:
    """M2 Defect Segmenter 학습: 결함 중심 crop 샘플러(TRN-01) 사용."""
    images = {c.image_id: c.image for c in cells}
    # 샘플링용 통합 결함 맵 (클래스 구분은 head별 타깃에서)
    combined = {c.image_id: np.maximum.reduce([c.defect_labels[r] for r in c.defect_labels])
                for c in cells}
    per_roi = {c.image_id: c.defect_labels for c in cells}
    sampler = DefectCropSampler(images, combined, crop_size=DEMO["crop_size"],
                                defect_crop_ratio=0.8, jitter_px=24, seed=42)
    crop_of = {}  # sampler가 반환한 crop의 원본 좌표를 알 수 없으므로 직접 샘플

    rng = np.random.default_rng(1)

    def sample_crop():
        # sampler의 인스턴스 목록을 이용해 결함 중심 crop 좌표 선정
        c = DEMO["crop_size"]
        if sampler.instances and rng.random() < 0.9:
            ref = sampler.instances[int(rng.integers(len(sampler.instances)))]
            iid, cy, cx = ref.image_id, ref.center_y, ref.center_x
            cy += int(rng.integers(-24, 25)); cx += int(rng.integers(-24, 25))
        else:
            iid = list(images)[int(rng.integers(len(images)))]
            cy = int(rng.integers(images[iid].shape[0]))
            cx = int(rng.integers(images[iid].shape[1]))
        h, w = images[iid].shape
        y0 = int(np.clip(cy - c // 2, 0, max(0, h - c)))
        x0 = int(np.clip(cx - c // 2, 0, max(0, w - c)))
        img = images[iid][y0:y0 + c, x0:x0 + c]
        tgt = {roi: per_roi[iid][roi][y0:y0 + c, x0:x0 + c] for roi in per_roi[iid]}
        return img, tgt

    def batch_fn():
        xs, ys = [], {roi: [] for roi in schema.defect_classes}
        for _ in range(DEMO["batch_size"]):
            img, tgt = sample_crop()
            xs.append(torch.from_numpy(img.copy()).float().div(255)[None])
            for roi in ys:
                ys[roi].append(torch.from_numpy(tgt[roi].copy()).long())
        return torch.stack(xs), {roi: torch.stack(v) for roi, v in ys.items()}

    m2 = build_model({"model": {"name": "unet_slim_d8", "width": DEMO["m2_width"],
                                "heads": schema.heads()}})
    # 클래스 가중(빈도 역수 취지, loss.class_weights=auto의 데모 고정값):
    # 결함 픽셀이 전체의 ~0.2%라 가중 없이는 배경으로 붕괴한다.
    w = DEMO["defect_class_weight"]
    class_weights = {roi: torch.tensor([1.0] + [w] * (n - 1))
                     for roi, n in schema.heads().items()}
    trainer = Trainer(
        m2, {"train": {"max_iters": DEMO["m2_iters"], "eval_interval": 250,
                       "seed": 42, "amp": False},
             "optim": {"lr": 3e-3, "warmup_iters": 30},
             "loss": {"ce_weight": 1.0, "dice_weight": 1.0,
                      "tversky_beta": 0.7, "ohem_topk": 0.0}},
        batch_fn, tracker=tracker, work_dir=work_dir / "m2",
        class_weights=class_weights)
    state = trainer.train()
    print(f"  M2 학습 완료: {state.iteration} iters, 최종 loss "
          f"{state.history[-1]['loss']:.4f}")
    return m2


def run_demo(out_dir: str | Path = "./runs/demo", n_train: int = 24,
             n_golden: int = 12, seed: int = 42) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    schema = load_class_schema()
    cfg = load_config(CONFIG_ROOT / "system_default.yaml")
    cfg["stage1"]["downscale"] = DEMO["downscale"]
    cfg["stage2"]["tile_size"] = DEMO["tile_size"]
    cfg["stage2"]["tile_overlap"] = DEMO["tile_overlap"]
    cfg["structure"]["min_tab_area_ratio"] = 0.002

    print("[1/6] 합성 데이터 생성 (SYS-09)")
    sim = CellSimulator(DEMO["width"], DEMO["height"], seed=seed)
    train_cells = sim.generate_batch(n_train, defect_prob=0.85)
    golden_sim = CellSimulator(DEMO["width"], DEMO["height"], seed=seed + 999)
    golden_cells = golden_sim.generate_batch(n_golden, defect_prob=0.7)
    n_def = sum(1 for c in train_cells
                if any(l.any() for l in c.defect_labels.values()) or c.structural_defects)
    print(f"  학습 {len(train_cells)}장(결함 {n_def}) / Golden {len(golden_cells)}장")

    print("[2/6] M1(ROI Parser) 학습")
    tracker = ExperimentTracker(out / "experiments", "exp_demo_e2e")
    tracker.log_config(dict(cfg), dataset_version="sim_v1")
    m1 = _train_m1(train_cells, cfg, out, tracker)

    print("[3/6] M2(Defect Segmenter) 학습")
    m2 = _train_m2(train_cells, schema, cfg, out, tracker)

    print("[4/6] 파이프라인 구성 + Golden Set 게이트 (EVL-02/03)")
    rules = RuleEngine(RuleTable.from_yaml(CONFIG_ROOT / "rules" / "default_rules.yaml"),
                       audit_log=out / "rule_audit.jsonl")
    pipeline = InspectionPipeline(m1, m2, schema, rules, cfg, model_version="mv_demo_001")
    pipeline.warmup((DEMO["height"], DEMO["width"]))

    golden_items = []
    for c in golden_cells:
        gt: dict = {roi: lbl for roi, lbl in c.defect_labels.items() if lbl.any()}
        gt["__structural__"] = c.structural_defects
        golden_items.append((c.image_id, c.image, gt))
    gate = GoldenSetGate(schema, GateCriteria(
        # 데모 스케일 기준(축소 모델·CPU·수백 iter): 실배포 기준은 KPI-03/04
        min_recall_large=0.80, min_recall_small=0.50, max_fa_per_image=3.0))
    report = gate.run(pipeline, golden_items, report_path=out / "golden_report.json")
    print(f"  게이트: {'통과' if report.passed else '실패'} | "
          f"recall={report.metrics.get('instance_recall')} | "
          f"FA/img={report.metrics.get('fa_per_image'):.2f} | "
          f"구조판정 정확도={report.metrics.get('structural_accuracy')}")
    if report.failures:
        for f in report.failures:
            print("   -", f)

    print("[5/6] 모델 레지스트리 워크플로 (MDL-06)")
    registry = ModelVersionRegistry(out / "registry.json")
    registry.register("mv_demo_001", model_name="unet_slim_d8",
                      experiment_id="exp_demo_e2e",
                      ckpt_path=str(out / "m2" / "ckpt_best.pt"),
                      metrics={k: v for k, v in report.metrics.items()
                               if isinstance(v, (int, float)) and v is not None})
    registry.transition("mv_demo_001", "trained", approved_by="demo", reason="학습 완료")
    if report.passed:
        registry.transition("mv_demo_001", "validated", approved_by="demo",
                            reason="Golden Set 게이트 통과")
        registry.transition("mv_demo_001", "production", approved_by="demo",
                            reason="데모 승격")
    (out / "model_card.md").write_text(registry.model_card("mv_demo_001"),
                                       encoding="utf-8")
    prod = registry.production_version()
    print(f"  production: {prod['version_id'] if prod else '(승격 안됨 — 게이트 미통과)'}")

    print("[6/6] 배치 검사 + 결과 DB 기록 (BAT-04, INF-08)")
    db = InspectionDB(out / "inspections.db")
    runner = BatchInferenceRunner(pipeline, out_dir=out / "results")
    results = runner.run((c.image_id, c.image) for c in golden_cells)
    for c, r in zip(golden_cells, results):
        db.upsert_image(c.image_id, meta={"lot": c.lot},
                        w=DEMO["width"], h=DEMO["height"])
        db.record_inspection(r)
    summary = runner.summarize(results)
    stats = db.statistics()
    latency = pipeline.profiler.summary()
    print(f"  판정 분포: {summary['verdicts']} | Pareto: {summary['defect_pareto'][:3]}")
    print(f"  레이턴시(CPU 데모): p50={latency['p50_ms']:.0f}ms p99={latency['p99_ms']:.0f}ms")

    final = {
        "gate_passed": report.passed,
        "gate_metrics": {k: v for k, v in report.metrics.items() if k != "latency"},
        "verdicts": summary["verdicts"],
        "defect_pareto": summary["defect_pareto"],
        "latency_summary": latency,
        "db_stats": stats,
        "production_version": prod["version_id"] if prod else None,
        "artifacts_dir": str(out),
    }
    tracker.finish({k: v for k, v in report.metrics.items()
                    if isinstance(v, (int, float)) and v is not None})
    (out / "demo_summary.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return final
