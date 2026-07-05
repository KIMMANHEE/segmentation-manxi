"""Export 파이프라인 (기획서 MDL-05, EVL-04) + 벤치마크 하니스 (MDL-04).

PyTorch → ONNX(동적 배치 축) → (장비에서) TensorRT 엔진 빌드.
TensorRT 빌드는 검사기 GPU/드라이버에 종속되므로 이 모듈은 ONNX 마스터
생성과 PyTorch↔ONNX 정합성 검증까지 담당하고, TRT 빌드 명령과 엔진 메타
기록 인터페이스를 제공한다.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from cellseg.models.base import BaseSegModel


def export_model(model: BaseSegModel, out_dir: str | Path,
                 input_spec: tuple[int, ...] = (1, 1, 1024, 1024),
                 opset: int = 17, fp16: bool = False) -> dict:
    """ONNX 내보내기 + 메타 기록. 반환: {onnx_path, meta_path, ...}.

    fp16=True면 FP32로 내보낸 뒤 ONNX를 FP16으로 변환한다. TRT 11+의
    강타입(STRONGLY_TYPED) 빌드는 ONNX 타입으로 정밀도가 결정되므로,
    FP16 엔진을 얻으려면 FP16 ONNX가 필요하다(MDL-05).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_fp16" if fp16 else ""
    onnx_path = out_dir / f"{model.registry_name}{suffix}.onnx"
    model.export_onnx(str(onnx_path), input_spec=input_spec, opset=opset)
    if fp16:
        _convert_onnx_fp16(onnx_path)
    meta = {
        "model_name": model.registry_name,
        "input_spec": list(input_spec),
        "opset": opset,
        "num_parameters": model.num_parameters(),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        # TRT 엔진은 장비별 빌드: 빌드 시 GPU모델/드라이버/TRT버전을 여기에 추가 기록
        "trt_build_cmd": (
            f"trtexec --onnx={onnx_path.name} --fp16 "
            f"--minShapes=input:1x{input_spec[1]}x{input_spec[2]}x{input_spec[3]} "
            f"--optShapes=input:8x{input_spec[1]}x{input_spec[2]}x{input_spec[3]} "
            f"--maxShapes=input:16x{input_spec[1]}x{input_spec[2]}x{input_spec[3]} "
            f"--saveEngine={model.registry_name}.engine"),
    }
    meta["fp16_onnx"] = fp16
    meta_path = out_dir / f"{model.registry_name}{suffix}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"onnx_path": str(onnx_path), "meta_path": str(meta_path), **meta}


def _convert_onnx_fp16(onnx_path: Path) -> None:
    """FP32 ONNX → FP16 (강타입 TRT 11 FP16 빌드용)."""
    import onnx
    try:
        from onnxconverter_common import float16
    except ImportError as exc:
        raise RuntimeError(
            "FP16 ONNX 변환에는 onnxconverter-common이 필요합니다: "
            "pip install onnxconverter-common") from exc
    model = onnx.load(str(onnx_path))
    # keep_io_types=False → 입출력도 FP16. TensorRTBackend는 torch FP32 텐서를
    # 넘기지만 ORT/TRT가 캐스팅을 처리한다. 안전을 위해 입출력은 FP32 유지.
    model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(model_fp16, str(onnx_path))


@torch.no_grad()
def parity_check(model: BaseSegModel, onnx_path: str | Path,
                 input_spec: tuple[int, ...] = (1, 1, 256, 256),
                 max_diff_tol: float = 1e-3) -> dict:
    """PyTorch ↔ ONNX 출력 diff 검사 (EVL-04). onnxruntime 필요."""
    try:
        import onnxruntime as ort
    except ImportError:
        return {"skipped": True, "reason": "onnxruntime 미설치 — 검사기 배포 환경에서 실행"}

    model.eval()
    x = torch.randn(*input_spec)
    torch_out = model(x)["logits"]
    if not isinstance(torch_out, dict):
        torch_out = {"logits": torch_out}

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"input": x.numpy()})
    ort_names = [o.name for o in sess.get_outputs()]

    diffs = {}
    for name, ref in zip(sorted(torch_out), sorted(ort_names)):
        onnx_arr = ort_outs[ort_names.index(ref)]
        diffs[name] = float(np.abs(torch_out[name].numpy() - onnx_arr).max())
    passed = all(d <= max_diff_tol for d in diffs.values())
    return {"passed": passed, "max_diffs": diffs, "tolerance": max_diff_tol}


@torch.no_grad()
def benchmark_models(models: dict[str, BaseSegModel],
                     eval_fn=None,
                     input_spec: tuple[int, ...] = (8, 1, 1024, 1024),
                     runs: int = 5) -> list[dict]:
    """벤치마크 하니스 (MDL-04): 모델 N개 × 동일 입력/지표 → 정확도·레이턴시 비교표.

    eval_fn(model) -> dict 는 정확도 지표(8.1)를 산출하는 콜백 (없으면 속도만).
    '정확한데 느린 모델'이 라인에 가는 사고를 비교표로 차단한다.
    """
    rows = []
    for name, model in models.items():
        lat = model.latency_profile(input_spec=input_spec, warmup=2, runs=runs)
        row = {
            "model": name,
            "params_M": model.num_parameters() / 1e6,
            "latency_mean_ms": lat["mean_ms"],
            "latency_p99_ms": lat["p99_ms"],
            "device": lat["device"],
        }
        if eval_fn:
            row.update(eval_fn(model))
        rows.append(row)
    return sorted(rows, key=lambda r: r["latency_mean_ms"])


def format_benchmark_table(rows: list[dict]) -> str:
    if not rows:
        return "(비교 대상 없음)"
    keys = list(rows[0].keys())
    lines = [" | ".join(keys), " | ".join(["---"] * len(keys))]
    for r in rows:
        lines.append(" | ".join(
            f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()))
    return "\n".join(lines)
