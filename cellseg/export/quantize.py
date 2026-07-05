"""INT8 양자화 파이프라인 (기획서 MDL-05).

대표 이미지 캘리브레이션 기반 정적 양자화 + 정확도 게이트:
  ① ONNX Runtime 정적 양자화 (CPU에서 검증 가능한 공통 경로)
  ② TensorRT INT8 (GPU 장비: inference/trt.py의 build_engine(precision="int8"))

두 경로 모두 동일 게이트를 적용한다: 클래스별 recall 하락 ≤ 0.2%p
(quantization_gate), 미달 시 FP16 운용 유지 (리스크 대응 13장).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class _CalibReader:
    """ONNX Runtime CalibrationDataReader — 대표 이미지 crop 공급."""

    def __init__(self, images: list[np.ndarray], input_name: str,
                 tile: int, batches: int = 32, batch_size: int = 4, seed: int = 0):
        self.input_name = input_name
        self.rng = np.random.default_rng(seed)
        self.images = images
        self.tile = tile
        self.remaining = batches
        self.batch_size = batch_size

    def get_next(self):
        if self.remaining <= 0 or not self.images:
            return None
        self.remaining -= 1
        t = self.tile
        crops = []
        for _ in range(self.batch_size):
            img = self.images[int(self.rng.integers(len(self.images)))]
            y0 = int(self.rng.integers(0, max(1, img.shape[0] - t)))
            x0 = int(self.rng.integers(0, max(1, img.shape[1] - t)))
            crop = img[y0:y0 + t, x0:x0 + t].astype(np.float32) / 255.0
            if crop.shape != (t, t):
                pad = np.zeros((t, t), np.float32)
                pad[: crop.shape[0], : crop.shape[1]] = crop
                crop = pad
            crops.append(crop[None])
        return {self.input_name: np.stack(crops)}


def quantize_onnx_int8(
    onnx_path: str | Path,
    out_path: str | Path,
    calib_images: list[np.ndarray],
    tile: int = 1024,
    calib_batches: int = 32,
) -> dict:
    """ONNX 정적 INT8 양자화 (엔트로피 취지의 MinMax/Entropy 캘리브레이션)."""
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    onnx_path, out_path = Path(onnx_path), Path(out_path)
    pre = out_path.with_suffix(".pre.onnx")
    quant_pre_process(str(onnx_path), str(pre))  # shape inference + 최적화

    sess = ort.InferenceSession(str(pre), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    reader = _CalibReader(calib_images, input_name, tile, batches=calib_batches)
    quantize_static(
        str(pre), str(out_path), reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Entropy,
    )
    pre.unlink(missing_ok=True)
    return {"onnx_int8": str(out_path), "calib_images": len(calib_images),
            "calib_batches": calib_batches, "method": "entropy(QDQ)"}


def quantization_gate(fp_metrics: dict, int8_metrics: dict,
                      max_recall_drop_pp: float = 0.002) -> tuple[bool, list[str]]:
    """INT8 정확도 게이트 (MDL-05): 클래스별/구간별 recall 하락 ≤ 0.2%p.

    미달 시 False — FP16을 운용점으로 유지한다 (13장 리스크 대응).
    """
    failures = []
    for key in ("instance_recall", "recall_2_10px", "recall_10_100px",
                "recall_100_1000px", "structural_accuracy"):
        fp_v, q_v = fp_metrics.get(key), int8_metrics.get(key)
        if fp_v is None or q_v is None:
            continue
        if fp_v - q_v > max_recall_drop_pp:
            failures.append(
                f"{key}: {fp_v:.4f} → {q_v:.4f} "
                f"(하락 {(fp_v - q_v) * 100:.2f}%p > {max_recall_drop_pp * 100:.1f}%p)")
    fa_fp, fa_q = fp_metrics.get("fa_per_image"), int8_metrics.get("fa_per_image")
    if fa_fp is not None and fa_q is not None and fa_q > fa_fp * 2 + 0.01:
        failures.append(f"FA/image 급증: {fa_fp:.3f} → {fa_q:.3f}")
    return not failures, failures


def write_quantization_report(path: str | Path, quant_meta: dict,
                              fp_metrics: dict, int8_metrics: dict,
                              passed: bool, failures: list[str]) -> None:
    Path(path).write_text(json.dumps({
        "quantization": quant_meta,
        "fp_metrics": fp_metrics,
        "int8_metrics": int8_metrics,
        "gate_passed": passed,
        "failures": failures,
        "decision": "INT8 승인" if passed else "FP16 유지 (게이트 미달)",
    }, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
