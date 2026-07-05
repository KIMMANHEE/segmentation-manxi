"""TensorRT 엔진 빌드 + INT8 캘리브레이션 + GPU 실측 벤치 (기획서 MDL-05, 6.1).

검사기 GPU 장비에서 실행하는 도구 모음. 이 개발 컨테이너에는 GPU가 없으므로
코드 경로는 GPU 장비에서 `cellseg trt-build / trt-bench / realtime-bench`로
검증한다.

- build_engine: ONNX → TRT 엔진 (FP16 기본, INT8 옵션+엔트로피 캘리브레이션),
  동적 배치 프로파일 {min,opt,max}, 엔진 메타(GPU/드라이버/TRT 버전) 기록
- Int8EntropyCalibrator: 대표 이미지 500–1,000장 캘리브레이션 (MDL-05)
- benchmark_engine: CUDA event 기반 배치 레이턴시 실측 (EVL-10)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _require_trt():
    try:
        import tensorrt as trt
        return trt
    except ImportError as exc:
        raise RuntimeError(
            "TensorRT 미설치 — 검사기 GPU 장비에서 실행하세요 "
            "(pip install tensorrt, NVIDIA 드라이버/CUDA 필요)") from exc


def make_int8_calibrator(trt, calib_images: list[np.ndarray], input_shape: tuple[int, ...],
                         cache_path: str | Path):
    """엔트로피 캘리브레이터 (IInt8EntropyCalibrator2, MDL-05).

    calib_images: (H,W) uint8 대표 이미지(권장 500–1,000장). input_shape의
    (h,w)로 무작위 crop해 배치를 공급한다.

    디바이스 버퍼는 torch CUDA 텐서로 잡아 pycuda 의존을 없앤다(torch는 이미
    필수 의존이므로 별도 설치 불필요).
    """
    import torch

    batch, _, h, w = input_shape
    rng = np.random.default_rng(0)

    class _Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.index = 0
            # 캘리브레이션 배치를 담을 상주 디바이스 버퍼(float32)
            self.device_input = torch.empty(input_shape, dtype=torch.float32,
                                            device="cuda").contiguous()
            self.cache_path = Path(cache_path)

        def get_batch_size(self):
            return batch

        def get_batch(self, names):
            if self.index >= len(calib_images):
                return None
            crops = []
            for _ in range(batch):
                img = calib_images[self.index % len(calib_images)]
                self.index += 1
                y0 = int(rng.integers(0, max(1, img.shape[0] - h)))
                x0 = int(rng.integers(0, max(1, img.shape[1] - w)))
                crop = img[y0:y0 + h, x0:x0 + w].astype(np.float32) / 255.0
                if crop.shape != (h, w):
                    pad = np.zeros((h, w), np.float32)
                    pad[: crop.shape[0], : crop.shape[1]] = crop
                    crop = pad
                crops.append(crop[None])
            batch_arr = np.ascontiguousarray(np.stack(crops))
            self.device_input.copy_(torch.from_numpy(batch_arr))
            return [int(self.device_input.data_ptr())]

        def read_calibration_cache(self):
            if self.cache_path.exists():
                return self.cache_path.read_bytes()
            return None

        def write_calibration_cache(self, cache):
            self.cache_path.write_bytes(cache)

    return _Calibrator()


def build_engine(
    onnx_path: str | Path,
    engine_path: str | Path,
    *,
    precision: str = "fp16",              # fp32 | fp16 | int8
    min_batch: int = 1, opt_batch: int = 8, max_batch: int = 16,
    tile: int = 1024,
    calib_images: list[np.ndarray] | None = None,
    workspace_gb: float = 4.0,
) -> dict:
    """ONNX → TRT 엔진 빌드. 반환: 엔진 메타 dict (MDL-05).

    엔진은 GPU/드라이버 버전에 종속되므로 장비별로 빌드하며, 메타 파일에
    빌드 환경을 기록해 로드 시 호환성 검증(INF-01)에 사용한다.
    """
    trt = _require_trt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    NDCF = trt.NetworkDefinitionCreationFlag
    # TRT 버전별 정밀도 제어 방식 분기:
    # - TRT 8~10: 약타입 네트워크 + BuilderFlag.FP16/INT8로 정밀도 허용
    # - TRT 11+: BuilderFlag.FP16/INT8이 제거됨. 정밀도는 강타입(STRONGLY_TYPED)
    #   네트워크의 ONNX 타입으로 결정된다 → FP16 엔진은 FP16 ONNX가 필요.
    has_precision_flags = hasattr(trt.BuilderFlag, "FP16")
    use_strongly_typed = (not has_precision_flags) and hasattr(NDCF, "STRONGLY_TYPED")

    network_flags = 0
    if hasattr(NDCF, "EXPLICIT_BATCH"):   # TRT 8.x만 필요(10+는 기본)
        network_flags |= 1 << int(NDCF.EXPLICIT_BATCH)
    if use_strongly_typed:
        network_flags |= 1 << int(NDCF.STRONGLY_TYPED)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    onnx_bytes = Path(onnx_path).read_bytes()
    if not parser.parse(onnx_bytes):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX 파싱 실패:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                                 int(workspace_gb * (1 << 30)))

    def _set_flag(*names):
        for n in names:
            f = getattr(trt.BuilderFlag, n, None)
            if f is not None:
                config.set_flag(f)
                return True
        return False

    fast_fp16 = getattr(builder, "platform_has_fast_fp16", True)
    if has_precision_flags:
        # 약타입 경로(TRT 8~10)
        if precision in ("fp16", "int8") and fast_fp16:
            _set_flag("FP16")
        if precision == "int8":
            if not calib_images:
                raise ValueError("INT8 빌드에는 캘리브레이션 이미지가 필요합니다 (MDL-05)")
            _set_flag("INT8")
            config.int8_calibrator = make_int8_calibrator(
                trt, calib_images, (opt_batch, 1, tile, tile),
                Path(engine_path).with_suffix(".calib"))
    else:
        # 강타입 경로(TRT 11+): 정밀도는 ONNX 타입이 결정. FP32 ONNX로
        # fp16을 요청하면 FP16이 되지 않으므로 명확히 경고하고 TF32는 허용.
        _set_flag("TF32")
        if precision == "int8":
            raise RuntimeError(
                "이 TRT는 강타입 API(BuilderFlag.INT8 없음)입니다. "
                "INT8은 TRT 10.x 설치 또는 QDQ 삽입 ONNX가 필요합니다.")
        if precision == "fp16":
            print("[경고] 이 TRT는 강타입 API라 BuilderFlag.FP16이 없습니다. "
                  "FP32 ONNX로 빌드하면 엔진도 FP32(TF32 가속)입니다. "
                  "진짜 FP16 엔진은 `cellseg export --fp16`로 만든 FP16 ONNX를 쓰거나 "
                  "TRT 10.x를 설치하세요(기획서 §3.3 권장 버전).")

    # 동적 배치 프로파일 (INF-04와 일치: {min,opt,max})
    profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name
    profile.set_shape(input_name,
                      (min_batch, 1, tile, tile),
                      (opt_batch, 1, tile, tile),
                      (max_batch, 1, tile, tile))
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TRT 엔진 빌드 실패 — 로그 확인")
    engine_path = Path(engine_path)
    engine_path.write_bytes(serialized)

    import torch
    meta = {
        "onnx": str(onnx_path),
        "engine": str(engine_path),
        "precision": precision,
        "batch_profile": [min_batch, opt_batch, max_batch],
        "tile": tile,
        "trt_version": trt.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "driver_cuda": torch.version.cuda,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = engine_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def benchmark_engine(engine_path: str | Path, batch: int = 8, tile: int = 1024,
                     warmup: int = 10, runs: int = 100) -> dict:
    """CUDA event 기반 엔진 레이턴시 실측 (EVL-10). GPU 장비 전용."""
    import torch
    from .backends import TensorRTBackend
    backend = TensorRTBackend(engine_path)
    x = torch.rand(batch, 1, tile, tile, device="cuda")
    for _ in range(warmup):
        backend(x)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(runs):
        start.record()
        backend(x)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return {
        "batch": batch, "tile": tile, "runs": runs,
        "mean_ms": sum(times) / len(times),
        "p50_ms": times[len(times) // 2],
        "p99_ms": times[min(len(times) - 1, int(len(times) * 0.99))],
        "per_tile_ms": (sum(times) / len(times)) / batch,
    }
