"""추론 백엔드 추상화 (기획서 3.2, 3.3).

실시간 파이프라인의 모델 호출부를 백엔드 인터페이스로 분리해, 동일 파이프라인
코드가 PyTorch(개발/학습 검증) ↔ ONNX Runtime(CPU/이식 검증) ↔ TensorRT
(검사기 GPU, 30ms 경로)를 교체 사용할 수 있게 한다.

호출 규약은 모델 플러그인과 동일: backend(x) -> {"logits": Tensor | {roi: Tensor}}
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch

from cellseg.models.base import BaseSegModel


class InferenceBackend(ABC):
    """추론 백엔드 인터페이스. 입력/출력 모두 torch.Tensor."""

    name: str = "base"

    @abstractmethod
    def __call__(self, x: torch.Tensor) -> dict: ...

    def warmup(self, input_spec: tuple[int, ...]) -> None:
        self(torch.zeros(*input_spec))


class TorchBackend(InferenceBackend):
    """PyTorch eager 백엔드 (기본). 학습 직후 모델을 그대로 서빙.

    fp16=True(설계 기본 운용점 "FP16 기본", 3.3)면 CUDA에서 autocast로
    반정밀 추론한다 — BatchNorm 등은 FP32로 유지되어 정확도 손실이 작고,
    TRT 엔진 빌드 전 개발/검증 단계의 즉시 가속에 쓴다.
    """

    name = "torch"

    def __init__(self, model: BaseSegModel, device: str | None = None,
                 fp16: bool = False):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.fp16 = fp16 and self.device == "cuda"

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> dict:
        x = x.to(self.device)
        if self.fp16:
            with torch.autocast("cuda", dtype=torch.float16):
                return self.model(x)
        return self.model(x)

    def state_dict(self):
        """체크포인트 저장 경로 호환 (재현 추론 INF-12)."""
        return self.model.state_dict()


class OrtBackend(InferenceBackend):
    """ONNX Runtime 백엔드 — Export Engine 산출물(ONNX 마스터) 서빙.

    출력명 규약(BaseSegModel.export_onnx): 단일 head는 "logits",
    멀티헤드는 "logits_{roi}".
    """

    name = "onnxruntime"

    def __init__(self, onnx_path: str | Path, providers: list[str] | None = None):
        import onnxruntime as ort
        if providers is None:
            # 사용 가능한 GPU 실행 프로바이더를 우선한다: TensorRT EP는 ORT가
            # 내부에서 TRT 엔진을 빌드/캐시하므로 TRT Python 빌더 API 변동을
            # 흡수한다. 다음 CUDA EP, 마지막으로 CPU. (onnxruntime-gpu 필요)
            available = ort.get_available_providers()
            preferred = ["TensorrtExecutionProvider", "CUDAExecutionProvider",
                         "CPUExecutionProvider"]
            providers = [p for p in preferred if p in available] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.active_providers = self.session.get_providers()
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, x: torch.Tensor) -> dict:
        outs = self.session.run(None, {self.input_name: x.detach().cpu().numpy()})
        if self.output_names == ["logits"]:
            return {"logits": torch.from_numpy(outs[0])}
        logits = {name.removeprefix("logits_"): torch.from_numpy(arr)
                  for name, arr in zip(self.output_names, outs)}
        return {"logits": logits}


class TensorRTBackend(InferenceBackend):
    """TensorRT 10.x 엔진 백엔드 — 검사기 GPU의 30ms 실측 경로 (3.3).

    TRT 10 명명 텐서 API(set_tensor_address + execute_async_v3)를 사용하고,
    I/O 버퍼는 torch CUDA 텐서로 잡아 복사 없이 바인딩한다(zero-copy).
    엔진은 `cellseg trt-build`(inference/trt.py) 또는 export 메타의
    trt_build_cmd(trtexec)로 장비에서 빌드한다.

    ※ 이 저장소 개발 컨테이너에는 GPU가 없어 단위검증은 OrtBackend로 하고,
      이 클래스는 GPU 장비에서 `cellseg trt-bench`로 검증한다.
    """

    name = "tensorrt"

    def __init__(self, engine_path: str | Path, device: str = "cuda"):
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError(
                "TensorRT 미설치. 검사기 GPU 환경(pip install tensorrt)에서 "
                "사용하세요. 개발 환경 이식성 검증은 OrtBackend가 담당합니다.") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRTBackend는 CUDA GPU가 필요합니다")
        self.trt = trt
        self.device = device
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(
                f"엔진 로드 실패: {engine_path} — GPU/드라이버/TRT 버전이 "
                "빌드 환경과 일치하는지 엔진 메타(.meta.json)를 확인하세요 (INF-01)")
        self.context = self.engine.create_execution_context()

        self.input_name = None
        self.output_names: list[str] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_names.append(name)
        self._out_bufs: dict[str, torch.Tensor] = {}  # 배치 크기별 재사용
        # 전용 비기본 스트림: 기본 스트림 사용 시 TRT가 매 enqueue마다 추가
        # cudaStreamSynchronize를 호출해 성능이 저하된다는 경고를 회피한다.
        self._stream = torch.cuda.Stream(device=self.device)

    def __call__(self, x: torch.Tensor) -> dict:
        x = x.to(self.device, non_blocking=True).contiguous().float()
        self.context.set_input_shape(self.input_name, tuple(x.shape))
        self.context.set_tensor_address(self.input_name, x.data_ptr())
        outs: dict[str, torch.Tensor] = {}
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            buf = self._out_bufs.get(name)
            if buf is None or tuple(buf.shape) != shape:
                buf = torch.empty(shape, device=self.device, dtype=torch.float32)
                self._out_bufs[name] = buf
            self.context.set_tensor_address(name, buf.data_ptr())
            outs[name] = buf
        with torch.cuda.stream(self._stream):
            ok = self.context.execute_async_v3(self._stream.cuda_stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 실패")
        self._stream.synchronize()
        if self.output_names == ["logits"]:
            return {"logits": outs["logits"]}
        return {"logits": {n.removeprefix("logits_"): t for n, t in outs.items()}}


def wrap_backend(model_or_backend, device: str | None = None,
                 fp16: bool = False) -> InferenceBackend:
    """nn.Module이면 TorchBackend로 감싸고, 이미 백엔드면 그대로 반환."""
    if isinstance(model_or_backend, InferenceBackend):
        return model_or_backend
    return TorchBackend(model_or_backend, device, fp16=fp16)


@torch.no_grad()
def backend_parity_check(a: InferenceBackend, b: InferenceBackend,
                         input_spec: tuple[int, ...] = (1, 1, 256, 256),
                         n_samples: int = 3, seed: int = 0,
                         max_diff_tol: float = 1e-3) -> dict:
    """두 백엔드 출력 정합성 검증 (EVL-04를 백엔드 수준으로 일반화)."""
    g = torch.Generator().manual_seed(seed)
    worst: dict[str, float] = {}
    for _ in range(n_samples):
        x = torch.rand(*input_spec, generator=g)
        oa, ob = a(x)["logits"], b(x)["logits"]
        if isinstance(oa, dict):
            for k in oa:
                d = float((oa[k].cpu() - ob[k].cpu()).abs().max())
                worst[k] = max(worst.get(k, 0.0), d)
        else:
            worst["logits"] = max(worst.get("logits", 0.0),
                                  float((oa.cpu() - ob.cpu()).abs().max()))
    passed = all(v <= max_diff_tol for v in worst.values())
    return {"passed": passed, "max_diffs": worst, "tolerance": max_diff_tol,
            "backends": [a.name, b.name]}
