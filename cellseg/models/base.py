"""모델 플러그인 인터페이스 (기획서 9.2 MDL-01, 9.3).

신규 아키텍처는 `BaseSegModel`을 구현하고 `@MODEL_REGISTRY.register("name")`으로
등록하면 학습·평가·내보내기·배포가 기존 파이프라인을 그대로 재사용한다.
"""
from __future__ import annotations

import time
from abc import abstractmethod
from typing import Any, Callable

import torch
import torch.nn as nn


class ModelRegistry:
    """데코레이터 기반 모델 레지스트리."""

    def __init__(self) -> None:
        self._registry: dict[str, type[BaseSegModel]] = {}

    def register(self, name: str) -> Callable[[type], type]:
        def deco(cls: type) -> type:
            if name in self._registry:
                raise KeyError(f"이미 등록된 모델명: {name}")
            self._registry[name] = cls
            cls.registry_name = name
            return cls
        return deco

    def get(self, name: str) -> type[BaseSegModel]:
        if name not in self._registry:
            raise KeyError(f"미등록 모델: {name} (등록됨: {sorted(self._registry)})")
        return self._registry[name]

    def names(self) -> list[str]:
        return sorted(self._registry)


MODEL_REGISTRY = ModelRegistry()


class BaseSegModel(nn.Module):
    """세그멘테이션 모델 공통 인터페이스.

    구현 규약 (9.3):
      forward(x) -> {"logits": Tensor | {roi: Tensor}, "aux": ...}
      get_loss(outputs, targets) -> {"total": Tensor, ...항목별}
      export_onnx / latency_profile 은 기본 구현 제공 — 특수 op만 오버라이드
    """

    registry_name: str = "base"

    @abstractmethod
    def forward(self, x: torch.Tensor) -> dict[str, Any]: ...

    def get_loss(self, outputs: dict, targets: Any) -> dict[str, torch.Tensor]:
        """기본 구현: 손실 조합기(training.losses.LossCombiner) 위임.

        조합기는 trainer가 `attach_loss()`로 주입한다.
        """
        if not hasattr(self, "_loss_fn"):
            raise RuntimeError("손실 조합기가 주입되지 않았습니다. attach_loss() 또는 get_loss 오버라이드 필요")
        return self._loss_fn(outputs, targets)

    def attach_loss(self, loss_fn) -> None:
        self._loss_fn = loss_fn

    def export_onnx(self, path: str, input_spec: tuple[int, ...] = (1, 1, 1024, 1024),
                    opset: int = 17) -> str:
        """PyTorch → ONNX (동적 배치 축). 기본 구현 (MDL-05)."""
        self.eval()
        dummy = torch.randn(*input_spec)
        wrapper = _FlatOutputWrapper(self)
        torch.onnx.export(
            wrapper, dummy, path, opset_version=opset,
            input_names=["input"],
            output_names=wrapper.output_names,
            dynamic_axes={"input": {0: "batch"},
                          **{n: {0: "batch"} for n in wrapper.output_names}},
            dynamo=False,
        )
        return path

    @torch.no_grad()
    def latency_profile(self, input_spec: tuple[int, ...] = (1, 1, 1024, 1024),
                        warmup: int = 3, runs: int = 10,
                        device: str | None = None) -> dict[str, float]:
        """실측 레이턴시 프로파일 (벤치마크 하니스 MDL-04에서 사용)."""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device).eval()
        x = torch.randn(*input_spec, device=device)
        for _ in range(warmup):
            self(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            self(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        return {
            "mean_ms": sum(times) / len(times),
            "p50_ms": times[len(times) // 2],
            "p99_ms": times[min(len(times) - 1, int(len(times) * 0.99))],
            "device": device,
            "input_spec": list(input_spec),
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class _FlatOutputWrapper(nn.Module):
    """ONNX export용: dict 출력을 텐서 튜플로 평탄화."""

    def __init__(self, model: BaseSegModel):
        super().__init__()
        self.model = model
        with torch.no_grad():
            model.eval()
            out = model(torch.randn(1, getattr(model, "in_channels", 1), 64, 64))
        logits = out["logits"]
        self.is_multihead = isinstance(logits, dict)
        self.output_names = (
            [f"logits_{k}" for k in logits] if self.is_multihead else ["logits"])

    def forward(self, x):
        out = self.model(x)
        logits = out["logits"]
        if self.is_multihead:
            return tuple(logits[k] for k in logits)
        return logits


def build_model(cfg: dict) -> BaseSegModel:
    """config의 model 섹션으로 모델 인스턴스 생성 (MDL-02: model.name만 교체)."""
    params = dict(cfg.get("model", cfg))
    name = params.pop("name")
    cls = MODEL_REGISTRY.get(name)
    import inspect
    accepted = set(inspect.signature(cls.__init__).parameters)
    params = {k: v for k, v in params.items() if k in accepted}
    return cls(**params)
