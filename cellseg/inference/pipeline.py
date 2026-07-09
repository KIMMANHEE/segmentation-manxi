"""실시간(온라인) 추론 파이프라인 (기획서 6.1, 6.2).

수신 → 전처리(축소본 동시 생성) → Stage 1 ROI 파싱 → 구조 판정 → 동적 타일링
→ Stage 2 결함 세그 → 스티칭 → Blob 분석 → 판정 룰 엔진 → 출력.

GPU가 있으면 CUDA로, 없으면 CPU로 동일 코드가 동작한다(TensorRT 백엔드는
Export Engine 산출물을 사용하는 확장점). 단계별 레이턴시를 CUDA event/
호스트 타임스탬프로 계측한다(EVL-10). 어떤 오류에서도 무판정 없이
fail-safe 판정을 출력한다(INF-09, SYS-02).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch

from cellseg.config.schema import ClassSchema
from cellseg.models.base import BaseSegModel

from .blob import (DefectInstance, extract_instances,
                   extract_instances_from_labelmap)
from .rules import RuleEngine
from .structure import StructuralJudgment, analyze_tab_structure
from .tiling import TilePlan, plan_tiles


class LatencyProfiler:
    """단계별 계측 (EVL-10). 이미지별 breakdown과 히스토리를 유지한다."""

    def __init__(self):
        self.current: dict[str, float] = {}
        self.history: list[dict[str, float]] = []

    def reset(self) -> None:
        self.current = {}

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.current[name] = self.current.get(name, 0.0) + (time.perf_counter() - t0) * 1000

    def commit(self) -> dict[str, float]:
        self.current["total"] = sum(v for k, v in self.current.items() if k != "total")
        self.history.append(dict(self.current))
        return self.current

    def percentile(self, key: str, q: float) -> float:
        values = sorted(h.get(key, 0.0) for h in self.history)
        if not values:
            return 0.0
        return values[min(len(values) - 1, int(len(values) * q))]

    def summary(self) -> dict:
        return {
            "count": len(self.history),
            "p50_ms": self.percentile("total", 0.50),
            "p95_ms": self.percentile("total", 0.95),
            "p99_ms": self.percentile("total", 0.99),
            "mean_ms": (sum(h.get("total", 0) for h in self.history)
                        / max(1, len(self.history))),
        }


@dataclass
class InspectionResult:
    image_id: str
    verdict: str                                  # OK | NG | RECHECK
    instances: list[DefectInstance] = field(default_factory=list)
    structural: StructuralJudgment | None = None
    reasons: list[dict] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    roi_mask: np.ndarray | None = None            # Stage 1 출력 (축소 해상도)
    prob_maps: dict[str, tuple[np.ndarray, tuple[int, int]]] | None = None
    defect_heat: np.ndarray | None = None         # 픽셀별 결함 score 히트맵 (H,W) uint8 0..255
    error: str | None = None
    fail_safe: bool = False
    model_version: str | None = None
    rule_version: int | None = None

    def to_record(self) -> dict:
        return {
            "image_id": self.image_id,
            "verdict": self.verdict,
            "fail_safe": self.fail_safe,
            "error": self.error,
            "structural": self.structural.defects if self.structural else [],
            "num_instances": len(self.instances),
            "instances": [i.to_dict() for i in self.instances],
            "reasons": self.reasons,
            "latency_ms": self.latency_ms,
            "model_version": self.model_version,
            "rule_version": self.rule_version,
        }


class InspectionPipeline:
    """2-스테이지 캐스케이드 검사 파이프라인."""

    def __init__(
        self,
        stage1_model: BaseSegModel,
        stage2_model: BaseSegModel,
        schema: ClassSchema,
        rule_engine: RuleEngine,
        cfg: dict,
        device: str | None = None,
        model_version: str | None = None,
        anomaly_model: BaseSegModel | None = None,
        anomaly_threshold: float | None = None,
        fp16: bool = False,
    ):
        from .backends import wrap_backend
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = fp16
        # 모델은 백엔드로 감싸 서빙한다: PyTorch(기본) / ONNX Runtime / TensorRT.
        # nn.Module을 넘기면 TorchBackend로 자동 래핑된다 (3.2 포팅 인터페이스).
        # fp16=True면 TorchBackend가 CUDA autocast로 반정밀 추론(설계 "FP16 기본").
        self.m1 = wrap_backend(stage1_model, self.device, fp16=fp16)
        self.m2 = wrap_backend(stage2_model, self.device, fp16=fp16)
        # M3 anomaly 채널 (옵션, MDL-10a): 임계값은 calibrate()로 산정된 값
        self.m3 = wrap_backend(anomaly_model, self.device, fp16=fp16) if anomaly_model else None
        self.anomaly_threshold = anomaly_threshold
        self.schema = schema
        self.rules = rule_engine
        self.cfg = cfg
        self.model_version = model_version
        self.profiler = LatencyProfiler()

        s1 = cfg.get("stage1", {})
        s2 = cfg.get("stage2", {})
        self.downscale = int(s1.get("downscale", 4))
        self.tile_size = int(s2.get("tile_size", 1024))
        self.tile_overlap = int(s2.get("tile_overlap", 64))
        self.batch_profiles = list(s2.get("batch_profiles", [4, 8, 16]))
        rt = cfg.get("runtime", {})
        self.fail_safe_verdict = rt.get("fail_safe_verdict", "RECHECK")
        self.keep_prob_maps = bool(rt.get("keep_prob_maps", False))
        self.warmup_runs = int(rt.get("warmup_runs", 0))

    # --- 모델 로더/교체 (INF-01/02) ---
    def warmup(self, image_shape: tuple[int, int] | None = None) -> None:
        """로드 시 워밍업 N회 — 첫 추론 지연(커널 컴파일 등) 제거."""
        h, w = image_shape or (self.tile_size, self.tile_size * 2)
        dummy = np.full((h, w), 128, dtype=np.uint8)
        for _ in range(max(1, self.warmup_runs)):
            self.inspect(dummy, image_id="__warmup__", record_latency=False)

    def swap_stage2(self, new_model, version: str | None = None) -> None:
        """무중단 모델 교체(INF-02): 새 모델 워밍업 완료 후 원자적 스왑.

        new_model은 nn.Module 또는 InferenceBackend (TRT 엔진 교체 동일 경로).
        """
        from .backends import wrap_backend
        backend = wrap_backend(new_model, self.device)
        backend.warmup((1, 1, self.tile_size, self.tile_size))
        self.m2 = backend  # 파이썬 속성 교체는 원자적
        if version:
            self.model_version = version

    # --- 내부 단계 ---
    @torch.no_grad()
    def _stage1(self, tensor: torch.Tensor) -> np.ndarray:
        small = torch.nn.functional.interpolate(
            tensor, scale_factor=1.0 / self.downscale, mode="bilinear", align_corners=False)
        logits = self.m1(small)["logits"]
        return logits.argmax(dim=1)[0].to("cpu").numpy().astype(np.uint8)

    @torch.no_grad()
    def _stage2(self, tensor: torch.Tensor, tiles: list[TilePlan]) -> dict[str, list[np.ndarray]]:
        """타일들을 동적 배치로 추론해 head별 확률맵 목록 반환."""
        if not tiles:
            return {}
        crops = []
        for t in tiles:
            crop = tensor[0, :, t.y0:t.y1, t.x0:t.x1]
            if crop.shape[-2:] != (self.tile_size, self.tile_size):
                pad = torch.zeros(1, self.tile_size, self.tile_size,
                                  device=tensor.device, dtype=tensor.dtype)
                pad[:, : crop.shape[-2], : crop.shape[-1]] = crop
                crop = pad
            crops.append(crop)
        batch = torch.stack(crops)
        # 동적 배치: 프로파일 상한 단위로만 쪼개고 실제 타일 수로 추론 (INF-04)
        max_batch = max(self.batch_profiles)
        outputs: dict[str, list[np.ndarray]] = {}
        for i in range(0, len(batch), max_batch):
            chunk = batch[i:i + max_batch]
            logits = self.m2(chunk)["logits"]
            for roi, lg in logits.items():
                # fp16 백엔드면 softmax 출력이 half — numpy/후처리 dtype 안정성을
                # 위해 float32로 캐스팅한다.
                probs = lg.softmax(dim=1).float().to("cpu").numpy()
                outputs.setdefault(roi, []).extend(probs[j] for j in range(len(chunk)))
        return outputs

    def _stitch_roi(self, roi: str, tile_probs: list[np.ndarray], tiles: list[TilePlan],
                    roi_mask: np.ndarray, image_shape: tuple[int, int],
                    ) -> tuple[np.ndarray, tuple[int, int]] | None:
        """ROI bbox 영역만 스티칭(메모리 절약). 반환: (확률맵, 전역 offset)."""
        idx = self.schema.roi_index(roi)
        ys, xs = np.where(roi_mask == idx)
        if ys.size == 0:
            return None
        s = self.downscale
        h, w = image_shape
        y0, y1 = max(0, ys.min() * s), min(h, (ys.max() + 1) * s)
        x0, x1 = max(0, xs.min() * s), min(w, (xs.max() + 1) * s)
        C = tile_probs[0].shape[0]
        canvas = np.zeros((C, y1 - y0, x1 - x0), dtype=np.float32)
        for prob, t in zip(tile_probs, tiles):
            iy0, iy1 = max(t.y0, y0), min(t.y1, y1)
            ix0, ix1 = max(t.x0, x0), min(t.x1, x1)
            if iy0 >= iy1 or ix0 >= ix1:
                continue
            src = prob[:, iy0 - t.y0: iy1 - t.y0, ix0 - t.x0: ix1 - t.x0]
            dst = canvas[:, iy0 - y0: iy1 - y0, ix0 - x0: ix1 - x0]
            np.maximum(dst, src, out=dst)
        # ROI 게이팅: ROI 밖 확률 제거 (배경 오검 억제)
        gate_small = (roi_mask == idx)[y0 // s: (y1 + s - 1) // s, x0 // s: (x1 + s - 1) // s]
        gate = np.kron(gate_small, np.ones((s, s), dtype=bool))[: y1 - y0, : x1 - x0]
        if gate.shape != canvas.shape[1:]:
            g = np.zeros(canvas.shape[1:], dtype=bool)
            gh, gw = min(gate.shape[0], g.shape[0]), min(gate.shape[1], g.shape[1])
            g[:gh, :gw] = gate[:gh, :gw]
            gate = g
        canvas[1:] *= gate
        return canvas, (int(y0), int(x0))

    @torch.no_grad()
    def _stage2_compact(self, tensor: torch.Tensor, tiles: list[TilePlan],
                        ) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
        """실시간 압축 경로: GPU에서 softmax+argmax 후 head별로 (score, cls)
        2장만 CPU로 전송한다. 전체 확률맵(채널 C장) 전송 대비 D2H 대역폭을
        C/2배 절감 — stage2 후처리 병목의 핵심 (기획서 6.1 GPU 후처리).
        """
        if not tiles:
            return {}
        crops = []
        for t in tiles:
            crop = tensor[0, :, t.y0:t.y1, t.x0:t.x1]
            if crop.shape[-2:] != (self.tile_size, self.tile_size):
                pad = torch.zeros(1, self.tile_size, self.tile_size,
                                  device=tensor.device, dtype=tensor.dtype)
                pad[:, : crop.shape[-2], : crop.shape[-1]] = crop
                crop = pad
            crops.append(crop)
        batch = torch.stack(crops)
        # TRT/torch 백엔드는 동적 배치를 지원하므로 프로파일 상한(max_batch)
        # 단위로만 쪼개고 실제 타일 수 그대로 추론한다(패딩 낭비 제거).
        max_batch = max(self.batch_profiles)
        outputs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for i in range(0, len(batch), max_batch):
            chunk = batch[i:i + max_batch]
            logits = self.m2(chunk)["logits"]
            for roi, lg in logits.items():
                # GPU에서 softmax → 승자 클래스/score만 추출해 전송량 최소화
                score, cls = lg.softmax(dim=1).max(dim=1)
                score_np = score.float().to("cpu").numpy()
                cls_np = cls.to(torch.uint8).to("cpu").numpy()
                outputs.setdefault(roi, []).extend(
                    (score_np[j], cls_np[j]) for j in range(len(chunk)))
        return outputs

    def _stitch_compact(self, roi: str,
                        tile_data: list[tuple[np.ndarray, np.ndarray]],
                        tiles: list[TilePlan], roi_mask: np.ndarray,
                        image_shape: tuple[int, int],
                        ) -> tuple[np.ndarray, np.ndarray, tuple[int, int]] | None:
        """압축 경로 스티칭. overlap은 score가 큰 쪽의 (score, cls)를 채택.
        반환: (cls_canvas uint8, score_canvas float32, 전역 offset)."""
        idx = self.schema.roi_index(roi)
        ys, xs = np.where(roi_mask == idx)
        if ys.size == 0:
            return None
        s = self.downscale
        h, w = image_shape
        y0, y1 = max(0, ys.min() * s), min(h, (ys.max() + 1) * s)
        x0, x1 = max(0, xs.min() * s), min(w, (xs.max() + 1) * s)
        score_canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        cls_canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        for (score_t, cls_t), t in zip(tile_data, tiles):
            iy0, iy1 = max(t.y0, y0), min(t.y1, y1)
            ix0, ix1 = max(t.x0, x0), min(t.x1, x1)
            if iy0 >= iy1 or ix0 >= ix1:
                continue
            src_s = score_t[iy0 - t.y0: iy1 - t.y0, ix0 - t.x0: ix1 - t.x0]
            src_c = cls_t[iy0 - t.y0: iy1 - t.y0, ix0 - t.x0: ix1 - t.x0]
            ds = score_canvas[iy0 - y0: iy1 - y0, ix0 - x0: ix1 - x0]
            dc = cls_canvas[iy0 - y0: iy1 - y0, ix0 - x0: ix1 - x0]
            better = src_s > ds
            ds[better] = src_s[better]
            dc[better] = src_c[better]
        # ROI 게이팅: ROI 밖은 background(0)로
        gate_small = (roi_mask == idx)[y0 // s: (y1 + s - 1) // s, x0 // s: (x1 + s - 1) // s]
        gate = np.kron(gate_small, np.ones((s, s), dtype=bool))[: y1 - y0, : x1 - x0]
        if gate.shape != cls_canvas.shape:
            g = np.zeros(cls_canvas.shape, dtype=bool)
            gh, gw = min(gate.shape[0], g.shape[0]), min(gate.shape[1], g.shape[1])
            g[:gh, :gw] = gate[:gh, :gw]
            gate = g
        cls_canvas[~gate] = 0
        return cls_canvas, score_canvas, (int(y0), int(x0))

    @torch.no_grad()
    def _anomaly_instances(self, tensor: torch.Tensor, tiles: list[TilePlan],
                           roi_mask: np.ndarray, image_shape: tuple[int, int],
                           known: list[DefectInstance]) -> list[DefectInstance]:
        """M3 anomaly map → 미지 결함 인스턴스 (MDL-10a).

        기지 클래스 인스턴스와 겹치는 blob은 제외하고(이미 M2가 분류),
        ROI 내부의 잔여 이상 영역만 unknown_anomaly로 보고한다.
        """
        if self.m3 is None or self.anomaly_threshold is None or not tiles:
            return []
        from scipy import ndimage

        h, w = image_shape
        canvas = np.zeros((h, w), dtype=np.float32)
        for t in tiles:
            crop = tensor[:, :, t.y0:t.y1, t.x0:t.x1]
            amap = self.m3(crop)["logits"][0, 0].to("cpu").numpy()
            region = canvas[t.y0:t.y1, t.x0:t.x1]
            np.maximum(region, amap[: t.height, : t.width], out=region)

        mask = canvas >= self.anomaly_threshold
        if not mask.any():
            return []
        s = self.downscale
        known_boxes = [k.bbox for k in known]
        out: list[DefectInstance] = []
        labeled, n = ndimage.label(mask)
        for i in range(1, n + 1):
            comp = labeled == i
            area = int(comp.sum())
            if area < 2:
                continue
            ys, xs = np.where(comp)
            bbox = (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1)
            # 기지 인스턴스와 겹치면 제외
            if any(not (bbox[2] <= kb[0] or kb[2] <= bbox[0]
                        or bbox[3] <= kb[1] or kb[3] <= bbox[1])
                   for kb in known_boxes):
                continue
            cy, cx = float(ys.mean()), float(xs.mean())
            roi_val = int(roi_mask[min(int(cy) // s, roi_mask.shape[0] - 1),
                                   min(int(cx) // s, roi_mask.shape[1] - 1)])
            if roi_val == 0:
                continue  # 배경 이상은 무시 (ROI 게이팅)
            score = float(canvas[comp].max())
            out.append(DefectInstance(
                roi=self.schema.roi_names[roi_val],
                defect_class="unknown_anomaly", class_index=-1,
                area_px=area, bbox=bbox, centroid=(cy, cx),
                score_mean=float(canvas[comp].mean()), score_max=score,
                elongation=max(bbox[2] - bbox[0], bbox[3] - bbox[1])
                / max(1, min(bbox[2] - bbox[0], bbox[3] - bbox[1])),
                extra={"channel": "m3_anomaly"}))
        return out

    # --- 공개 API ---
    def inspect(self, image: np.ndarray, image_id: str = "unknown",
                record_latency: bool = True) -> InspectionResult:
        """이미지 1장 검사. 오류 시에도 반드시 판정을 출력한다 (fail-safe)."""
        prof = self.profiler
        prof.reset()
        try:
            result = self._inspect_inner(image, image_id, prof)
        except Exception as exc:  # INF-09 / SYS-02: 무판정 금지
            result = InspectionResult(
                image_id=image_id, verdict=self.fail_safe_verdict,
                error=f"{type(exc).__name__}: {exc}", fail_safe=True,
                model_version=self.model_version,
                rule_version=self.rules.table.version,
            )
        if record_latency and image_id != "__warmup__":
            result.latency_ms = prof.commit()
        return result

    def _inspect_inner(self, image: np.ndarray, image_id: str,
                       prof: LatencyProfiler) -> InspectionResult:
        h, w = image.shape

        with prof.stage("preprocess"):  # H2D 전송 + 정규화
            if not image.flags.writeable:
                image = image.copy()
            host = torch.from_numpy(np.ascontiguousarray(image))
            if self.device == "cuda":
                # pinned memory + 비동기 H2D (IMG-05): 16.4MB 기준 ≈ 0.7~1ms
                host = host.pin_memory()
                tensor = host.to(self.device, non_blocking=True)
            else:
                tensor = host
            tensor = tensor.float().div_(255.0).unsqueeze(0).unsqueeze(0)

        with prof.stage("stage1_roi"):
            roi_mask = self._stage1(tensor)

        with prof.stage("structure"):
            scfg = self.cfg.get("structure", {})
            structural = analyze_tab_structure(
                roi_mask, self.schema.roi_index("tab"),
                min_tab_area_ratio=float(scfg.get("min_tab_area_ratio", 0.001)),
                aspect_ratio_range=tuple(scfg.get("aspect_ratio_range", (1.2, 30.0))),
                solidity_min=float(scfg.get("solidity_min", 0.85)),
                expected_tab_count=int(scfg.get("expected_tab_count", 1)),
            )
            # 구조 판정 위치: tab 영역 bbox를 원본 좌표로 스케일(없으면 전체 = tab 부재)
            s = self.downscale
            if structural.tab_bbox is not None:
                y0, x0, y1, x1 = structural.tab_bbox
                structural.tab_bbox = (y0 * s, x0 * s, min(h, y1 * s), min(w, x1 * s))
            else:
                structural.tab_bbox = (0, 0, h, w)

        with prof.stage("tile_plan"):
            roi_indices = [self.schema.roi_index(r) for r in self.schema.defect_classes]
            tiles = plan_tiles(
                (h, w), roi_mask, roi_indices,
                tile_size=self.tile_size, overlap=self.tile_overlap,
                roi_mask_scale=self.downscale,
            )

        score_th = float(self.cfg.get("eval", {}).get("score_threshold", 0.5))
        instances: list[DefectInstance] = []
        prob_maps: dict[str, tuple[np.ndarray, tuple[int, int]]] = {}
        defect_heat: np.ndarray | None = None      # 픽셀별 결함 score(실제 모양)

        def _accumulate_heat(prob2d, cls_mask, offset):
            nonlocal defect_heat
            if not cls_mask.any():
                return
            if defect_heat is None:
                defect_heat = np.zeros((h, w), np.uint8)
            oy, ox = offset
            vals = np.where(cls_mask, np.clip(prob2d, 0, 1) * 255, 0).astype(np.uint8)
            dh = defect_heat[oy:oy + vals.shape[0], ox:ox + vals.shape[1]]
            np.maximum(dh, vals[:dh.shape[0], :dh.shape[1]], out=dh)

        if self.keep_prob_maps:
            # 전체 확률맵 보존 경로(threshold 스윕/재현 추론용, 6.3 BAT-03)
            with prof.stage("stage2_defect"):
                head_probs = self._stage2(tensor, tiles)
            with prof.stage("merge_blob"):
                for roi, probs in head_probs.items():
                    stitched = self._stitch_roi(roi, probs, tiles, roi_mask, (h, w))
                    if stitched is None:
                        continue
                    canvas, offset = stitched
                    per_class_th = {
                        cls: self.rules.class_thresholds.get((roi, cls), 0.5)
                        for cls in self.schema.defect_classes[roi]}
                    instances += extract_instances(
                        canvas, roi, self.schema.defect_classes[roi],
                        per_class_threshold=per_class_th,
                        score_threshold=score_th, offset=offset)
                    prob_maps[roi] = (canvas, offset)
                    # 결함 확률맵(채널1..의 최대)을 히트맵에 축적 — 실제 결함 모양
                    defprob = canvas[1:].max(axis=0) if canvas.shape[0] > 1 else canvas[0] * 0
                    _accumulate_heat(defprob, defprob >= score_th, offset)
        else:
            # 실시간 압축 경로: GPU에서 softmax+argmax → (score,cls)만 전송
            with prof.stage("stage2_defect"):
                head_compact = self._stage2_compact(tensor, tiles)
            with prof.stage("merge_blob"):
                for roi, tile_data in head_compact.items():
                    stitched = self._stitch_compact(roi, tile_data, tiles,
                                                    roi_mask, (h, w))
                    if stitched is None:
                        continue
                    cls_canvas, score_canvas, offset = stitched
                    per_class_th = {
                        cls: self.rules.class_thresholds.get((roi, cls), 0.5)
                        for cls in self.schema.defect_classes[roi]}
                    instances += extract_instances_from_labelmap(
                        cls_canvas, score_canvas, roi,
                        self.schema.defect_classes[roi],
                        per_class_threshold=per_class_th,
                        score_threshold=score_th, offset=offset)
                    # 결함 픽셀(cls>0)의 score를 히트맵에 축적 — 실제 결함 모양
                    _accumulate_heat(score_canvas, cls_canvas > 0, offset)

        if self.m3 is not None:
            with prof.stage("anomaly"):
                instances += self._anomaly_instances(
                    tensor, tiles, roi_mask, (h, w), instances)

        # 하나의 결함이 ROI 경계/임계값에서 여러 조각으로 쪼개진 것을 병합(display·판정 일치)
        merge_gap = int(self.cfg.get("eval", {}).get("merge_gap_px", 2))
        if merge_gap >= 0:
            from .blob import merge_instances
            instances = merge_instances(instances, gap_px=merge_gap)

        with prof.stage("rule_judge"):
            verdict, reasons = self.rules.judge(instances, structural)

        return InspectionResult(
            image_id=image_id, verdict=verdict, instances=instances,
            structural=structural, reasons=reasons, roi_mask=roi_mask,
            prob_maps=prob_maps if self.keep_prob_maps else None,
            defect_heat=defect_heat,
            model_version=self.model_version,
            rule_version=self.rules.table.version,
        )
