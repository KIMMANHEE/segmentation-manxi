"""ROI 템플릿 (공정·제품 모델 기반 반자동 ROI 라벨).

기획 맥락: 2차전지 라인은 **공정(process)** 과 **제품 모델(model)** 로 나뉜다.
- 한 공정 안의 여러 제품 모델은 ROI 경계가 규칙적이고 상하좌우·크기 차이만 있다
  (예외 존재 가능).
- 공정(노칭/라미네이션/스태킹/셀조립/폴딩/리드/패키징/버스바)별로는 이미지 형태가
  다르다.

그래서 (공정, 모델)마다 ROI 영역을 기하(사각형/폴리곤, 정규화 0..1 좌표)로 한 번
정의해두고, 같은 모델의 이미지들에 **일괄 적용**한다. 모델별 미세 오프셋/스케일
차이는 dx/dy/scale로 개별 또는 일괄 조정한다. 규칙에서 벗어나는 예외 이미지는
에디터 Layer A로 손보정하며, 그 결과는 M1 학습 데이터가 된다.

정규화 좌표를 쓰므로 이미지 크기가 달라도 동일 템플릿이 스케일된다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

# 공정 목록 (id, 한글명). 공정별로 이미지 형태·ROI 구성이 다르다.
PROCESSES: list[dict] = [
    {"id": "notching", "name": "노칭 공정"},
    {"id": "lamination", "name": "라미네이션 공정"},
    {"id": "stacking", "name": "스태킹 공정"},
    {"id": "cell_assembly", "name": "셀 조립 공정"},
    {"id": "folding", "name": "폴딩 공정"},
    {"id": "lead", "name": "리드 공정"},
    {"id": "packaging", "name": "패키징 공정"},
    {"id": "busbar", "name": "버스바 공정"},
]


def load_process_rois(path: str | Path | None = None) -> dict[str, list[str]]:
    """공정별 ROI 세트(background 제외)를 로드한다.

    configs/schema/processes.yaml의 processes.<id>.rois. 정의되지 않은 공정은
    이 dict에 없으며, 호출부는 전역 ROI 세트로 폴백한다. 현재는 노칭만 정의됨.
    """
    import yaml
    from cellseg import CONFIG_ROOT
    path = Path(path) if path else CONFIG_ROOT / "schema" / "processes.yaml"
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, list[str]] = {}
    for pid, spec in (raw.get("processes") or {}).items():
        if spec and spec.get("rois"):
            out[pid] = list(spec["rois"])
    return out


def processes_with_rois() -> list[dict]:
    """PROCESSES에 공정별 ROI 세트를 붙여 반환. 미정의 공정은 rois=None(PENDING)."""
    roi_map = load_process_rois()
    return [{**p, "rois": roi_map.get(p["id"]), "defined": p["id"] in roi_map}
            for p in PROCESSES]


@dataclass
class RoiRegion:
    """ROI 한 영역. coords는 정규화(0..1). rect=[x0,y0,x1,y1], poly=[[x,y],...]."""
    roi: str
    shape: str          # rect | poly
    coords: list


def render_mask(regions: list[dict], W: int, H: int, roi_index: Callable[[str], int],
                dx: float = 0.0, dy: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """정규화 영역들을 (H,W) ROI 인덱스 맵으로 래스터화.

    dx/dy는 픽셀 오프셋, scale은 이미지 중심 기준 배율. 뒤 영역이 앞 영역을 덮는다
    (배경 0 위에 순서대로 페인트).
    """
    img = Image.new("L", (int(W), int(H)), 0)
    draw = ImageDraw.Draw(img)
    cx, cy = W / 2.0, H / 2.0

    def tx(nx: float, ny: float) -> tuple[float, float]:
        px, py = nx * W, ny * H
        px = cx + (px - cx) * scale + dx
        py = cy + (py - cy) * scale + dy
        return px, py

    for r in regions:
        idx = int(roi_index(r["roi"]))
        shape = r.get("shape", "rect")
        pts = r["coords"]
        if shape == "rect":
            x0, y0, x1, y1 = pts
            p0, p1 = tx(x0, y0), tx(x1, y1)
            draw.rectangle([min(p0[0], p1[0]), min(p0[1], p1[1]),
                            max(p0[0], p1[0]), max(p0[1], p1[1])], fill=idx)
        else:  # poly
            draw.polygon([tx(x, y) for x, y in pts], fill=idx)
    return np.asarray(img, dtype=np.uint8)


# 정렬용 ROI 공칭 밝기(그레이스케일). 노칭: 배경 0, electrode 30~60, insulation·tab 밝음.
ROI_NOMINAL_INTENSITY = {"background": 0, "electrode": 45, "insulation": 210, "tab": 235}


def _best_shift(template: np.ndarray, signal: np.ndarray, max_shift: int) -> tuple[int, float]:
    """1D 정규화 상호상관으로 template를 signal에 맞추는 (이동량 px, 최대 상관)을 찾는다.

    경계(gradient) 프로파일에 쓰면 평탄 영역에 휘둘리지 않고 ROI 경계에 잠금된다.
    반환 s>0 이면 template를 오른쪽으로 s px 옮겼을 때 signal과 가장 잘 맞음
    (= 실제 특징이 템플릿 대비 +s px 이동 → apply의 dx로 그대로 사용).
    """
    t = template.astype(np.float64)
    s = signal.astype(np.float64)
    t = t - t.mean()
    s = s - s.mean()
    tn = np.linalg.norm(t)
    if tn < 1e-6 or np.linalg.norm(s) < 1e-6:
        return 0, 0.0   # 특징 없음(평탄) → 이동 없음
    t /= tn
    best, best_shift = -2.0, 0
    n = len(s)
    for sh in range(-max_shift, max_shift + 1):
        if sh >= 0:
            a, b = t[:n - sh], s[sh:]
        else:
            a, b = t[-sh:], s[:n + sh]
        if len(a) < n // 2:
            continue
        bn = np.linalg.norm(b)
        if bn < 1e-6:
            continue
        corr = float(np.dot(a, b) / bn)
        if corr > best:
            best, best_shift = corr, sh
    return best_shift, best


def estimate_offset(image: np.ndarray, regions: list[dict], roi_index: Callable[[str], int],
                    max_shift: int = 120, intensity: dict | None = None,
                    min_corr: float = 0.35) -> tuple[int, int]:
    """이미지의 열/행 **경계(gradient)** 프로파일로 템플릿 정렬 (dx, dy) px를 추정한다.

    ROI 경계가 밝기 전이로 규칙적인 공정(노칭 등)에서 이미지마다 상하좌우로 몇~수십 px
    흔들리는 위치를 자동 보정한다. 원 밝기 프로파일이 아닌 그 **미분**을 상호상관하므로
    넓은 electrode 평탄 영역에 휘둘리지 않고 경계에 잠금된다. 상관 신뢰도가 min_corr
    미만이면(정렬 근거가 약하면) 그 축은 0을 반환한다 → 이미 맞은 이미지는 0 유지.
    """
    intensity = intensity or ROI_NOMINAL_INTENSITY
    img = image if image.ndim == 2 else image[..., 0]
    H, W = img.shape
    expected = render_mask(regions, W, H, lambda n: int(intensity.get(n, 0)))

    def grad(p):
        return np.diff(p.astype(np.float64))

    dx, cx = _best_shift(grad(expected.mean(axis=0)), grad(img.mean(axis=0)), max_shift)
    dy, cy = _best_shift(grad(expected.mean(axis=1)), grad(img.mean(axis=1)), max_shift)
    return (dx if cx >= min_corr else 0), (dy if cy >= min_corr else 0)


class RoiTemplateStore:
    """(공정, 모델)별 ROI 템플릿 JSON 저장소."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = {}
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))

    def _flush(self) -> None:
        self.path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False),
                             encoding="utf-8")

    @staticmethod
    def make_id(process: str, model: str) -> str:
        return f"{process}__{model}"

    def upsert(self, process: str, model: str, regions: list[dict],
               ref_image_id: str | None = None,
               adjust: dict | None = None) -> dict:
        tid = self.make_id(process, model)
        now = datetime.now(timezone.utc).isoformat()
        rec = self._data.get(tid, {"created_at": now})
        rec.update({
            "id": tid, "process": process, "model": model,
            "regions": regions, "ref_image_id": ref_image_id,
            "adjust": adjust or rec.get("adjust", {"dx": 0, "dy": 0, "scale": 1.0}),
            "updated_at": now,
        })
        self._data[tid] = rec
        self._flush()
        return rec

    def set_adjust(self, tid: str, dx: float, dy: float, scale: float) -> dict:
        rec = self._data[tid]
        rec["adjust"] = {"dx": dx, "dy": dy, "scale": scale}
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._flush()
        return rec

    def get(self, tid: str) -> dict | None:
        return self._data.get(tid)

    def delete(self, tid: str) -> bool:
        if tid in self._data:
            del self._data[tid]
            self._flush()
            return True
        return False

    def list(self, process: str | None = None) -> list[dict]:
        out = [r for r in self._data.values()
               if process is None or r["process"] == process]
        return sorted(out, key=lambda r: (r["process"], r["model"]))
