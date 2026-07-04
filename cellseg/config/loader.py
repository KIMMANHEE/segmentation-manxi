"""3계층 상속 YAML config 로더 (기획서 5.4).

시스템 기본값 → 프로젝트(제품) 프리셋 → 실험 config 순으로 deep-merge 하며,
`inherit` 키로 부모 config 를 참조한다. 유효성 검사와 diff 뷰를 제공한다.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from cellseg import CONFIG_ROOT


class ConfigError(ValueError):
    pass


class Config(dict):
    """dict 기반 config. 점 표기 접근(`cfg.get_path("optim.lr")`)을 지원한다."""

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def set_path(self, dotted: str, value: Any) -> None:
        keys = dotted.split(".")
        node: dict = self
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve_inherit_path(inherit: str, current_file: Path, config_root: Path) -> Path:
    candidates = [
        current_file.parent / inherit,
        config_root / inherit,
    ]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    raise ConfigError(f"inherit 대상 config를 찾을 수 없습니다: {inherit} (기준: {current_file})")


def load_config(path: str | Path, config_root: str | Path | None = None) -> Config:
    """`inherit` 체인을 따라 3계층 상속을 해석한 최종 config를 반환한다."""
    config_root = Path(config_root) if config_root else CONFIG_ROOT
    path = Path(path)
    if not path.exists():
        alt = config_root / path
        if alt.exists():
            path = alt
        else:
            raise ConfigError(f"config 파일이 없습니다: {path}")
    path = path.resolve()

    chain: list[tuple[Path, dict]] = []
    seen: set[Path] = set()
    current: Path | None = path
    while current is not None:
        if current in seen:
            raise ConfigError(f"inherit 순환 참조: {current}")
        seen.add(current)
        raw = yaml.safe_load(current.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"config 최상위는 매핑이어야 합니다: {current}")
        inherit = raw.pop("inherit", None)
        chain.append((current, raw))
        current = _resolve_inherit_path(inherit, chain[-1][0], config_root) if inherit else None

    merged: dict = {}
    for _, layer in reversed(chain):  # 최상위 부모부터 적용
        merged = _deep_merge(merged, layer)

    cfg = Config(merged)
    cfg["_meta"] = {"source": str(path), "chain": [str(p) for p, _ in reversed(chain)]}
    validate_config(cfg)
    return cfg


# (경로, 타입, 최소, 최대) — 범위/타입 유효성 검사기 (5.4)
_VALIDATION_RULES: list[tuple[str, type, float | None, float | None]] = [
    ("optim.lr", float, 1e-6, 1e-1),
    ("train.batch_size", int, 1, 1024),
    ("train.max_iters", int, 1, None),
    ("input.crop_size", int, 64, 4096),
    ("loss.ohem_topk", float, 0.0, 1.0),
    ("sampler.defect_crop_ratio", float, 0.0, 1.0),
    ("synth.copy_paste_prob", float, 0.0, 1.0),
    ("stage2.tile_overlap", int, 0, 512),
    ("eval.instance_match_iou", float, 0.0, 1.0),
]


def validate_config(cfg: Config) -> None:
    errors: list[str] = []
    for dotted, typ, lo, hi in _VALIDATION_RULES:
        value = cfg.get_path(dotted)
        if value is None:
            continue
        if typ is float and isinstance(value, int):
            value = float(value)
        if not isinstance(value, typ):
            errors.append(f"{dotted}: {typ.__name__} 타입이어야 함 (현재 {type(value).__name__})")
            continue
        if lo is not None and value < lo:
            errors.append(f"{dotted}: {value} < 최소 {lo}")
        if hi is not None and value > hi:
            errors.append(f"{dotted}: {value} > 최대 {hi}")
    # 의존성 검사: 타일 overlap은 타일 크기의 절반 미만이어야 스티칭 가능
    tile, overlap = cfg.get_path("stage2.tile_size"), cfg.get_path("stage2.tile_overlap")
    if tile and overlap and overlap >= tile // 2:
        errors.append(f"stage2.tile_overlap({overlap})은 tile_size({tile})의 절반 미만이어야 함")
    if errors:
        raise ConfigError("config 유효성 검사 실패:\n  " + "\n  ".join(errors))


def config_diff(a: dict, b: dict, prefix: str = "") -> dict[str, tuple[Any, Any]]:
    """두 config의 차이를 {경로: (a값, b값)}로 반환 — 실험 간 diff 뷰 (5.4)."""
    diffs: dict[str, tuple[Any, Any]] = {}
    keys = set(a) | set(b)
    for key in sorted(keys):
        if key == "_meta":
            continue
        path = f"{prefix}.{key}" if prefix else key
        va, vb = a.get(key), b.get(key)
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.update(config_diff(va, vb, path))
        elif va != vb:
            diffs[path] = (va, vb)
    return diffs
