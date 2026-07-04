"""모델 레지스트리 — 버전 상태머신 (기획서 MDL-06).

`draft → trained → validated(회귀통과) → staged(shadow) → production → archived`
각 전이에 승인자·사유를 기록하고, production은 라인당 정확히 1개를 보장한다.
원클릭 롤백(직전 production 즉시 복귀)을 지원한다.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path


class ModelVersionState(str, Enum):
    DRAFT = "draft"
    TRAINED = "trained"
    VALIDATED = "validated"
    STAGED = "staged"          # shadow 배포
    PRODUCTION = "production"
    ARCHIVED = "archived"


_ALLOWED_TRANSITIONS: dict[ModelVersionState, set[ModelVersionState]] = {
    ModelVersionState.DRAFT: {ModelVersionState.TRAINED, ModelVersionState.ARCHIVED},
    ModelVersionState.TRAINED: {ModelVersionState.VALIDATED, ModelVersionState.ARCHIVED},
    ModelVersionState.VALIDATED: {ModelVersionState.STAGED, ModelVersionState.PRODUCTION,
                                  ModelVersionState.ARCHIVED},
    ModelVersionState.STAGED: {ModelVersionState.PRODUCTION, ModelVersionState.VALIDATED,
                               ModelVersionState.ARCHIVED},
    ModelVersionState.PRODUCTION: {ModelVersionState.ARCHIVED},
    ModelVersionState.ARCHIVED: {ModelVersionState.PRODUCTION},  # 롤백 경로
}


class RegistryError(RuntimeError):
    pass


class ModelVersionRegistry:
    """JSON 파일 기반 영속 레지스트리. line별 production 유일성을 보장한다."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict = {"versions": {}, "history": []}
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self.path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False),
                             encoding="utf-8")

    # --- 등록/조회 ---
    def register(self, version_id: str, *, model_name: str, experiment_id: str | None = None,
                 ckpt_path: str | None = None, onnx_path: str | None = None,
                 line: str = "default", metrics: dict | None = None,
                 engine_meta: dict | None = None) -> dict:
        if version_id in self._data["versions"]:
            raise RegistryError(f"이미 등록된 버전: {version_id}")
        rec = {
            "version_id": version_id,
            "model_name": model_name,
            "experiment_id": experiment_id,
            "ckpt_path": ckpt_path,
            "onnx_path": onnx_path,
            "line": line,
            "state": ModelVersionState.DRAFT.value,
            "metrics": metrics or {},
            "engine_meta": engine_meta or {},
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._data["versions"][version_id] = rec
        self._save()
        return rec

    def get(self, version_id: str) -> dict:
        if version_id not in self._data["versions"]:
            raise RegistryError(f"미등록 버전: {version_id}")
        return self._data["versions"][version_id]

    def list_versions(self, line: str | None = None, state: str | None = None) -> list[dict]:
        out = list(self._data["versions"].values())
        if line:
            out = [v for v in out if v["line"] == line]
        if state:
            out = [v for v in out if v["state"] == state]
        return sorted(out, key=lambda v: v["created_at"])

    def production_version(self, line: str = "default") -> dict | None:
        prods = self.list_versions(line, ModelVersionState.PRODUCTION.value)
        return prods[0] if prods else None

    def staged_version(self, line: str = "default") -> dict | None:
        staged = self.list_versions(line, ModelVersionState.STAGED.value)
        return staged[0] if staged else None

    # --- 상태 전이 ---
    def transition(self, version_id: str, to_state: ModelVersionState | str,
                   *, approved_by: str, reason: str = "") -> dict:
        rec = self.get(version_id)
        cur = ModelVersionState(rec["state"])
        to_state = ModelVersionState(to_state)
        if to_state not in _ALLOWED_TRANSITIONS[cur]:
            raise RegistryError(f"허용되지 않는 전이: {cur.value} → {to_state.value}")

        if to_state == ModelVersionState.PRODUCTION:
            # production 유일성: 기존 production을 archived로
            existing = self.production_version(rec["line"])
            if existing and existing["version_id"] != version_id:
                existing["state"] = ModelVersionState.ARCHIVED.value
                self._log(existing["version_id"], ModelVersionState.PRODUCTION,
                          ModelVersionState.ARCHIVED, approved_by,
                          f"신규 production 승격({version_id})에 따른 자동 archive")
        if to_state == ModelVersionState.STAGED:
            existing = self.staged_version(rec["line"])
            if existing and existing["version_id"] != version_id:
                raise RegistryError(
                    f"shadow 슬롯은 1개입니다 (현재: {existing['version_id']}) (INF-11)")

        self._log(version_id, cur, to_state, approved_by, reason)
        rec["state"] = to_state.value
        if to_state == ModelVersionState.PRODUCTION:
            rec["promoted_at"] = datetime.now(timezone.utc).isoformat()
        self._save()
        return rec

    def rollback(self, line: str = "default", *, approved_by: str,
                 reason: str = "rollback") -> dict:
        """원클릭 롤백: 현 production → archived, 직전 production 복귀 (MDL-06)."""
        current = self.production_version(line)
        # promoted_at 기준 직전 production 이력 탐색
        candidates = [v for v in self.list_versions(line, ModelVersionState.ARCHIVED.value)
                      if v.get("promoted_at")
                      and (not current or v["version_id"] != current["version_id"])]
        if not candidates:
            raise RegistryError("롤백할 직전 production 버전이 없습니다")
        previous = max(candidates, key=lambda v: v["promoted_at"])
        if current:
            self.transition(current["version_id"], ModelVersionState.ARCHIVED,
                            approved_by=approved_by, reason=f"rollback: {reason}")
        return self.transition(previous["version_id"], ModelVersionState.PRODUCTION,
                               approved_by=approved_by, reason=f"rollback: {reason}")

    def _log(self, version_id: str, frm: ModelVersionState, to: ModelVersionState,
             approved_by: str, reason: str) -> None:
        self._data["history"].append({
            "version_id": version_id,
            "from": frm.value, "to": to.value,
            "approved_by": approved_by, "reason": reason,
            "at": datetime.now(timezone.utc).isoformat(),
        })

    def history(self, version_id: str | None = None) -> list[dict]:
        h = self._data["history"]
        return [e for e in h if e["version_id"] == version_id] if version_id else h

    def model_card(self, version_id: str) -> str:
        """모델 카드 자동 생성 (MDL-11)."""
        rec = self.get(version_id)
        hist = self.history(version_id)
        lines = [
            f"# Model Card — {version_id}",
            f"- 아키텍처: {rec['model_name']}",
            f"- 상태: {rec['state']}",
            f"- 실험: {rec.get('experiment_id')}",
            f"- 생성: {rec['created_at']}",
            "## 지표",
        ]
        for k, v in (rec.get("metrics") or {}).items():
            if isinstance(v, float):
                lines.append(f"- {k}: {v:.4f}")
            elif not isinstance(v, (dict, list)):
                lines.append(f"- {k}: {v}")
        lines.append("## 승인 이력")
        for e in hist:
            lines.append(f"- {e['at']}: {e['from']} → {e['to']} ({e['approved_by']}) {e['reason']}")
        return "\n".join(lines)
