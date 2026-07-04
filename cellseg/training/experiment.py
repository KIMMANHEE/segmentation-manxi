"""경량 실험 추적 (기획서 MDL-03, TRN-18).

실험 ID마다 {config 전문, git hash, 데이터셋 버전, 환경, 지표 시계열, 최종 지표,
아티팩트 경로}를 JSON으로 기록한다. MLflow 대체 가능한 자체 구현.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
            text=True).strip()
    except Exception:
        return "unknown"


def _environment_snapshot() -> dict:
    import numpy
    import torch
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


class ExperimentTracker:
    def __init__(self, root: str | Path, experiment_id: str):
        self.dir = Path(root) / experiment_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.experiment_id = experiment_id
        self._metrics_file = self.dir / "metrics.jsonl"
        self._record = {
            "experiment_id": experiment_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "git_hash": _git_hash(),
            "environment": _environment_snapshot(),
            "status": "running",
        }
        self._flush()

    def _flush(self) -> None:
        (self.dir / "experiment.json").write_text(
            json.dumps(self._record, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")

    def log_config(self, cfg: dict, dataset_version: str | None = None) -> None:
        self._record["config"] = {k: v for k, v in cfg.items() if k != "_meta"}
        self._record["dataset_version"] = dataset_version
        self._flush()

    def log_metrics(self, step: int, metrics: dict) -> None:
        with self._metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **metrics}, default=float) + "\n")

    def log_artifact(self, name: str, path: str | Path) -> None:
        self._record.setdefault("artifacts", {})[name] = str(path)
        self._flush()

    def finish(self, final_metrics: dict | None = None, status: str = "completed") -> None:
        self._record["status"] = status
        self._record["finished_at"] = datetime.now(timezone.utc).isoformat()
        if final_metrics:
            self._record["final_metrics"] = final_metrics
        self._flush()

    def history(self) -> list[dict]:
        if not self._metrics_file.exists():
            return []
        return [json.loads(line) for line in
                self._metrics_file.read_text(encoding="utf-8").splitlines() if line]

    @staticmethod
    def list_experiments(root: str | Path) -> list[dict]:
        """실험 목록 테이블용 요약 (MDL-03)."""
        out = []
        root = Path(root)
        if not root.exists():
            return out
        for d in sorted(root.iterdir()):
            f = d / "experiment.json"
            if f.exists():
                rec = json.loads(f.read_text(encoding="utf-8"))
                out.append({
                    "experiment_id": rec.get("experiment_id"),
                    "status": rec.get("status"),
                    "created_at": rec.get("created_at"),
                    "final_metrics": rec.get("final_metrics"),
                })
        return out
