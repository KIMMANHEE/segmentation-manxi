"""학습 잡 관리 (기획서 TRN-16).

UI에서 데이터셋+config로 학습 잡을 제출하면 백그라운드 스레드에서 공통 Trainer로
학습하고, 진행률·손실·지표를 라이브로 노출한다. 완료 시 체크포인트를 저장하고
모델 레지스트리에 등록한다. 취소를 지원한다.

이 개발/데모용 매니저는 인프로세스 스레드로 구동한다. 운영에서는 Celery/RQ 등
분산 작업 큐로 교체하는 확장점이며 API는 동일하게 유지한다.
"""
from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


@dataclass
class TrainJob:
    job_id: str
    dataset_id: str
    dataset_version: int
    model_name: str
    max_iters: int
    status: str = "pending"        # pending | running | completed | failed | cancelled
    iteration: int = 0
    metrics: list[dict] = field(default_factory=list)  # [{iteration, loss, ...}]
    message: str = ""
    ckpt_path: str | None = None
    model_version_id: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: str | None = None

    def summary(self) -> dict:
        d = {k: v for k, v in vars(self).items() if k != "metrics"}
        d["progress"] = (self.iteration / self.max_iters) if self.max_iters else 0.0
        d["last_metric"] = self.metrics[-1] if self.metrics else None
        return d


class TrainingJobManager:
    """학습 잡 등록/실행/취소/조회. 단일 GPU 가정으로 순차 실행(동시 1개)."""

    def __init__(self, run_root: str | Path, registry, on_complete: Callable | None = None):
        self.run_root = Path(run_root)
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.registry = registry
        self.on_complete = on_complete
        self._jobs: dict[str, TrainJob] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._active: str | None = None

    def list_jobs(self) -> list[dict]:
        return [j.summary() for j in sorted(self._jobs.values(),
                                            key=lambda j: j.created_at, reverse=True)]

    def get(self, job_id: str) -> TrainJob | None:
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        ev = self._cancel.get(job_id)
        if ev and self._jobs[job_id].status in ("pending", "running"):
            ev.set()
            return True
        return False

    def submit(self, *, dataset_id: str, dataset_version: int,
               build_batch_fn: Callable, model_factory: Callable,
               train_cfg: dict, eval_fn: Callable | None = None,
               model_name: str = "unet_slim_d8") -> TrainJob:
        """학습 잡 제출. build_batch_fn/model_factory는 잡 스레드에서 호출된다.

        build_batch_fn() -> (batch_fn, class_weights|None)
        model_factory() -> BaseSegModel
        """
        if self._active is not None:
            raise RuntimeError(f"이미 실행 중인 학습 잡이 있습니다: {self._active} "
                               "(단일 GPU 순차 실행)")
        job_id = f"job_{int(time.time())}_{len(self._jobs)}"
        job = TrainJob(job_id=job_id, dataset_id=dataset_id,
                       dataset_version=dataset_version, model_name=model_name,
                       max_iters=int(train_cfg.get("train", {}).get("max_iters", 1000)))
        self._jobs[job_id] = job
        self._cancel[job_id] = threading.Event()
        t = threading.Thread(target=self._run, args=(
            job, build_batch_fn, model_factory, train_cfg, eval_fn), daemon=True)
        t.start()
        return job

    def _run(self, job: TrainJob, build_batch_fn, model_factory, train_cfg, eval_fn):
        from cellseg.training import Trainer, ExperimentTracker
        cancel = self._cancel[job.job_id]
        self._active = job.job_id
        job.status = "running"
        try:
            batch_fn, class_weights = build_batch_fn()
            model = model_factory()
            work_dir = self.run_root / job.job_id
            tracker = ExperimentTracker(self.run_root / "experiments", job.job_id)
            tracker.log_config(dict(train_cfg),
                               dataset_version=f"{job.dataset_id}:v{job.dataset_version}")

            trainer = Trainer(model, train_cfg, batch_fn, eval_fn=eval_fn,
                              tracker=tracker, work_dir=work_dir,
                              class_weights=class_weights)

            # Trainer 루프를 감싸 진행률/취소를 반영: eval_interval마다 콜백
            orig_eval = trainer._evaluate

            def _hook():
                job.iteration = trainer.state.iteration
                metrics = orig_eval()
                loss = (trainer.state.history[-1]["loss"]
                        if trainer.state.history else None)
                rec = {"iteration": trainer.state.iteration, "loss": loss, **metrics}
                job.metrics.append(rec)
                if cancel.is_set():
                    trainer.max_iters = trainer.state.iteration  # 즉시 종료 유도
                return metrics

            trainer._evaluate = _hook
            trainer.train()

            if cancel.is_set():
                job.status = "cancelled"
                job.message = "사용자 취소"
            else:
                job.iteration = trainer.state.iteration
                job.ckpt_path = str(work_dir / "ckpt_best.pt")
                job.status = "completed"
                # 모델 레지스트리 등록 (draft)
                mv_id = f"mv_{job.job_id}"
                final = job.metrics[-1] if job.metrics else {}
                self.registry.register(
                    mv_id, model_name=job.model_name,
                    experiment_id=job.job_id, ckpt_path=job.ckpt_path,
                    metrics={k: v for k, v in final.items()
                             if isinstance(v, (int, float)) and v is not None})
                job.model_version_id = mv_id
                tracker.finish({k: v for k, v in final.items()
                                if isinstance(v, (int, float)) and v is not None})
                if self.on_complete:
                    self.on_complete(job)
        except Exception:
            job.status = "failed"
            job.message = traceback.format_exc()
        finally:
            job.finished_at = datetime.now(timezone.utc).isoformat()
            self._active = None
