"""Cola de trabajos en segundo plano con progreso real, cancelación y reintento."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .errors import EngineError


class Job:
    def __init__(self, kind: str, params: dict):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.params = params
        self.state = "queued"  # queued | running | done | error | cancelled
        self.stage = "queued"
        self.progress = 0.0
        self.message = "En cola"
        self.result: Any = None
        self.error: dict | None = None
        self.created = time.time()
        self.finished: float | None = None
        self._cancel = threading.Event()

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def to_json(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "state": self.state, "stage": self.stage,
            "progress": round(self.progress, 3), "message": self.message, "error": self.error,
            "result": self.result if self.state == "done" else None, "params": self.params,
        }


STAGE_WEIGHTS = {"download": (0.0, 0.3), "decode": (0.0, 0.08), "separate": (0.08, 0.4),
                 "transcribe": (0.4, 0.85), "analyze": (0.85, 0.98), "project": (0.98, 1.0),
                 "render": (0.0, 1.0), "cache": (0.0, 1.0), "done": (1.0, 1.0),
                 "vision": (0.0, 0.95), "fingering": (0.95, 1.0), "raw": (0.0, 1.0)}


def scaled(progress, lo: float, hi: float):
    """Progreso de una etapa dentro de un trabajo compuesto: reparte [lo, hi] del total."""
    def cb(stage: str, frac: float, msg: str) -> None:
        a, b = STAGE_WEIGHTS.get(stage, (0.0, 1.0))
        total = a + (b - a) * frac if stage != "cache" else frac
        progress("raw", lo + (hi - lo) * total, msg)
    return cb


class JobManager:
    def __init__(self, workers: int = 1):
        self.jobs: dict[str, Job] = {}
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job")
        self.lock = threading.Lock()

    def submit(self, kind: str, params: dict, fn: Callable[[Job, Callable[[str, float, str], None]], Any]) -> Job:
        job = Job(kind, params)
        with self.lock:
            self.jobs[job.id] = job

        def progress(stage: str, frac: float, msg: str) -> None:
            lo, hi = STAGE_WEIGHTS.get(stage, (0.0, 1.0))
            job.stage = stage
            job.progress = max(job.progress, lo + (hi - lo) * frac) if stage != "cache" else frac
            job.message = msg

        def run() -> None:
            if job.cancelled():
                job.state = "cancelled"
                return
            job.state = "running"
            try:
                job.result = fn(job, progress)
                job.state = "done"
                job.progress = 1.0
                job.message = "Completado"
            except EngineError as exc:
                job.state = "cancelled" if exc.code == "cancelled" else "error"
                job.error = exc.to_json()
                job.message = exc.message
            except Exception as exc:  # pragma: no cover - errores inesperados
                job.state = "error"
                job.error = {"code": "internal", "message": "Error interno del motor.",
                             "detail": "".join(traceback.format_exception_only(type(exc), exc))[-500:]}
                job.message = job.error["message"]
                traceback.print_exc()
            finally:
                job.finished = time.time()

        self.pool.submit(run)
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        job = self.jobs.get(job_id)
        if job and job.state in ("queued", "running"):
            job._cancel.set()
            if job.state == "queued":
                job.state = "cancelled"
                job.message = "Cancelado"
        return job
