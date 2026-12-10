"""Tiny in-process job runner so long tasks (downloads, autotune) can report progress to the website."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from typing import Callable

_jobs: dict[str, "Job"] = {}
_lock = threading.Lock()


class Job:
    def __init__(self, kind: str):
        self.id = uuid.uuid4().hex[:10]
        self.kind = kind
        self.status = "running"
        self.events: list[dict] = []
        self.result: dict | None = None
        self.error: str | None = None
        self.started = time.time()
        self.finished: float | None = None

    def emit(self, stage: str, message: str, **data) -> None:
        self.events.append({"t": round(time.time() - self.started, 2), "stage": stage, "message": message, **data})
        del self.events[:-400]  # keep memory bounded

    def snapshot(self, since: int = 0) -> dict:
        return {"id": self.id, "kind": self.kind, "status": self.status, "error": self.error, "result": self.result,
                "events": self.events[since:], "next": len(self.events)}


def start(kind: str, fn: Callable[[Job], dict]) -> Job:
    job = Job(kind)
    with _lock:
        _jobs[job.id] = job
        for old in [j for j in _jobs.values() if j.finished and time.time() - j.finished > 3600]:
            _jobs.pop(old.id, None)

    def runner():
        try:
            job.result = fn(job)
            job.status = "done"
        except Exception as exc:
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = "error"
            job.emit("error", job.error, trace=traceback.format_exc()[-800:])
        finally:
            job.finished = time.time()

    threading.Thread(target=runner, daemon=True, name=f"job-{job.id}").start()
    return job


def get(job_id: str) -> Job | None:
    return _jobs.get(job_id)


def running(kind: str) -> Job | None:
    return next((j for j in _jobs.values() if j.kind == kind and j.status == "running"), None)


def latest(kind: str) -> Job | None:
    items = [j for j in _jobs.values() if j.kind == kind]
    return max(items, key=lambda j: j.started) if items else None
