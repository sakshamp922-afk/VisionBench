"""Process-wide state: the currently loaded detector."""
from __future__ import annotations

import threading

from .engine import Detector, load_detector
from .models import BY_ID

_lock = threading.RLock()
_current: Detector | None = None


def current() -> Detector | None:
    return _current


def set_current(detector: Detector) -> None:
    global _current
    with _lock:
        _current = detector


def load(model_id: str, **kwargs) -> Detector:
    spec = BY_ID[model_id]
    detector = load_detector(spec, **kwargs)
    set_current(detector)
    return detector
