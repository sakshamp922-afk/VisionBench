"""Where models and caches live. Override with the VISIONBENCH_HOME environment variable."""
from __future__ import annotations

import os
from pathlib import Path


def home_dir() -> Path:
    root = os.environ.get("VISIONBENCH_HOME")
    path = Path(root).expanduser() if root else Path.home() / ".visionbench"
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    path = home_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def web_dir() -> Path:
    return Path(__file__).resolve().parent / "web"
