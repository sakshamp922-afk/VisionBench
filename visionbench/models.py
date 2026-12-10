"""The model ladder (smallest to largest) and on-demand downloads.

Models are the official YOLOX ONNX exports from the YOLOX authors (Apache-2.0), downloaded the first time
they are needed into ~/.visionbench/models. They run through ONNX Runtime, so one code path covers CPU,
NVIDIA CUDA, DirectML (any Windows GPU), Apple CoreML and Intel OpenVINO.

Parameter counts, GFLOPs and COCO val2017 mAP are the figures *published by the YOLOX authors*; they are
not measured by this app. Latency numbers shown in the UI are measured on the user's own machine.
"""
from __future__ import annotations

import os
import threading
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .paths import models_dir

BASE_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    params_m: float          # published parameters, millions
    gflops: float            # published GFLOPs at native input
    coco_map: float          # published COCO val2017 mAP 0.5:0.95
    input_size: int          # square native input
    size_bytes: int          # exact file size of the release asset

    @property
    def filename(self) -> str:
        return f"yolox_{self.id}.onnx"

    @property
    def url(self) -> str:
        return BASE_URL + self.filename

    @property
    def size_mb(self) -> float:
        return self.size_bytes / 2**20

    def est_memory_mb(self) -> float:
        """Rough working-set estimate (weights + activations + runtime). A planning number, not a measurement."""
        return self.size_mb * 2.2 + 350 + (self.input_size / 640) ** 2 * 250


LADDER: list[ModelSpec] = [
    ModelSpec("nano", "YOLOX-Nano", 0.91, 1.08, 25.8, 416, 3_659_407),
    ModelSpec("tiny", "YOLOX-Tiny", 5.06, 6.45, 32.8, 416, 20_219_662),
    ModelSpec("s", "YOLOX-S", 9.0, 26.8, 40.5, 640, 35_858_002),
    ModelSpec("m", "YOLOX-M", 25.3, 73.8, 46.9, 640, 101_259_744),
    ModelSpec("l", "YOLOX-L", 54.2, 155.6, 49.7, 640, 216_746_733),
    ModelSpec("x", "YOLOX-X", 99.1, 281.9, 51.1, 640, 396_142_663),
]
BY_ID = {m.id: m for m in LADDER}

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def model_path(spec: ModelSpec) -> Path:
    return models_dir() / spec.filename


def is_downloaded(spec: ModelSpec) -> bool:
    path = model_path(spec)
    return path.exists() and path.stat().st_size == spec.size_bytes


_download_lock = threading.Lock()


def download(spec: ModelSpec, progress: Callable[[int, int], None] | None = None) -> Path:
    """Download (once) with an atomic rename, so a killed download never leaves a half-written model."""
    target = model_path(spec)
    with _download_lock:
        if is_downloaded(spec):
            return target
        tmp = target.with_suffix(".part")
        request = urllib.request.Request(spec.url, headers={"User-Agent": "visionbench/2.0"})
        done = 0
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
            total = int(response.headers.get("Content-Length") or spec.size_bytes)
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        if tmp.stat().st_size != spec.size_bytes:
            tmp.unlink(missing_ok=True)
            raise IOError(f"{spec.filename}: downloaded size does not match the expected {spec.size_bytes} bytes")
        os.replace(tmp, target)
        return target


def describe() -> list[dict]:
    rows = []
    for spec in LADDER:
        row = asdict(spec)
        row.update(size_mb=round(spec.size_mb, 1), est_memory_mb=round(spec.est_memory_mb()),
                   downloaded=is_downloaded(spec), url=spec.url)
        rows.append(row)
    return rows
