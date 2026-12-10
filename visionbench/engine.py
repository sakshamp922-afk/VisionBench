"""Detector: YOLOX through ONNX Runtime with per-stage timing and hardware-aware session options."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import hardware
from .models import COCO_CLASSES, BY_ID, ModelSpec, download, is_downloaded, model_path

STRIDES = (8, 16, 32)


def _grids(size: int) -> tuple[np.ndarray, np.ndarray]:
    grids, strides = [], []
    for s in STRIDES:
        n = size // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grid = np.stack((xv, yv), 2).reshape(-1, 2)
        grids.append(grid)
        strides.append(np.full((grid.shape[0], 1), s))
    return np.concatenate(grids, 0).astype(np.float32), np.concatenate(strides, 0).astype(np.float32)


_grid_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def preprocess(image_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Letterbox to size x size with value 114 (the YOLOX convention), BGR, 0-255 float32, NCHW."""
    h, w = image_bgr.shape[:2]
    ratio = min(size / h, size / w)
    nh, nw = max(1, int(h * ratio)), max(1, int(w * ratio))
    resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None].astype(np.float32))
    return blob, ratio


def nms(boxes_xyxy: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_thr: float) -> list[int]:
    """Class-aware greedy NMS (boxes of different classes never suppress each other)."""
    if len(boxes_xyxy) == 0:
        return []
    offset = class_ids[:, None].astype(np.float32) * 10000.0
    b = boxes_xyxy + offset
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        iw = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        ih = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = iw * ih
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def postprocess(raw: np.ndarray, size: int, ratio: float, orig_w: int, orig_h: int,
                conf: float, iou: float, max_det: int) -> list[dict]:
    out = raw[0].copy()
    if size not in _grid_cache:
        _grid_cache[size] = _grids(size)
    grid, stride = _grid_cache[size]
    out[:, :2] = (out[:, :2] + grid) * stride
    out[:, 2:4] = np.exp(out[:, 2:4]) * stride
    scores_all = out[:, 4:5] * out[:, 5:]
    class_ids = scores_all.argmax(1)
    scores = scores_all[np.arange(len(out)), class_ids]
    mask = scores > conf
    if not mask.any():
        return []
    out, scores, class_ids = out[mask], scores[mask], class_ids[mask]
    cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) / ratio
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, orig_w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, orig_h)
    keep = nms(xyxy, scores, class_ids, iou)[:max_det]
    result = []
    for i in keep:
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        cid = int(class_ids[i])
        result.append({"class": COCO_CLASSES[cid], "class_id": cid, "score": float(scores[i]),
                       "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return result


@dataclass
class Detector:
    spec: ModelSpec
    session: object
    providers_used: list[str]
    threads: int
    load_ms: float
    fallback_reason: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def input_name(self) -> str:
        return self.session.get_inputs()[0].name

    def run_blob(self, blob: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: blob})[0]

    def detect(self, image_bgr: np.ndarray, conf: float = 0.30, iou: float = 0.45, max_det: int = 300) -> dict:
        h, w = image_bgr.shape[:2]
        t0 = time.perf_counter()
        blob, ratio = preprocess(image_bgr, self.spec.input_size)
        t1 = time.perf_counter()
        raw = self.run_blob(blob)
        t2 = time.perf_counter()
        dets = postprocess(raw, self.spec.input_size, ratio, w, h, conf, iou, max_det)
        t3 = time.perf_counter()
        return {
            "detections": dets,
            "image": {"width": w, "height": h},
            "timing_ms": {"preprocess": (t1 - t0) * 1000, "inference": (t2 - t1) * 1000,
                          "postprocess": (t3 - t2) * 1000, "total": (t3 - t0) * 1000},
        }

    def info(self) -> dict:
        return {"model": self.spec.id, "label": self.spec.label, "params_m": self.spec.params_m,
                "input_size": self.spec.input_size, "providers": self.providers_used, "threads": self.threads,
                "load_ms": self.load_ms, "fallback_reason": self.fallback_reason}


def load_detector(spec: ModelSpec, hw: dict | None = None, providers: list[str] | None = None,
                  threads: int | None = None, progress=None) -> Detector:
    """Create a session using the best provider available (override with `providers`). Falls back to CPU if the
    accelerated session cannot be created or fails its first inference, and records why."""
    import onnxruntime as ort

    hw = hw or hardware.cached_sense()
    path = download(spec, progress) if not is_downloaded(spec) else model_path(spec)
    avail = hw["onnx_providers"]
    wanted = providers or [p for p, _ in hardware.PROVIDER_ORDER if p in avail and p != "CPUExecutionProvider"]
    wanted = [p for p in wanted if p in avail]
    threads = threads or hw["cpu"]["physical_cores"]

    def build(chain: list[str]):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        if "DmlExecutionProvider" in chain:  # DirectML requires these two settings
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return ort.InferenceSession(str(path), sess_options=opts, providers=chain)

    reason = None
    started = time.perf_counter()
    session = None
    if wanted:
        try:
            session = build(wanted + ["CPUExecutionProvider"])
            dummy = np.full((1, 3, spec.input_size, spec.input_size), 114, np.float32)
            session.run(None, {session.get_inputs()[0].name: dummy})
        except Exception as exc:  # GPU driver missing, unsupported op, out of memory...
            reason = f"{wanted[0]} failed ({type(exc).__name__}: {str(exc)[:160]}); using CPU"
            session = None
    if session is None:
        session = build(["CPUExecutionProvider"])
    return Detector(spec, session, list(session.get_providers()), threads, (time.perf_counter() - started) * 1000, reason)


def time_detector(detector: Detector, image_bgr: np.ndarray, runs: int = 12, warmup: int = 2) -> dict:
    """Controlled benchmark: one image, warm-up, then `runs` measured passes with a stage breakdown."""
    from .metrics import summarize

    for _ in range(warmup):
        detector.detect(image_bgr)
    totals, infs, pres, posts = [], [], [], []
    count = 0
    for _ in range(runs):
        r = detector.detect(image_bgr)
        t = r["timing_ms"]
        totals.append(t["total"]); infs.append(t["inference"]); pres.append(t["preprocess"]); posts.append(t["postprocess"])
        count = len(r["detections"])
    return {"total": summarize(totals), "inference": summarize(infs), "preprocess": summarize(pres),
            "postprocess": summarize(posts), "runs": runs, "warmup": warmup, "detections": count}
