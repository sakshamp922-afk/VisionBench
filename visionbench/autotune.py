"""Hardware-aware "Max Power" selection.

The autotuner never guesses blindly and never downloads the whole ladder:
  1. sense the hardware (cores, RAM, GPU, ONNX Runtime accelerators),
  2. drop models whose estimated working set does not fit the memory budget,
  3. measure a calibration model on *this* machine and predict every other model's latency from published GFLOPs,
  4. load the largest-parameter model predicted to meet the latency budget,
  5. verify it with real timings and step up or down (max 4 verifications) until the largest passing model is found.
"""
from __future__ import annotations

import statistics
import time
from typing import Callable

import numpy as np

from . import hardware, state
from .engine import Detector, load_detector, time_detector
from .jobs import Job
from .models import BY_ID, LADDER, ModelSpec, is_downloaded

MODES = {
    "realtime": {"label": "Realtime", "budget_ms": 40.0, "text": "about 25 FPS or better"},
    "balanced": {"label": "Balanced", "budget_ms": 100.0, "text": "about 10 FPS or better"},
    "max": {"label": "Max Power", "budget_ms": 250.0, "text": "the biggest model that still gives about 4 FPS"},
    "absolute": {"label": "Absolute Max", "budget_ms": None, "text": "the biggest model that fits in memory, speed ignored"},
}


def _test_image(w: int = 960, h: int = 640) -> np.ndarray:
    """Deterministic synthetic scene so benchmark timing does not depend on a user file."""
    rng = np.random.default_rng(7)
    img = np.zeros((h, w, 3), np.uint8)
    ys = np.linspace(40, 180, h, dtype=np.uint8)[:, None]
    img[:] = np.stack([ys, ys // 2 + 40, 200 - ys // 2], 2)
    img = np.clip(img.astype(np.int16) + rng.integers(-12, 12, img.shape), 0, 255).astype(np.uint8)
    import cv2
    for _ in range(14):
        x, y = int(rng.integers(0, w - 120)), int(rng.integers(0, h - 120))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(40, 160)), y + int(rng.integers(40, 160))), tuple(int(v) for v in rng.integers(30, 250, 3)), -1)
    return img


def measure_ms(detector: Detector, runs: int = 5, warmup: int = 3) -> float:
    img = _test_image()
    for _ in range(warmup):
        detector.detect(img)
    samples = [detector.detect(img)["timing_ms"]["total"] for _ in range(runs)]
    return statistics.median(samples)


def fits(spec: ModelSpec, hw: dict) -> bool:
    budget = hw.get("memory_budget_mb")
    return budget is None or spec.est_memory_mb() <= budget * 0.75


def run(job: Job, mode: str = "max", hw: dict | None = None,
        loader: Callable[..., Detector] = load_detector) -> dict:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose one of {', '.join(MODES)}")
    cfg = MODES[mode]
    hw = hw or hardware.sense()
    job.emit("sense", "Hardware sensed", hardware=hw)

    candidates = [m for m in LADDER if fits(m, hw)] or [LADDER[0]]
    job.emit("filter", f"{len(candidates)} of {len(LADDER)} models fit this machine's memory budget",
             models=[m.id for m in candidates], memory_budget_mb=hw.get("memory_budget_mb"))

    def progress_for(spec: ModelSpec):
        last = [0.0]

        def cb(done: int, total: int) -> None:
            if time.time() - last[0] > 0.4 or done >= total:
                last[0] = time.time()
                job.emit("download", f"Downloading {spec.label}", model=spec.id, done=done, total=total)
        return cb

    def load(spec: ModelSpec) -> Detector:
        job.emit("load", f"Loading {spec.label} ({spec.params_m} M parameters)", model=spec.id)
        return loader(spec, hw=hw, progress=progress_for(spec))

    steps: list[dict] = []

    # ---- Quick start: make detection usable within seconds, before the (slower) search for the biggest model
    if state.current() is None:
        quick = candidates[0]
        det0 = load(quick)
        state.set_current(det0)
        job.emit("ready", f"{quick.label} loaded for instant use; now searching for the biggest model this device can run", model=quick.id)

    def record(spec: ModelSpec, detector: Detector, ms: float, kind: str) -> None:
        steps.append({"model": spec.id, "params_m": spec.params_m, "latency_ms": round(ms, 2),
                      "fps": round(1000 / ms, 2), "kind": kind, "providers": detector.providers_used})
        job.emit("measure", f"{spec.label}: {ms:.1f} ms per frame ({1000 / ms:.1f} FPS)", model=spec.id,
                 latency_ms=ms, kind=kind)

    # ---- Absolute max: biggest model that fits memory
    if cfg["budget_ms"] is None:
        spec = candidates[-1]
        det = load(spec)
        ms = measure_ms(det, runs=3, warmup=1)
        record(spec, det, ms, "verify")
        state.set_current(det)
        return _report(mode, hw, spec, det, ms, steps, "Largest model that fits the memory budget; speed was not a constraint.")

    budget = cfg["budget_ms"]

    # ---- Calibrate with YOLOX-S when possible (large enough that fixed overhead does not dominate)
    calib = BY_ID["s"] if BY_ID["s"] in candidates else candidates[-1]
    cal_det = load(calib)
    cal_ms = measure_ms(cal_det)
    record(calib, cal_det, cal_ms, "calibrate")
    gflops_per_s = calib.gflops / (cal_ms / 1000)
    job.emit("predict", f"This machine sustains about {gflops_per_s:.0f} GFLOPs/s on the calibration model", gflops_per_s=gflops_per_s)

    def predicted(spec: ModelSpec, scale: float) -> float:
        return max(2.0, spec.gflops / gflops_per_s * 1000 * scale * 1.1)

    scale = 1.0
    # largest candidate predicted to fit the budget (else the smallest)
    idx = max([i for i, m in enumerate(candidates) if predicted(m, scale) <= budget] or [0])
    best: tuple[ModelSpec, Detector, float] | None = None
    tried: dict[str, float] = {calib.id: cal_ms}
    cache = {calib.id: cal_det}
    for _ in range(4):
        spec = candidates[idx]
        if spec.id in tried:
            ms, det = tried[spec.id], cache[spec.id]
        else:
            job.emit("predict", f"Predicted {predicted(spec, scale):.0f} ms for {spec.label}; verifying with a real run", model=spec.id)
            det = cache.get(spec.id) or load(spec)
            ms = measure_ms(det)
            tried[spec.id], cache[spec.id] = ms, det
            record(spec, det, ms, "verify")
            scale = max(0.25, min(4.0, ms / (spec.gflops / gflops_per_s * 1000)))
        if ms <= budget * 1.15:
            if best is None or spec.params_m > best[0].params_m:
                best = (spec, det, ms)
            nxt = idx + 1
            if nxt < len(candidates) and candidates[nxt].id not in tried and predicted(candidates[nxt], scale) <= budget:
                idx = nxt
                continue
            break
        if idx == 0:
            break
        idx -= 1
    if best is None:  # nothing met the budget: keep the smallest, honestly say so
        spec = candidates[0]
        det = cache.get(spec.id) or load(spec)
        ms = tried.get(spec.id) or measure_ms(det)
        if spec.id not in tried:
            record(spec, det, ms, "verify")
        best = (spec, det, ms)
        note = f"No model met the {budget:.0f} ms budget on this machine; using the smallest ({ms:.0f} ms)."
    else:
        note = f"Largest model verified within the {budget:.0f} ms budget ({cfg['text']}); bigger ones were predicted to exceed it."
    state.set_current(best[1])
    return _report(mode, hw, best[0], best[1], best[2], steps, note)


def _report(mode: str, hw: dict, spec: ModelSpec, det: Detector, ms: float, steps: list[dict], note: str) -> dict:
    return {
        "mode": mode, "mode_label": MODES[mode]["label"], "note": note,
        "chosen": {"model": spec.id, "label": spec.label, "params_m": spec.params_m, "gflops": spec.gflops,
                   "published_coco_map": spec.coco_map, "input_size": spec.input_size,
                   "latency_ms": round(ms, 2), "fps": round(1000 / ms, 2), **{k: v for k, v in det.info().items() if k in ("providers", "threads", "fallback_reason")}},
        "steps": steps, "hardware": hw,
    }
