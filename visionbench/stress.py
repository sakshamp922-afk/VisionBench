"""Reproducible pixel perturbations (all deterministic; noise uses seed 42). Operates on BGR uint8 images."""
from __future__ import annotations

import cv2
import numpy as np

KINDS = [
    {"id": "low-light", "label": "Low light", "note": "Multiplies the frame by a dark gray level."},
    {"id": "gaussian-blur", "label": "Gaussian blur", "note": "Gaussian blur whose radius scales with intensity and image size."},
    {"id": "motion-blur", "label": "Motion blur", "note": "Diagonal linear blur kernel, as from camera shake."},
    {"id": "noise", "label": "Sensor noise", "note": "Adds deterministic luminance noise (seed 42)."},
    {"id": "brightness", "label": "Brightness shift", "note": "Reduces brightness with the selected intensity."},
    {"id": "contrast", "label": "Low contrast", "note": "Compresses contrast around mid-gray."},
    {"id": "occlusion", "label": "Partial occlusion", "note": "Covers a deterministic center patch."},
    {"id": "resolution", "label": "Reduced resolution", "note": "Downsamples, then nearest-neighbor upscales."},
    {"id": "jpeg", "label": "JPEG artifacts", "note": "Re-encodes with intensity-scaled JPEG quality."},
    {"id": "fog", "label": "Simulated fog", "note": "Adds a soft diagonal white haze."},
    {"id": "scale", "label": "Object scale-down", "note": "Shrinks the scene onto a gray canvas so objects appear smaller."},
]
KIND_IDS = {k["id"] for k in KINDS}


def apply(img: np.ndarray, kind: str, intensity: float = 1.0) -> np.ndarray:
    if kind not in KIND_IDS:
        raise ValueError(f"unknown stress test {kind!r}")
    s = float(max(0.5, min(1.5, intensity)))
    h, w = img.shape[:2]
    res = max(1.0, max(h, w) / 640.0)
    f = img.astype(np.float32)

    if kind == "low-light":
        shade = round(88 / s)
        return np.clip(f * (shade / 255.0), 0, 255).astype(np.uint8)
    if kind == "gaussian-blur":
        return cv2.GaussianBlur(img, (0, 0), 2.5 * s * res)
    if kind == "motion-blur":
        n = max(3, int(round(15 * s * res)) | 1)
        k = np.eye(n, dtype=np.float32) / n
        return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)
    if kind == "noise":
        rng = np.random.default_rng(42)
        noise = (rng.random((h, w, 1), dtype=np.float32) - 0.5) * 48 * s
        return np.clip(f + noise, 0, 255).astype(np.uint8)
    if kind == "brightness":
        return np.clip(f * (1 - 0.35 * s), 0, 255).astype(np.uint8)
    if kind == "contrast":
        return np.clip((f - 127.5) * (1 - 0.45 * s) + 127.5, 0, 255).astype(np.uint8)
    if kind == "occlusion":
        out = img.copy()
        pw, ph = min(0.3, 0.12 + 0.06 * s), min(0.42, 0.18 + 0.10 * s)
        x0, x1 = int(w * (0.5 - pw / 2)), int(w * (0.5 + pw / 2))
        y0, y1 = int(h * (0.5 - ph / 2)), int(h * (0.5 + ph / 2))
        out[y0:y1, x0:x1] = (28, 19, 14)
        return out
    if kind == "resolution":
        scale = max(0.08, 0.36 / s)
        small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if kind == "jpeg":
        quality = int(round(max(0.08, min(0.65, 0.42 - 0.24 * s)) * 100))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img
    if kind == "fog":
        alpha = min(0.82, 0.30 + 0.18 * s)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = (xx / max(w - 1, 1) + yy / max(h - 1, 1)) / 2  # 0..1 along the diagonal
        a = np.where(t < 0.5, alpha * (0.72 + (1 - 0.72) * (t / 0.5)), alpha * (1 - (1 - 0.63) * ((t - 0.5) / 0.5)))[..., None]
        haze = np.array([238, 231, 220], np.float32)  # BGR
        return np.clip(f * (1 - a) + haze * a, 0, 255).astype(np.uint8)
    if kind == "scale":
        factor = max(0.25, 0.6 / s)
        nw, nh = max(1, round(w * factor)), max(1, round(h * factor))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full_like(img, 114)
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = small
        return canvas
    return img
