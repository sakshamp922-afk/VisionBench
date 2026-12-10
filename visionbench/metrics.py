from __future__ import annotations

import math
from typing import Iterable


def summarize(values: Iterable[float]) -> dict | None:
    """Timing summary (ms). Same definition of P95 as the original TypeScript app."""
    data = sorted(float(v) for v in values)
    if not data:
        return None
    n = len(data)
    total = sum(data)
    mean = total / n
    median = data[n // 2] if n % 2 else (data[n // 2 - 1] + data[n // 2]) / 2
    p95 = data[min(n - 1, math.ceil(0.95 * n) - 1)]
    return {
        "count": n,
        "mean": mean,
        "median": median,
        "p95": p95,
        "fps": 1000.0 / mean if mean > 0 else None,
        "min": data[0],
        "max": data[-1],
    }


def box_iou(a: list[float], b: list[float]) -> float:
    """IoU for two [x, y, w, h] boxes."""
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0
