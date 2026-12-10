"""Optional Gemini scene analysis (port of the original Express route). Off unless GEMINI_API_KEY is set.

The frame is sent to Google only when the user presses a Battle button. The API key stays on the server.
Status: ported from the original project, which could not confirm a working key/model. Set GEMINI_MODEL to a
vision-capable model your key can use, and treat results as unverified until you have tested them.
"""
from __future__ import annotations

import base64
import json
import os
import time
from collections import defaultdict, deque

import requests

DEFAULT_MODEL = "gemini-4-hydrogen"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
_hits: dict[str, deque] = defaultdict(deque)

SCHEMA = {
    "type": "object",
    "properties": {
        "scene_summary": {"type": "string", "description": "One concise sentence about visible scene contents."},
        "boxes": {"type": "array", "items": {"type": "object", "properties": {
            "label": {"type": "string"}, "query_match": {"type": "string"},
            "box_2d": {"type": "array", "items": {"type": "integer"},
                       "description": "[ymin, xmin, ymax, xmax] normalized to 0-1000"},
            "visual_evidence": {"type": "string"}},
            "required": ["label", "query_match", "box_2d", "visual_evidence"]}},
    },
    "required": ["scene_summary", "boxes"],
}


def configured() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def model_name() -> str:
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def allow(client: str, limit: int = 8, window: float = 60.0) -> bool:
    now = time.time()
    q = _hits[client]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True


def _clean(value: object, targets: list[str]) -> dict | None:
    if not isinstance(value, dict) or not isinstance(value.get("scene_summary"), str) or not isinstance(value.get("boxes"), list):
        return None
    boxes = []
    for entry in value["boxes"][:40]:
        if not isinstance(entry, dict) or not isinstance(entry.get("box_2d"), list) or len(entry["box_2d"]) != 4:
            continue
        try:
            b = [round(float(x)) for x in entry["box_2d"]]
        except (TypeError, ValueError):
            continue
        if any(x < 0 or x > 1000 for x in b) or b[2] <= b[0] or b[3] <= b[1]:
            continue
        label = str(entry.get("label", "")).strip()[:90]
        if not label:
            continue
        boxes.append({"label": label, "query_match": str(entry.get("query_match", "all visible objects"))[:90],
                      "box_2d": b, "visual_evidence": str(entry.get("visual_evidence", ""))[:260]})
    return {"scene_summary": value["scene_summary"].strip()[:320], "boxes": boxes}


def analyze(jpeg_bytes: bytes, targets: list[str]) -> tuple[dict | None, str | None, int]:
    """Returns (analysis, error_message, http_status)."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return None, "Gemini is not configured. Set the GEMINI_API_KEY environment variable and restart.", 503
    if targets:
        prompt = (f"Inspect this image for the following user-described objects: {json.dumps(targets)}. Return boxes only for "
                  "instances clearly visible in the pixels. If a target is absent, omit it; do not invent a match. Use "
                  "box_2d=[ymin,xmin,ymax,xmax], each coordinate normalized to 0-1000. Give a concise scene_summary and "
                  "visual_evidence. These are visual-model estimates, not calibrated confidence values.")
    else:
        prompt = ("Inspect the full image and inventory every distinct, clearly visible object instance you can confidently "
                  "identify. Use specific labels. Do not infer hidden objects. Use box_2d=[ymin,xmin,ymax,xmax], each "
                  "coordinate normalized to 0-1000. Give a concise scene_summary and brief visual_evidence per object. "
                  "These are visual-model estimates, not calibrated confidence values.")
    body = {
        "model": model_name(),
        "input": [{"type": "text", "text": prompt},
                  {"type": "image", "data": base64.b64encode(jpeg_bytes).decode(), "mime_type": "image/jpeg"}],
        "generation_config": {"thinking_level": "low", "max_output_tokens": 1200},
        "response_format": {"type": "text", "mime_type": "application/json", "schema": SCHEMA},
        "store": False,
    }
    try:
        r = requests.post(ENDPOINT, json=body, headers={"x-goog-api-key": key}, timeout=45)
    except requests.Timeout:
        return None, "Gemini took too long to respond. Try a smaller image.", 504
    except requests.RequestException:
        return None, "Could not reach Gemini. Check the connection and try again.", 502
    if not r.ok:
        if r.status_code == 429:
            return None, "Gemini rate limit reached. Try again later.", 502
        if r.status_code in (401, 403):
            return None, "Google denied Gemini access. Verify the API key, Gemini API permission, model name (GEMINI_MODEL) and billing/quota.", 502
        return None, "Gemini image analysis failed. Check the API key and model access.", 502
    try:
        payload = r.json()
        step = next(s for s in payload["steps"] if s.get("type") == "model_output")
        text = "".join(p["text"] for p in step["content"] if p.get("type") == "text")
        analysis = _clean(json.loads(text), targets)
    except Exception:
        analysis = None
    if analysis is None:
        return None, "Gemini returned no usable structured analysis.", 502
    return analysis, None, 200
