"""Flask server: JSON API + the animated website. Binds to 127.0.0.1 by default."""
from __future__ import annotations

import base64
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from . import __version__, autotune, gemini, hardware, jobs, models, state, stress
from .engine import load_detector, time_detector
from .metrics import box_iou
from .paths import web_dir

MAX_SIDE = 8192


def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024

    def err(message: str, status: int = 400):
        return jsonify({"error": message}), status

    def read_image():
        file = request.files.get("image")
        raw = file.read() if file else request.get_data()
        if not raw:
            return None, err("Send an image as multipart field 'image' or as the raw request body.")
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None, err("That file could not be decoded as an image (use JPEG, PNG, WebP or BMP).")
        if max(img.shape[:2]) > MAX_SIDE:
            return None, err(f"Image is larger than {MAX_SIDE}px on a side.", 413)
        return img, None

    def require_detector():
        det = state.current()
        if det is None:
            return None, err("No model is loaded yet. Press Auto-tune (or load a model) first.", 409)
        return det, None

    def num(name: str, default: float, lo: float, hi: float) -> float:
        try:
            return max(lo, min(hi, float(request.values.get(name, default))))
        except ValueError:
            return default

    @app.after_request
    def no_cache(resp):
        if request.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    # ---------------------------------------------------------------- website
    @app.get("/")
    def index():
        return send_from_directory(web_dir(), "index.html")

    @app.get("/<path:name>")
    def static_files(name: str):
        return send_from_directory(web_dir(), name)

    # ---------------------------------------------------------------- info
    @app.get("/api/health")
    def health():
        det = state.current()
        return jsonify({"ok": True, "version": __version__, "model_loaded": det.info() if det else None,
                        "gemini": {"configured": gemini.configured(), "model": gemini.model_name()}})

    @app.get("/api/hardware")
    def hw():
        profile = hardware.sense(include_cameras=request.args.get("cameras") == "1")
        return jsonify(profile)

    @app.get("/api/models")
    def model_list():
        det = state.current()
        return jsonify({"models": models.describe(), "current": det.info() if det else None,
                        "modes": [{"id": k, "label": v["label"], "text": v["text"], "budget_ms": v["budget_ms"]} for k, v in autotune.MODES.items()]})

    # ---------------------------------------------------------------- model control
    @app.post("/api/load")
    def load_model():
        data = request.get_json(silent=True) or {}
        spec = models.BY_ID.get(data.get("model", ""))
        if spec is None:
            return err(f"Unknown model. Choose one of: {', '.join(models.BY_ID)}")
        if jobs.running("download") or jobs.running("autotune"):
            return err("Another download or auto-tune job is still running.", 409)

        def work(job: jobs.Job) -> dict:
            def cb(done, total):
                job.emit("download", f"Downloading {spec.label}", model=spec.id, done=done, total=total)
            job.emit("load", f"Loading {spec.label}", model=spec.id)
            det = load_detector(spec, progress=cb)
            state.set_current(det)
            job.emit("ready", f"{spec.label} ready", **det.info())
            return {"current": det.info()}
        return jsonify(jobs.start("download", work).snapshot()), 202

    @app.post("/api/autotune")
    def start_autotune():
        mode = (request.get_json(silent=True) or {}).get("mode", "max")
        if mode not in autotune.MODES:
            return err(f"Unknown mode. Choose one of: {', '.join(autotune.MODES)}")
        if jobs.running("download") or jobs.running("autotune"):
            return err("Another download or auto-tune job is still running.", 409)
        return jsonify(jobs.start("autotune", lambda job: autotune.run(job, mode)).snapshot()), 202

    @app.get("/api/jobs")
    def latest_job():
        job = jobs.latest(request.args.get("kind", "autotune"))
        return jsonify(job.snapshot(0) if job else {})

    @app.get("/api/jobs/<job_id>")
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            return err("Unknown job.", 404)
        return jsonify(job.snapshot(int(request.args.get("since", 0))))

    # ---------------------------------------------------------------- vision
    @app.post("/api/detect")
    def detect():
        det, e = require_detector()
        if e:
            return e
        img, e = read_image()
        if e:
            return e
        result = det.detect(img, conf=num("conf", 0.30, 0.01, 0.99), iou=num("iou", 0.45, 0.05, 0.95))
        result["model"] = det.info()
        return jsonify(result)

    @app.post("/api/benchmark")
    def benchmark():
        det, e = require_detector()
        if e:
            return e
        img, e = read_image()
        if e:
            return e
        runs = int(num("runs", 12, 3, 60))
        res = time_detector(det, img, runs=runs)
        res.update(model=det.info(), hardware=hardware.cached_sense(), image={"width": img.shape[1], "height": img.shape[0]},
                   measured_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        return jsonify(res)

    @app.get("/api/stress/kinds")
    def stress_kinds():
        return jsonify(stress.KINDS)

    @app.post("/api/stress")
    def stress_run():
        det, e = require_detector()
        if e:
            return e
        img, e = read_image()
        if e:
            return e
        kind = request.values.get("kind", "low-light")
        if kind not in stress.KIND_IDS:
            return err("Unknown stress test.")
        intensity = num("intensity", 1.0, 0.5, 1.5)
        conf = num("conf", 0.30, 0.01, 0.99)
        changed = stress.apply(img, kind, intensity)
        before, after = det.detect(img, conf=conf), det.detect(changed, conf=conf)
        ok, buf = cv2.imencode(".jpg", changed, [cv2.IMWRITE_JPEG_QUALITY, 92])
        mean = lambda r: (sum(d["score"] for d in r["detections"]) / len(r["detections"])) if r["detections"] else None
        return jsonify({
            "kind": kind, "intensity": intensity, "seed": 42, "confidence_threshold": conf, "model": det.info(),
            "before": before, "after": after,
            "summary": {"count_before": len(before["detections"]), "count_after": len(after["detections"]),
                        "mean_confidence_before": mean(before), "mean_confidence_after": mean(after),
                        "latency_before_ms": before["timing_ms"]["total"], "latency_after_ms": after["timing_ms"]["total"]},
            "changed_image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None,
            "note": "Accuracy is not reported: no ground-truth annotations were supplied.",
        })

    @app.post("/api/gemini")
    def gemini_battle():
        if not gemini.configured():
            return err("Gemini is not configured. Set GEMINI_API_KEY and restart the server.", 503)
        if not gemini.allow(request.remote_addr or "local"):
            return err("Gemini request limit reached. Try again in about a minute.", 429)
        img, e = read_image()
        if e:
            return e
        targets = [t.strip() for t in request.values.get("targets", "").split(",") if t.strip()][:10]
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        t0 = time.perf_counter()
        analysis, message, status = gemini.analyze(buf.tobytes(), targets)
        remote_ms = (time.perf_counter() - t0) * 1000
        if analysis is None:
            return err(message or "Gemini failed.", status)
        local = None
        det = state.current()
        if det:
            local = det.detect(img)
            h, w = img.shape[:2]
            for d in local["detections"]:
                best = 0.0
                for g in analysis["boxes"]:
                    y1, x1, y2, x2 = g["box_2d"]
                    gb = [x1 * w / 1000, y1 * h / 1000, (x2 - x1) * w / 1000, (y2 - y1) * h / 1000]
                    best = max(best, box_iou(d["bbox"], gb))
                d["best_gemini_iou"] = best
        return jsonify({"gemini_model": gemini.model_name(), "analysis": analysis, "remote_ms": remote_ms, "local": local,
                        "note": "Gemini boxes are estimates, not confidence scores; its time is network round-trip. Overlap is not accuracy."})

    return app
