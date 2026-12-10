"""Offline tests: no network, no model download. Run with:  python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("VISIONBENCH_HOME", tempfile.mkdtemp())

import numpy as np

from visionbench import autotune, engine, hardware, jobs, metrics, models, stress
from visionbench.cli import build_parser, plan_accelerator


class Decode(unittest.TestCase):
    def test_yolox_decode_roundtrip(self):
        size = 416
        grid, stride = engine._grids(size)
        raw = np.zeros((1, grid.shape[0], 85), np.float32)
        i = 100  # a stride-8 anchor
        gx, gy = grid[i]
        # want a box centred at (200, 150) of size 80x60 in letterboxed pixels
        raw[0, i, 0] = 200 / stride[i, 0] - gx
        raw[0, i, 1] = 150 / stride[i, 0] - gy
        raw[0, i, 2] = np.log(80 / stride[i, 0])
        raw[0, i, 3] = np.log(60 / stride[i, 0])
        raw[0, i, 4] = 0.9
        raw[0, i, 5 + 39] = 0.9  # class 39 = bottle
        dets = engine.postprocess(raw, size, ratio=0.5, orig_w=832, orig_h=832, conf=0.3, iou=0.45, max_det=10)
        self.assertEqual(len(dets), 1)
        d = dets[0]
        self.assertEqual(d["class"], "bottle")
        self.assertAlmostEqual(d["score"], 0.81, places=2)
        # box in original pixels = letterboxed / ratio
        np.testing.assert_allclose(d["bbox"], [(200 - 40) / 0.5, (150 - 30) / 0.5, 160, 120], atol=0.5)

    def test_nms_is_class_aware(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], np.float32)
        scores = np.array([0.9, 0.8, 0.7], np.float32)
        classes = np.array([0, 0, 1])
        keep = engine.nms(boxes, scores, classes, 0.45)
        self.assertEqual(sorted(keep), [0, 2])  # same-class overlap suppressed, other class kept

    def test_preprocess_letterbox(self):
        img = np.full((100, 200, 3), 255, np.uint8)
        blob, ratio = engine.preprocess(img, 64)
        self.assertEqual(blob.shape, (1, 3, 64, 64))
        self.assertAlmostEqual(ratio, 0.32)
        self.assertEqual(blob[0, 0, 63, 63], 114)  # padding value
        self.assertEqual(blob[0, 0, 0, 0], 255)


class Stress(unittest.TestCase):
    def test_every_kind_changes_pixels_and_is_deterministic(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        for k in stress.KINDS:
            a, b = stress.apply(img, k["id"], 1.0), stress.apply(img, k["id"], 1.0)
            self.assertEqual(a.shape, img.shape)
            self.assertTrue(np.array_equal(a, b), k["id"])
            self.assertFalse(np.array_equal(a, img), k["id"])

    def test_intensity_matters(self):
        img = np.random.default_rng(2).integers(0, 255, (120, 160, 3), dtype=np.uint8)
        low, high = stress.apply(img, "low-light", 0.5), stress.apply(img, "low-light", 1.5)
        self.assertGreater(low.mean(), high.mean())

    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            stress.apply(np.zeros((4, 4, 3), np.uint8), "nope")


class Metrics(unittest.TestCase):
    def test_summarize(self):
        s = metrics.summarize([10, 20, 30, 40])
        self.assertEqual(s["median"], 25)
        self.assertEqual(s["mean"], 25)
        self.assertEqual(s["p95"], 40)
        self.assertAlmostEqual(s["fps"], 40.0)
        self.assertIsNone(metrics.summarize([]))

    def test_iou(self):
        self.assertAlmostEqual(metrics.box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(metrics.box_iou([0, 0, 10, 10], [5, 0, 10, 10]), 1 / 3)
        self.assertEqual(metrics.box_iou([0, 0, 1, 1], [5, 5, 1, 1]), 0.0)


class Ladder(unittest.TestCase):
    def test_ladder_is_sorted_and_complete(self):
        params = [m.params_m for m in models.LADDER]
        self.assertEqual(params, sorted(params))
        self.assertEqual(len(models.COCO_CLASSES), 80)
        self.assertEqual(len({m.id for m in models.LADDER}), len(models.LADDER))

    def test_memory_filter(self):
        tiny_box = {"memory_budget_mb": 700}
        fit = [m.id for m in models.LADDER if autotune.fits(m, tiny_box)]
        self.assertIn("nano", fit)
        self.assertNotIn("x", fit)
        self.assertTrue(autotune.fits(models.LADDER[-1], {"memory_budget_mb": None}))


class Hardware(unittest.TestCase):
    def test_sense_shape(self):
        hw = hardware.sense()
        for key in ("cpu", "memory", "gpus", "onnx_providers", "accelerator", "hints"):
            self.assertIn(key, hw)
        self.assertGreaterEqual(hw["cpu"]["physical_cores"], 1)
        self.assertIn("CPUExecutionProvider", hw["onnx_providers"])

    def test_setup_plan_logic(self):
        base = {"onnx_providers": ["CPUExecutionProvider"], "gpus": []}
        self.assertIsNone(plan_accelerator(base)["package"])
        self.assertIsNone(plan_accelerator({**base, "onnx_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"], "gpus": [{"vendor": "NVIDIA"}]})["package"])


class AutotuneLogic(unittest.TestCase):
    """Drives the real autotuner with a fake detector so the step-up/step-down logic is tested offline."""

    class FakeDet:
        def __init__(self, spec, ms_per_gflop):
            self.spec, self.ms = spec, spec.gflops * ms_per_gflop
            self.providers_used = ["CPUExecutionProvider"]
            self.threads = 2
            self.fallback_reason = None

        def detect(self, img, **kw):
            return {"timing_ms": {"total": self.ms}}

        def info(self):
            return {"model": self.spec.id, "providers": self.providers_used, "threads": 2, "fallback_reason": None}

    def run_mode(self, mode, ms_per_gflop):
        loader = lambda spec, hw=None, progress=None: self.FakeDet(spec, ms_per_gflop)
        hw = {"memory_budget_mb": 8000, "cpu": {"physical_cores": 2}, "gpus": [], "onnx_providers": ["CPUExecutionProvider"],
              "accelerator": {"label": "CPU"}, "hints": []}
        return autotune.run(jobs.Job("autotune"), mode, hw=hw, loader=loader)

    def test_fast_machine_gets_bigger_model(self):
        fast = self.run_mode("max", 0.2)   # ~0.2 ms per GFLOP
        slow = self.run_mode("max", 5.0)
        self.assertGreater(fast["chosen"]["params_m"], slow["chosen"]["params_m"])
        self.assertLessEqual(fast["chosen"]["latency_ms"], 250 * 1.15)

    def test_absolute_picks_largest(self):
        self.assertEqual(self.run_mode("absolute", 50.0)["chosen"]["model"], "x")

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            self.run_mode("warp", 1.0)


class Server(unittest.TestCase):
    def test_endpoints_without_model(self):
        from visionbench.server import create_app
        c = create_app().test_client()
        self.assertEqual(c.get("/api/health").json["ok"], True)
        for path in ("/", "/scene.js", "/app.js", "/style.css"):
            with c.get(path) as r:
                self.assertEqual(r.status_code, 200, path)
        self.assertEqual(c.get("/api/hardware").status_code, 200)
        self.assertEqual([m["id"] for m in c.get("/api/models").json["modes"]], ["realtime", "balanced", "max", "absolute"])
        self.assertEqual(c.post("/api/detect", data=b"x").status_code, 409 if __import__("visionbench.state").state.current() is None else 400)
        self.assertEqual(c.post("/api/autotune", json={"mode": "bad"}).status_code, 400)
        self.assertEqual(c.post("/api/gemini", data=b"x").status_code, 503)


class Cli(unittest.TestCase):
    def test_parser(self):
        p = build_parser()
        self.assertEqual(p.parse_args(["run", "--port", "9", "--mode", "balanced"]).mode, "balanced")
        self.assertEqual(p.parse_args(["detect", "a.jpg", "--model", "nano"]).model, "nano")


if __name__ == "__main__":
    unittest.main()
