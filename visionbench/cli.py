"""Command line: run (website + API), info, bench, detect, cam."""
from __future__ import annotations

import argparse
import json
import logging
import socket
import sys
import threading
import time
import webbrowser

import cv2
import numpy as np

from . import __version__, autotune, hardware, jobs, models, state
from .engine import load_detector, time_detector


def _free_port(host: str, start: int) -> int:
    for port in range(start, start + 25):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1" if host in ("0.0.0.0", "") else host, port)) != 0:
                return port
    raise SystemExit(f"No free port found in {start}-{start + 24}. Use --port to choose one.")


def _print_hw(hw: dict) -> None:
    cpu, mem = hw["cpu"], hw["memory"]
    print(f"  OS            {hw['os']}  (Python {hw['python']})")
    print(f"  CPU           {cpu['brand']}  [{cpu['physical_cores']} cores / {cpu['logical_cores']} threads]")
    print(f"  Memory        {mem['total_mb']} MB total, {mem['available_mb']} MB available")
    for g in hw["gpus"] or [{"name": "none detected", "vendor": "", "vram_mb": None}]:
        vram = f", {g['vram_mb']} MB VRAM" if g.get("vram_mb") else ""
        print(f"  GPU           {g['name']}{vram}")
    print(f"  ONNX Runtime  {', '.join(hw['onnx_providers']) or 'not installed'}")
    print(f"  Will use      {hw['accelerator']['label']}")
    for hint in hw["hints"]:
        print(f"  TIP           {hint}")


def _pick_detector(model: str, mode: str):
    """`auto` runs the autotuner; otherwise loads the named ladder model."""
    if model == "auto":
        job = jobs.Job("autotune")
        report = autotune.run(job, mode)
        for e in job.events:
            if e["stage"] in ("filter", "measure", "predict", "load"):
                print("  ·", e["message"])
        return state.current(), report
    return state.load(model, progress=lambda d, t: print(f"\r  downloading {d / 2**20:.0f}/{t / 2**20:.0f} MB", end="")), None


def cmd_info(args) -> int:
    print(f"VisionBench {__version__}: hardware sense")
    hw = hardware.sense(include_cameras=args.cameras)
    _print_hw(hw)
    if args.cameras:
        for c in hw.get("cameras", []):
            print(f"  Camera {c['index']}     up to {c['max_width']}x{c['max_height']}")
    print("\nModel ladder (published figures from the YOLOX authors):")
    for m in models.LADDER:
        fit = "fits" if autotune.fits(m, hw) else "too big"
        print(f"  {m.label:<12} {m.params_m:>6.2f} M params  {m.gflops:>6.1f} GFLOPs  mAP {m.coco_map:.1f}  {m.size_mb:>5.0f} MB  [{fit}]")
    if args.json:
        print(json.dumps(hw, indent=2))
    return 0


def plan_accelerator(hw: dict) -> dict:
    """Decide which onnxruntime wheel gives this machine its best accelerator (or none)."""
    have = set(hw["onnx_providers"])
    vendors = {g["vendor"] for g in hw["gpus"]}
    if have & {"CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "ROCMExecutionProvider", "OpenVINOExecutionProvider"}:
        return {"package": None, "why": "An accelerated ONNX Runtime provider is already available."}
    if hardware.IS_WINDOWS and vendors:
        return {"package": "onnxruntime-directml", "why": "DirectML runs on NVIDIA, AMD and Intel GPUs on Windows with no extra driver toolkit."}
    if hardware.IS_LINUX and "NVIDIA" in vendors:
        return {"package": "onnxruntime-gpu", "why": "NVIDIA GPU found; this needs CUDA and cuDNN libraries installed on the system."}
    if hardware.IS_LINUX and "Intel" in vendors:
        return {"package": "onnxruntime-openvino", "why": "Intel GPU found; OpenVINO can use it."}
    return {"package": None, "why": "No supported GPU found, so the CPU build is the right one."}


def cmd_setup(args) -> int:
    import subprocess
    hw = hardware.sense()
    plan = plan_accelerator(hw)
    _print_hw(hw)
    print(f"\nPlan: {plan['why']}")
    if not plan["package"]:
        return 0
    cmds = [[sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime"], [sys.executable, "-m", "pip", "install", plan["package"]]]
    print("This would run:\n  " + "\n  ".join(" ".join(c) for c in cmds))
    if args.dry_run:
        return 0
    if not args.yes and input("Install it now? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Skipped. You can run this again any time.")
        return 0
    for c in cmds:
        if subprocess.call(c) != 0:
            print("Installation failed; the CPU build was left as it was or restored with: pip install onnxruntime")
            return 1
    print("Done. Restart VisionBench and run auto-tune again.")
    return 0


def cmd_run(args) -> int:
    from .server import create_app

    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    print(f"VisionBench {__version__}")
    hw = hardware.sense()
    _print_hw(hw)
    port = _free_port(args.host, args.port)
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{port}"
    if args.host == "0.0.0.0":
        print("  WARNING       Listening on all network interfaces: anyone on your network can use this server.")
    if not args.no_autotune:
        mode = autotune.MODES[args.mode]
        print(f"\nAuto-tuning for {mode['label']} ({mode['text']}). The first run downloads the model it needs.")
        jobs.start("autotune", lambda job: autotune.run(job, args.mode, hw=hw))
    print(f"\n  Open {url}   (Ctrl+C to stop)\n")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    create_app().run(host=args.host, port=port, threaded=True, debug=False)
    return 0


def cmd_bench(args) -> int:
    img = cv2.imread(args.image) if args.image else autotune._test_image()
    if img is None:
        print(f"Could not read {args.image}")
        return 2
    det, report = _pick_detector(args.model, args.mode)
    print(f"\nBenchmarking {det.spec.label} on {', '.join(det.providers_used)} ({args.runs} runs + 2 warm-up)")
    res = time_detector(det, img, runs=args.runs)
    t = res["total"]
    print(f"  mean {t['mean']:.1f} ms · median {t['median']:.1f} ms · p95 {t['p95']:.1f} ms · {t['fps']:.1f} FPS")
    print(f"  inference {res['inference']['median']:.1f} ms · pre {res['preprocess']['median']:.1f} ms · post {res['postprocess']['median']:.1f} ms")
    print("  Note: speed only. Accuracy needs ground-truth annotations, which are not supplied.")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"result": res, "model": det.info(), "hardware": hardware.cached_sense(), "autotune": report}, fh, indent=2)
        print(f"  wrote {args.json}")
    return 0


def draw(img: np.ndarray, dets: list[dict], fps: float | None = None, label: str = "") -> np.ndarray:
    out = img.copy()
    t = max(2, out.shape[1] // 420)
    for d in dets:
        x, y, w, h = (int(v) for v in d["bbox"])
        cv2.rectangle(out, (x, y), (x + w, y + h), (205, 230, 97), t)
        text = f"{d['class']} {d['score'] * 100:.0f}%"
        scale = max(0.5, out.shape[1] / 1600)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(out, (x, max(0, y - th - 8)), (x + tw + 8, y), (205, 230, 97), -1)
        cv2.putText(out, text, (x + 4, max(th, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, scale, (23, 18, 12), 1, cv2.LINE_AA)
    if fps is not None:
        cv2.putText(out, f"{label}  {fps:.1f} FPS", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, out.shape[1] / 1400), (255, 255, 255), 2, cv2.LINE_AA)
    return out


def cmd_detect(args) -> int:
    img = cv2.imread(args.image)
    if img is None:
        print(f"Could not read {args.image}")
        return 2
    det, _ = _pick_detector(args.model, args.mode)
    res = det.detect(img, conf=args.conf)
    print(f"\n{det.spec.label}: {len(res['detections'])} detections in {res['timing_ms']['total']:.1f} ms")
    for d in res["detections"]:
        print(f"  {d['class']:<16} {d['score'] * 100:5.1f}%  box {[round(v) for v in d['bbox']]}")
    if args.out:
        cv2.imwrite(args.out, draw(img, res["detections"]))
        print(f"  wrote {args.out}")
    return 0


def cmd_cam(args) -> int:
    source: int | str = args.source if not args.source.isdigit() else int(args.source)
    is_cam = isinstance(source, int)
    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if is_cam and hardware.IS_WINDOWS else cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open {'camera' if is_cam else 'file'} {args.source}")
        return 2
    if is_cam and not args.no_max_res:
        for w, h in ((3840, 2160), (2560, 1440), (1920, 1080), (1280, 720)):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            if int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == w:
                break
    print(f"Source opened at {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    det, _ = _pick_detector(args.model, args.mode)
    print(f"\nRunning {det.spec.label} on {', '.join(det.providers_used)}. Press q or Esc in the window to quit.")
    frames, started, smooth = 0, time.perf_counter(), None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            res = det.detect(frame, conf=args.conf)
            dt = time.perf_counter() - t0
            smooth = dt if smooth is None else smooth * 0.9 + dt * 0.1
            frames += 1
            if not args.no_window:
                cv2.imshow("VisionBench", draw(frame, res["detections"], 1 / smooth, det.spec.label))
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            if args.frames and frames >= args.frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    print(f"{frames} frames in {elapsed:.1f}s ({frames / elapsed:.1f} FPS end-to-end including capture and drawing)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="visionbench", description="Hardware-aware computer-vision workbench.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    mode_help = f"autotune mode: {', '.join(autotune.MODES)} (default max)"

    r = sub.add_parser("run", help="start the website and API")
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--mode", default="max", choices=list(autotune.MODES), help=mode_help)
    r.add_argument("--no-autotune", action="store_true", help="do not pick/download a model at start")
    r.add_argument("--no-browser", action="store_true")
    r.set_defaults(fn=cmd_run)

    st = sub.add_parser("setup", help="install the ONNX Runtime build that matches your GPU")
    st.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    st.add_argument("--dry-run", action="store_true", help="only show what would be installed")
    st.set_defaults(fn=cmd_setup)

    i = sub.add_parser("info", help="print what the machine has and what would be used")
    i.add_argument("--cameras", action="store_true", help="also probe cameras (briefly opens each)")
    i.add_argument("--json", action="store_true")
    i.set_defaults(fn=cmd_info)

    for name, fn, helptext in (("bench", cmd_bench, "repeatable latency benchmark"),
                               ("detect", cmd_detect, "detect objects in an image file"),
                               ("cam", cmd_cam, "live detection from a camera index or video file in a native window")):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--model", default="auto", help="auto (hardware-tuned), or one of: " + ", ".join(models.BY_ID))
        s.add_argument("--mode", default="max", choices=list(autotune.MODES), help=mode_help)
        s.set_defaults(fn=fn)
        if name == "bench":
            s.add_argument("--image")
            s.add_argument("--runs", type=int, default=12)
            s.add_argument("--json", help="write full results to this JSON file")
        if name == "detect":
            s.add_argument("image")
            s.add_argument("--conf", type=float, default=0.30)
            s.add_argument("--out", help="save annotated image")
        if name == "cam":
            s.add_argument("--source", default="0", help="camera index (default 0) or a video file path")
            s.add_argument("--conf", type=float, default=0.30)
            s.add_argument("--no-max-res", action="store_true")
            s.add_argument("--no-window", action="store_true")
            s.add_argument("--frames", type=int, default=0, help="stop after N frames")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except (OSError, RuntimeError) as exc:
        print(f"\nError: {exc}")
        if "urlopen" in repr(exc) or isinstance(exc, OSError):
            print("If this was a model download, check your internet connection and try again.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
