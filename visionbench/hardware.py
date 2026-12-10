"""Hardware sensing: CPU, RAM, GPUs, ONNX Runtime accelerators and cameras.

Everything here is best-effort and defensive: a probe that fails returns None instead of raising,
so the app still starts on unusual machines (Raspberry Pi, old laptops, cloud VMs, Apple Silicon).
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from typing import Any

try:
    import psutil
except Exception:  # pragma: no cover - psutil is a declared dependency
    psutil = None

IS_WINDOWS = sys.platform.startswith("win")
IS_MAC = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")


def _run(cmd: list[str], timeout: float = 6.0) -> str | None:
    try:
        kwargs: dict[str, Any] = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False, **kwargs)
        return out.stdout if out.returncode == 0 else None
    except Exception:
        return None


def _cpu_brand() -> str:
    try:
        if IS_WINDOWS:
            text = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"])
            if text and text.strip():
                return text.strip()
        elif IS_MAC:
            text = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
            if text and text.strip():
                return text.strip()
        elif IS_LINUX and os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    # "Model" (capital M) is the Raspberry Pi board line; lowercase "model" is a numeric id
                    if line.lower().startswith(("model name", "hardware")) or line.startswith("Model\t"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def cpu_info() -> dict:
    logical = os.cpu_count() or 1
    physical = None
    freq = None
    if psutil:
        try:
            physical = psutil.cpu_count(logical=False)
            f = psutil.cpu_freq()
            freq = round(f.max or f.current) if f else None
        except Exception:
            pass
    features = []
    if IS_LINUX and os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as handle:
                text = handle.read(20000).lower()
            for flag in ("avx512f", "avx2", "avx", "fma", "neon", "asimd", "sse4_2"):
                if re.search(rf"\b{flag}\b", text):
                    features.append(flag)
        except Exception:
            pass
    return {
        "brand": _cpu_brand(),
        "arch": platform.machine(),
        "logical_cores": logical,
        "physical_cores": physical or max(1, logical // 2 if logical > 2 else logical),
        "max_mhz": freq,
        "features": features,
    }


def memory_info() -> dict:
    if psutil:
        try:
            vm = psutil.virtual_memory()
            return {"total_mb": round(vm.total / 2**20), "available_mb": round(vm.available / 2**20)}
        except Exception:
            pass
    return {"total_mb": None, "available_mb": None}


def _nvidia_gpus() -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    text = _run([exe, "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"])
    if not text:
        text = _run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    gpus = []
    for line in (text or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                vram = int(float(parts[1]))
            except ValueError:
                vram = None
            gpus.append({
                "name": parts[0], "vendor": "NVIDIA", "vram_mb": vram, "driver": parts[2],
                "compute_capability": parts[3] if len(parts) > 3 else None, "unified_memory": False,
            })
    return gpus


def _vendor_of(name: str) -> str:
    n = name.lower()
    for key, vendor in (("nvidia", "NVIDIA"), ("geforce", "NVIDIA"), ("rtx", "NVIDIA"), ("quadro", "NVIDIA"),
                        ("amd", "AMD"), ("radeon", "AMD"), ("intel", "Intel"), ("arc", "Intel"), ("iris", "Intel"),
                        ("apple", "Apple"), ("adreno", "Qualcomm"), ("qualcomm", "Qualcomm"), ("mali", "ARM"),
                        ("videocore", "Broadcom")):
        if key in n:
            return vendor
    return "Unknown"


def _other_gpus() -> list[dict]:
    gpus: list[dict] = []
    try:
        if IS_WINDOWS:
            text = _run(["powershell", "-NoProfile", "-Command",
                         "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json"], 10)
            if text:
                data = json.loads(text)
                for item in data if isinstance(data, list) else [data]:
                    ram = item.get("AdapterRAM")
                    gpus.append({"name": item.get("Name"), "vendor": _vendor_of(item.get("Name") or ""),
                                 # AdapterRAM is a 32-bit field: values near 4 GB are unreliable
                                 "vram_mb": round(ram / 2**20) if ram and ram < 4 * 2**30 - 2**20 else None,
                                 "driver": item.get("DriverVersion"), "unified_memory": None})
        elif IS_MAC:
            text = _run(["system_profiler", "SPDisplaysDataType", "-json"], 12)
            if text:
                for item in json.loads(text).get("SPDisplaysDataType", []):
                    name = item.get("sppci_model") or item.get("_name")
                    cores = item.get("sppci_cores")
                    apple = "apple" in (name or "").lower()
                    gpus.append({"name": name, "vendor": _vendor_of(name or ""), "vram_mb": None,
                                 "gpu_cores": cores, "unified_memory": apple, "driver": None})
        elif IS_LINUX:
            text = _run(["lspci"]) if shutil.which("lspci") else None
            for line in (text or "").splitlines():
                if re.search(r"VGA|3D controller|Display controller", line):
                    name = line.split(":", 2)[-1].strip()
                    gpus.append({"name": name, "vendor": _vendor_of(name), "vram_mb": None, "driver": None, "unified_memory": None})
    except Exception:
        pass
    return [g for g in gpus if g.get("name")]


def gpu_info() -> list[dict]:
    nvidia = _nvidia_gpus()
    others = [g for g in _other_gpus() if g["vendor"] != "NVIDIA" or not nvidia]
    return nvidia + others


# Provider -> human label; order = priority when several are available
PROVIDER_ORDER = [
    ("CUDAExecutionProvider", "NVIDIA CUDA"),
    ("ROCMExecutionProvider", "AMD ROCm"),
    ("DmlExecutionProvider", "DirectML (any Windows GPU)"),
    ("CoreMLExecutionProvider", "Apple CoreML"),
    ("OpenVINOExecutionProvider", "Intel OpenVINO"),
    ("CPUExecutionProvider", "CPU"),
]


def onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


def _install_hints(gpus: list[dict], providers: list[str]) -> list[str]:
    hints: list[str] = []
    have_accel = any(p in providers for p, _ in PROVIDER_ORDER[:-1])
    if have_accel or not gpus:
        return hints
    vendors = {g["vendor"] for g in gpus}
    if "NVIDIA" in vendors:
        hints.append("NVIDIA GPU found but no CUDA provider: pip uninstall onnxruntime && pip install onnxruntime-gpu")
    elif IS_WINDOWS:
        hints.append("GPU found but only the CPU provider is installed: pip uninstall onnxruntime && pip install onnxruntime-directml (works on NVIDIA, AMD and Intel GPUs)")
    elif IS_MAC and "Apple" in vendors:
        hints.append("Apple Silicon detected: the standard onnxruntime wheel already includes CoreML on macOS; update it with: pip install -U onnxruntime")
    elif "AMD" in vendors:
        hints.append("AMD GPU found: install a ROCm build of onnxruntime for your platform to use it")
    elif "Intel" in vendors:
        hints.append("Intel GPU found: pip install onnxruntime-openvino to use it")
    return hints


def sense(include_cameras: bool = False) -> dict:
    """Full hardware profile used by the autotuner and the website."""
    gpus = gpu_info()
    providers = onnx_providers()
    available = [(p, label) for p, label in PROVIDER_ORDER if p in providers]
    best = available[0] if available else ("CPUExecutionProvider", "CPU")
    cpu = cpu_info()
    mem = memory_info()
    profile = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": cpu,
        "memory": mem,
        "gpus": gpus,
        "onnx_providers": providers,
        "accelerator": {"provider": best[0], "label": best[1], "is_gpu": best[0] != "CPUExecutionProvider"},
        "hints": _install_hints(gpus, providers),
    }
    # Memory budget the autotuner may use for model weights + activations
    budget = None
    if best[0] == "CUDAExecutionProvider":
        vrams = [g["vram_mb"] for g in gpus if g.get("vendor") == "NVIDIA" and g.get("vram_mb")]
        budget = max(vrams) if vrams else None
    if budget is None and mem["available_mb"]:
        budget = mem["available_mb"]
    profile["memory_budget_mb"] = budget
    if include_cameras:
        profile["cameras"] = probe_cameras()
    return profile


def probe_cameras(max_index: int = 5) -> list[dict]:
    """Open each camera index briefly and report the largest resolution it accepts."""
    try:
        import cv2
    except Exception:
        return []
    found = []
    backend = cv2.CAP_DSHOW if IS_WINDOWS else 0
    for index in range(max_index):
        cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
        try:
            if not cap.isOpened():
                continue
            best = None
            for w, h in ((3840, 2160), (2560, 1440), (1920, 1080), (1280, 720), (640, 480)):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                aw, ah = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if aw * ah and (best is None or aw * ah > best[0] * best[1]):
                    best = (aw, ah)
                if (aw, ah) == (w, h):
                    break
            found.append({"index": index, "max_width": best[0] if best else None, "max_height": best[1] if best else None})
        finally:
            cap.release()
    return found


@lru_cache(maxsize=1)
def cached_sense() -> dict:
    return sense()
