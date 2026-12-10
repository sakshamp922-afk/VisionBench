# VisionBench (Python edition)

Pehle ye project TypeScript + React tha. Ab **poora backend Python mein hai**, aur website ek hi Python server se chalti hai
(koi Node, pnpm ya build step nahi). Ye aapki machine ko **sense** karta hai (CPU, RAM, GPU, ONNX accelerators) aur sabse
**bada model (max parameters)** chalata hai jo us device par usable speed deta hai. Website me 3D computer-vision animation hai.

## Quick start

Python 3.9+ chahiye.

**Windows:** `run.bat` par double-click.
**Mac / Linux:** `./run.sh`

Pehli baar ye ek private `.venv` banata hai, requirements install karta hai, GPU ke liye sahi `onnxruntime` build
puchta hai (`python -m visionbench setup`), phir server start karke browser kholta hai (`http://localhost:8000`).
Server start hote hi auto-tune chalta hai: wo sirf wahi model download karta hai jo aapki machine ke liye chahiye
(GitHub se, pehli baar internet chahiye).

Manual tareeka:

```bash
pip install -r requirements.txt
python -m visionbench run            # website + API, auto-tunes at start
```

## Commands

| Command | Kya karta hai |
|---|---|
| `python -m visionbench run [--mode max] [--port 8000] [--no-autotune] [--no-browser]` | website + API |
| `python -m visionbench info [--cameras]` | hardware sense, model ladder, kaun sa fit hota hai |
| `python -m visionbench setup [--dry-run] [--yes]` | GPU ke hisaab se `onnxruntime-directml` / `-gpu` / `-openvino` install |
| `python -m visionbench detect photo.jpg --out out.jpg` | ek image par detection (`--model auto` default) |
| `python -m visionbench bench [--image x.jpg] [--json out.json]` | repeatable latency benchmark |
| `python -m visionbench cam [--source 0\|video.mp4]` | native OpenCV window, camera ko max resolution par kholta hai |

`--model auto` hardware-tuned model chunta hai; ya `nano, tiny, s, m, l, x` me se koi ek do.

## "Max parameters" ka matlab

Model ladder (YOLOX, Apache-2.0, ONNX Runtime ke through):

| Model | Parameters | GFLOPs | COCO mAP* |
|---|---|---|---|
| Nano | 0.91 M | 1.08 | 25.8 |
| Tiny | 5.06 M | 6.45 | 32.8 |
| S | 9.0 M | 26.8 | 40.5 |
| M | 25.3 M | 73.8 | 46.9 |
| L | 54.2 M | 155.6 | 49.7 |
| X | 99.1 M | 281.9 | 51.1 |

*Ye numbers YOLOX authors ke published figures hain, is app ne measure nahi kiye. **Latency har baar aapki apni machine par measure hoti hai.**

Auto-tune ke steps: (1) hardware sense, (2) jo models memory me fit nahi hote unhe hatao, (3) calibration model ko
real me time karo aur baaki models ki latency published GFLOPs se predict karo, (4) predicted-fit sabse bada model
load karo, (5) real timing se verify karo aur zarurat ho to ek step upar/neeche jao (max 4 verification).

Modes: **Realtime** (~25 FPS), **Balanced** (~10 FPS), **Max Power** (~4 FPS, default), **Absolute Max**
(sabse bada model jo memory me fit ho, speed ignore). Agar koi bhi model budget me nahi aata to sabse chhota use hota hai aur UI saaf batata hai.

## Har device par

- **CPU:** threads = physical cores, ONNX graph optimisation full.
- **NVIDIA:** `CUDAExecutionProvider` (Linux: `onnxruntime-gpu`; CUDA + cuDNN libraries system me chahiye).
- **Windows par koi bhi GPU (NVIDIA / AMD / Intel):** DirectML (`onnxruntime-directml`), `setup` command install karta hai.
- **Apple Silicon:** CoreML (standard `onnxruntime` wheel me macOS par included).
- **Intel:** OpenVINO (`onnxruntime-openvino`).
- Agar accelerated session fail ho jaye to engine automatically CPU par girta hai aur UI/CLI me wajah dikhata hai.

## Website

Quality: tez machine par 3D scene **ultra** mode mein chalta hai (native resolution 4K tak, dense point cloud, bloom glow). Kamzor machine par apne aap **lite** ho jaata hai. Zabardasti badalne ke liye URL mein `?q=ultra` ya `?q=lite` lagao.

Server start hote hi sabse chhota model (Nano) turant load hota hai, taaki detection pehle second se chale. Bada model background mein dhoonda jaata hai aur milte hi apne aap badal jaata hai.

`/` par scroll-driven 3D story (raw WebGL2, koi library/CDN nahi, offline chalti hai): 3D room -> pinhole projection se
96x54 pixels -> 3x3 kernel + feature layers -> detection boxes -> model-ladder towers. Ye scene **illustration** hai
(procedural), model output nahi, aur page par yehi likha hai. Neeche **Lab** me real inference hai:
image/video/webcam, benchmark, stress test (11 perturbations, seed 42, JSON export). Low-end devices par scene
khud lite mode me jaata hai; `prefers-reduced-motion` follow hota hai; WebGL na ho to CSS fallback.

## Optional: Gemini "Model battle"

`GEMINI_API_KEY` (aur chahe to `GEMINI_MODEL`) environment variable set karo. Frame sirf button dabane par Google ko jaata hai.
Ye original project se port hua hai aur **verify nahi hua** (original me bhi key/model access test nahi ho paya tha).

## Kya test hua, kya nahi

Test hua (CPU-only Linux, 2 cores): 17 offline unit tests (decode, NMS, stress, metrics, autotune ladder logic fake detectors
ke saath, server endpoints); real models se detection (bus.jpg par bus + 3 persons), benchmark, stress, autotune ke saare 4 modes;
CLI `info/detect/bench/cam(video file)`; headless Chrome me poora UI flow (auto-tune, upload, detect, benchmark, stress) aur mobile layout, console errors zero.

**Test nahi hua** (mere paas ye hardware/OS nahi tha): GPU providers (CUDA, DirectML, CoreML, OpenVINO), Windows `run.bat`,
real webcam, `setup` ka actual pip install, Gemini. Ye code paths likhe gaye hain aur CPU fallback ke saath safe hain,
par pehli baar aapki machine par chalane par dekhna padega.

Original app ke ye features is version me nahi hain: browser me video **recording**, detection history, tracking.
Accuracy / mAP / F1 kahin nahi dikhaye jate kyunki ground-truth annotations nahi hain.

## Files

```
visionbench/hardware.py   sensing (CPU, RAM, GPU, providers, cameras)
visionbench/models.py     model ladder + downloads
visionbench/engine.py     YOLOX preprocess / ONNX Runtime session / decode / NMS / timing
visionbench/autotune.py   max-power selection and verification
visionbench/stress.py     reproducible perturbations
visionbench/server.py     Flask API + website
visionbench/cli.py        commands
visionbench/web/          index.html, style.css, scene.js (WebGL2), app.js
tests/test_core.py        python -m unittest discover -s tests
```

Models aur cache `~/.visionbench` me jaate hain (`VISIONBENCH_HOME` se badal sakte ho).
