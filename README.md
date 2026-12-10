# VisionBench (Python Edition)

**Hardware-Aware AI Object Detection and Computer Vision Benchmarking Platform**

VisionBench was originally developed using TypeScript and React. It has now been redesigned with a complete Python backend, serving the entire web application through a single Python server without requiring Node.js, pnpm, or any additional build process.

VisionBench automatically detects your device's hardware capabilities, including CPU, RAM, GPU, and available ONNX accelerators, and selects the largest AI model by parameter count that can deliver usable performance on your device.

The platform also features an interactive 3D computer vision visualization designed to demonstrate how object detection works.

## Quick Start

**Requirements:** Python 3.9 or later.

**Windows:**

Double-click `run.bat`.

**macOS / Linux:**

```bash
./run.sh
```

On the first launch, VisionBench:

- Creates an isolated `.venv` virtual environment.
- Installs the required dependencies.
- Identifies the appropriate ONNX Runtime package for GPU acceleration through `python -m visionbench setup`.
- Starts the Python server.
- Opens the application in your default browser at `http://localhost:8000`.
- Automatically evaluates your hardware and selects a suitable AI model.

Only the required models are downloaded from GitHub. An internet connection is required for the initial model download.

### Manual Installation

```bash
pip install -r requirements.txt
python -m visionbench run
```

This starts the website, API server, and automatic model selection process.

## Command-Line Interface

| Command | Description |
|---|---|
| `python -m visionbench run` | Launch the website and API server |
| `python -m visionbench info --cameras` | Detect hardware capabilities, available cameras, and compatible models |
| `python -m visionbench setup` | Configure hardware-specific ONNX Runtime acceleration |
| `python -m visionbench detect photo.jpg --out out.jpg` | Perform object detection on an image |
| `python -m visionbench bench --json out.json` | Perform repeatable latency benchmarking |
| `python -m visionbench cam --source 0` | Launch real-time object detection through a native OpenCV camera window |

### Additional Options

```bash
python -m visionbench run --mode max
python -m visionbench run --port 8000
python -m visionbench run --no-autotune
python -m visionbench run --no-browser

python -m visionbench setup --dry-run
python -m visionbench setup --yes

python -m visionbench bench --image x.jpg
python -m visionbench cam --source video.mp4
```

The default `--model auto` option selects a hardware-optimized model. Users can also manually choose from `nano`, `tiny`, `s`, `m`, `l`, or `x`.

## Hardware-Aware Model Selection

VisionBench uses the YOLOX model family, licensed under Apache 2.0, with ONNX Runtime as its inference engine.

| Model | Parameters | GFLOPs | COCO mAP* |
|---|---:|---:|---:|
| YOLOX Nano | 0.91 M | 1.08 | 25.8 |
| YOLOX Tiny | 5.06 M | 6.45 | 32.8 |
| YOLOX S | 9.0 M | 26.8 | 40.5 |
| YOLOX M | 25.3 M | 73.8 | 46.9 |
| YOLOX L | 54.2 M | 155.6 | 49.7 |
| YOLOX X | 99.1 M | 281.9 | 51.1 |

*The model specifications and COCO mAP values are published figures from the YOLOX authors. They have not been independently measured by VisionBench. Inference latency is measured directly on the user's hardware.*

### Automatic Model Selection Pipeline

VisionBench follows a five-stage hardware-aware optimization process:

1. **Hardware Detection:** Identifies CPU, physical cores, available RAM, GPU, and supported inference accelerators.
2. **Memory Filtering:** Eliminates models that exceed the estimated available memory budget.
3. **Performance Calibration:** Measures the actual inference latency of a calibration model and estimates the performance of other models using published GFLOPs.
4. **Model Selection:** Loads the largest model predicted to meet the selected latency budget.
5. **Performance Verification:** Measures actual inference performance and adjusts the model selection when necessary, with a maximum of four verification attempts.

This approach avoids downloading the entire model library and reduces unnecessary resource consumption.

## Performance Modes

| Mode | Target Performance | Purpose |
|---|---|---|
| Realtime | Approximately 25 FPS | Low-latency object detection |
| Balanced | Approximately 10 FPS | Balance between model capacity and speed |
| Max Power | Approximately 4 FPS | Largest model within a usable latency budget |
| Absolute Max | No FPS requirement | Largest model that fits within the available memory budget |

**Max Power** is the default operating mode.

If no model satisfies the selected latency budget, VisionBench falls back to the smallest available model and clearly reports this limitation through the user interface.

## Cross-Platform Hardware Acceleration

VisionBench is designed to support multiple hardware configurations.

| Hardware | Acceleration Technology |
|---|---|
| CPU | ONNX Runtime with full graph optimization and physical-core-based threading |
| NVIDIA GPU | CUDA Execution Provider |
| Windows NVIDIA, AMD, and Intel GPUs | DirectML |
| Apple Silicon | CoreML |
| Intel Hardware | OpenVINO |

### Supported Runtime Packages

- `onnxruntime`
- `onnxruntime-gpu`
- `onnxruntime-directml`
- `onnxruntime-openvino`

NVIDIA CUDA acceleration on Linux requires compatible CUDA and cuDNN system libraries.

CoreML support is available through the standard macOS ONNX Runtime package.

If an accelerated inference session fails, VisionBench automatically falls back to CPU execution and reports the reason through the website or command-line interface.

## Interactive 3D Web Experience

VisionBench includes an immersive, scroll-driven computer vision visualization built using native WebGL2.

The visualization demonstrates the following stages:

1. Three-dimensional environmental representation.
2. Pinhole camera projection into a 96 × 54 pixel representation.
3. Image processing through 3 × 3 convolution kernels.
4. Feature extraction and intermediate feature layers.
5. Object detection and bounding box visualization.
6. Comparison of different AI model capacities through interactive model towers.

The visualization is procedural and educational. It does not represent actual model-generated inference outputs, and this distinction is clearly communicated within the application.

### Adaptive Rendering

The website automatically adjusts its graphical quality according to device capabilities.

**Ultra Mode**

- Native rendering resolution up to 4K.
- High-density point clouds.
- Bloom and glow effects.
- Enhanced 3D visual detail.

**Lite Mode**

- Reduced graphical complexity.
- Lower rendering requirements.
- Optimized for less powerful devices.

Users can manually override rendering quality:

```text
http://localhost:8000/?q=ultra
http://localhost:8000/?q=lite
```

The application also respects reduced-motion accessibility preferences and provides a CSS fallback when WebGL is unavailable.

No external 3D libraries or CDN dependencies are required for the visualization.

## Real-Time Computer Vision Laboratory

The VisionBench Lab provides actual AI inference capabilities alongside the educational visualization.

### Core Features

- Image-based object detection.
- Video-based object detection.
- Live webcam object detection.
- Hardware-aware model selection.
- Inference latency benchmarking.
- FPS measurement.
- Model performance analysis.
- Reproducible stress testing.
- JSON result export.

At startup, VisionBench loads the smallest model, YOLOX Nano, to make detection available as early as possible while the automatic tuning process runs in the background. Once a more suitable model is identified and verified, the application automatically switches to it.

Initial availability depends on whether the required model has already been downloaded.

## Stress Testing and Benchmarking

VisionBench includes a reproducible stress-testing system that evaluates model behavior across 11 image perturbations.

The system uses a fixed random seed of `42` to improve repeatability across experiments.

### Performance Metrics

- Mean inference latency.
- Median inference latency.
- 95th percentile latency.
- Minimum inference latency.
- Maximum inference latency.
- Estimated frames per second.
- Bounding box Intersection over Union.
- Detection behavior under image perturbations.

Benchmarking results can be exported in JSON format for further analysis.

VisionBench does not report independently measured accuracy, mAP, or F1 scores because ground-truth annotations are not available within the application.

## Optional Gemini Model Battle

VisionBench includes an optional Gemini-powered model comparison feature.

To enable it, configure the following environment variable:

```text
GEMINI_API_KEY
```

An alternative Gemini model can optionally be configured using:

```text
GEMINI_MODEL
```

For privacy, image frames are transmitted to Google's Gemini service only when the user explicitly activates the relevant comparison feature.

This functionality was ported from the original application and has not yet been verified with valid API credentials and model access.

## System Architecture

```text
User Interface
      |
      v
WebGL2 Visualization + JavaScript
      |
      v
Python Flask Server
      |
      +--------------------------+
      |                          |
      v                          v
Hardware Detection        Inference Engine
      |                          |
      v                          v
Automatic Model Tuning     ONNX Runtime
      |                          |
      v                          v
Model Selection            YOLOX Models
      |                          |
      +-------------+------------+
                    |
                    v
        Detection and Benchmarking
                    |
                    v
          Results and Visualization
```

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python |
| Web Server | Flask |
| Frontend | HTML5, CSS3, JavaScript |
| 3D Graphics | Native WebGL2 |
| Object Detection | YOLOX |
| Inference Engine | ONNX Runtime |
| Image Processing | OpenCV |
| Numerical Computing | NumPy |
| GPU Acceleration | CUDA, DirectML, CoreML, OpenVINO |
| Optional Cloud AI | Google Gemini |
| Automated Testing | Python unittest |

## Project Structure

```text
visionbench-py/
│
├── visionbench/
│   ├── hardware.py
│   ├── models.py
│   ├── engine.py
│   ├── autotune.py
│   ├── stress.py
│   ├── server.py
│   ├── cli.py
│   ├── metrics.py
│   ├── gemini.py
│   ├── jobs.py
│   ├── paths.py
│   ├── state.py
│   ├── __init__.py
│   ├── __main__.py
│   │
│   └── web/
│       ├── index.html
│       ├── style.css
│       ├── scene.js
│       ├── app.js
│       └── mark.svg
│
├── tests/
│   └── test_core.py
│
├── requirements.txt
├── README.md
├── run.bat
└── run.sh
```

### Core Modules

| Module | Responsibility |
|---|---|
| `hardware.py` | CPU, RAM, GPU, execution provider, and camera detection |
| `models.py` | Model specifications, management, and downloads |
| `engine.py` | Image preprocessing, ONNX inference, decoding, NMS, and timing |
| `autotune.py` | Hardware-aware model selection and performance verification |
| `stress.py` | Reproducible image perturbations |
| `server.py` | Flask API and website hosting |
| `cli.py` | Command-line interface |
| `metrics.py` | Performance metric calculations |
| `web/` | Interactive interface and WebGL2 visualizations |
| `tests/test_core.py` | Automated unit tests |

## Testing and Validation

### Successfully Tested

The application was tested in a CPU-only Linux environment with two CPU cores.

- 17 offline unit tests.
- Model output decoding.
- Non-Maximum Suppression.
- Stress-testing functionality.
- Performance metric calculations.
- Automatic model-selection logic using simulated detectors.
- Server API endpoints.
- Real YOLOX model inference.
- Successful detection of a bus and three people in a sample image.
- Inference benchmarking.
- All four automatic tuning modes.
- CLI hardware information.
- CLI image detection.
- CLI benchmarking.
- Camera command using a video file.
- Complete browser-based user interface workflow using headless Chrome.
- Image upload and object detection.
- Mobile-responsive layout.
- Zero browser console errors during the tested workflows.

### Not Yet Validated

The following components have been implemented but require additional hardware or platform-specific testing:

- NVIDIA CUDA acceleration.
- Windows DirectML acceleration.
- Apple CoreML acceleration.
- Intel OpenVINO acceleration.
- Windows `run.bat` execution.
- Physical webcam integration.
- Actual hardware-specific dependency installation through the setup command.
- Gemini API integration.

These execution paths include CPU fallback mechanisms where applicable. However, their performance and compatibility must be validated on the corresponding hardware.

### Run Automated Tests

```bash
python -m unittest discover -s tests
```

## Current Limitations

The following features from the original application are not currently available in the Python edition:

- Browser-based video recording.
- Persistent detection history.
- Object tracking.
- Independently measured accuracy, mAP, and F1 scores.

Published model accuracy figures are provided for reference only.

## Model Storage and Configuration

Downloaded models and cached application data are stored in:

```text
~/.visionbench
```

The storage location can be customized using the following environment variable:

```text
VISIONBENCH_HOME
```

## Project Objective

VisionBench aims to make advanced computer vision accessible across different hardware configurations without requiring users to manually select, configure, or benchmark AI models.

By combining hardware-aware model selection, optimized local inference, repeatable benchmarking, stress testing, and interactive 3D visualization, VisionBench provides a practical platform for exploring, understanding, and evaluating modern object detection systems.
