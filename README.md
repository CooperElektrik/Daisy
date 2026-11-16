# Daisy

[![CI](https://github.com/CooperElektrik/Daisy/actions/workflows/ci.yml/badge.svg)](https://github.com/CooperElektrik/Daisy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Real-time face tracking and `(x, y)` center coordinate pointer built with Google's **MediaPipe Tasks Vision** API (`FaceDetector`) and OpenCV, featuring built-in **1€ Filter** jitter stabilization and lost-frame coasting.

---

## Repository Structure

```text
├── .github/workflows/
│   └── ci.yml                   # GitHub Actions CI workflow (Python 3.10, 3.11, 3.12)
├── src/
│   └── daisy/
│       ├── __init__.py          # Public API exports & package version
│       ├── __main__.py          # `python -m daisy` entry point
│       ├── tracker.py           # FaceTracker, MultiSubjectManager, minimal overlay
│       ├── stabilizer.py        # 1€ Filter, PointStabilizer, BoxStabilizer, coasting
│       └── cli.py               # CLI entry point and camera/video/image loop
├── tests/
│   ├── conftest.py              # Shared fixtures
│   ├── fixtures/
│   │   └── sample_face.jpg      # Benchmark test image
│   ├── test_daisy_package.py    # Package exports and CLI argument tests
│   ├── test_stabilizer.py       # 1€ filter & coasting tests
│   └── test_tracker.py          # FaceTracker & overlay rendering tests
├── models/
│   └── .gitkeep                 # Local cache directory for blaze_face_short_range.tflite
├── pyproject.toml               # PEP 517/621 package build configuration
├── requirements.txt             # Core dependencies
├── main.py                      # Root convenience launcher
└── LICENSE                      # MIT License
```

---

## Installation

### Prerequisites
- Python 3.9 or higher
- A webcam (optional for video/image/headless modes)
- Linux / macOS / Windows

### Editable Install

```bash
git clone https://github.com/CooperElektrik/Daisy.git
cd Daisy

python3 -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
```

The MediaPipe face detector model (`blaze_face_short_range.tflite`) is automatically downloaded to `./models/` (or `~/.cache/mediapipe-models/`) on first run if not already present.

---

## Quick Start

### Webcam Tracking

```bash
daisy
# or: python main.py
```

### Video File or Single Image

```bash
daisy --video path/to/video.mp4 --save-output tracked.mp4
daisy --image tests/fixtures/sample_face.jpg --save-output output.jpg
```

Press `q` or `ESC` to quit the GUI window.

---

## CLI Options

```text
usage: daisy [-h] [--camera CAMERA | --video VIDEO | --image IMAGE]
             [--width WIDTH] [--height HEIGHT] [--fps FPS]
             [--device {auto,cpu,gpu}] [--conf CONF] [--flip] [--no-flip]
             [--headless] [--save-output SAVE_OUTPUT] [--max-frames MAX_FRAMES]
             [--print-coords] [--no-print-coords]
```

| Argument | Description | Default |
|---|---|---|
| `--camera INDEX` | Webcam device index | `0` |
| `--width PX` | Requested webcam capture width in pixels | `None` |
| `--height PX` | Requested webcam capture height in pixels | `None` |
| `--fps FPS` | Requested webcam capture framerate (FPS) | `None` |
| `--video PATH` | Input video file path | `None` |
| `--image PATH` | Input image file path | `None` |
| `--device DELEGATE` | Inference delegate: `auto`, `cpu`, or `gpu` (falls back to CPU on error) | `auto` |
| `--conf FLOAT` | Minimum face detection confidence threshold | `0.5` |
| `--flip` / `--no-flip` | Enable/disable horizontal mirror flip on webcam feed | `True` |
| `--headless` | Run without displaying a GUI window | `False` |
| `--save-output PATH` | Save annotated output image or video | `None` |
| `--max-frames COUNT` | Maximum frames to process before exiting | `None` |
| `--print-coords` / `--no-print-coords` | Print tracked `(x, y)` coordinates to console | `True` |

---

## Running Tests

```bash
pytest -v
```

---

## License

This project is licensed under the [MIT License](LICENSE).
