# Daisy

[![CI](https://github.com/CooperElektrik/Daisy/actions/workflows/ci.yml/badge.svg)](https://github.com/CooperElektrik/Daisy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Real-time face tracking and `(x, y)` center coordinate pointer built with Google's **MediaPipe Tasks Vision** API and OpenCV, featuring built-in **1€ Filter** jitter stabilization.

---

## Installation

```bash
git clone https://github.com/CooperElektrik/Daisy.git
cd Daisy

python3 -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
```

The MediaPipe face detector model is downloaded automatically on first run.

## Quick Start

```bash
# Webcam tracking
daisy

# Video file
daisy --video path/to/video.mp4 --save-output tracked.mp4

# Single image
daisy --image tests/fixtures/sample_face.jpg --save-output output.jpg
```

Press `q` or `ESC` to quit the GUI window.

## CLI Options

| Argument | Description | Default |
|---|---|---|
| `--camera INDEX` | Webcam device index | `0` |
| `--width PX` | Requested webcam capture width | `None` |
| `--height PX` | Requested webcam capture height | `None` |
| `--fps FPS` | Requested webcam capture framerate | `None` |
| `--video PATH` | Input video file | `None` |
| `--image PATH` | Input image file | `None` |
| `--device` | Inference delegate: `auto`, `cpu`, `gpu` | `auto` |
| `--conf FLOAT` | Minimum detection confidence | `0.5` |
| `--flip` / `--no-flip` | Horizontal mirror flip | `True` |
| `--headless` | Run without GUI window | `False` |
| `--save-output PATH` | Save annotated output | `None` |
| `--max-frames COUNT` | Max frames to process | `None` |
| `--print-coords` / `--no-print-coords` | Print `(x, y)` coordinates | `True` |

## Running Tests

```bash
pytest -v
```

## License

[MIT License](LICENSE)
