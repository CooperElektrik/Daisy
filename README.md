# MediaPipe Face Tracker & Targeting System

[![CI](https://github.com/CooperElektrik/mediapipe-face-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/CooperElektrik/mediapipe-face-tracker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Production-ready, real-time multi-subject face tracking and targeting system built with Google's **MediaPipe Tasks Vision** API (FaceDetector & HandLandmarker) and OpenCV.

Supports **Dual Camera Tracking** with independent engage/disengage states, **Master / Follower** synchronization, **Automatic Master Handoff** via normalized HSV Visual Re-ID, **1€ Filter** jitter stabilization, and dynamic **gesture-based camera control**.

---

## Repository Structure

```
├── .github/workflows/
│   └── ci.yml                   # GitHub Actions CI workflow (Python 3.10, 3.11, 3.12)
├── src/
│   └── face_tracker/
│       ├── __init__.py          # Public API exports & package version
│       ├── tracker.py           # FaceTracker, MultiSubjectManager, HUD pointer
│       ├── stabilizer.py        # 1€ Filter, PointStabilizer, BoxStabilizer
│       ├── gesture_lock.py      # HandDetector (GPU EGL) & subject lock manager
│       ├── trajectory.py        # Hand trajectory gestures (L-shape, Circle)
│       ├── reid.py              # Normalized HSV visual appearance Re-ID
│       ├── dual_camera.py       # DualCameraCoordinator & Automatic Handoff
│       └── cli.py               # CLI entry point and camera processing loop
├── tests/
│   ├── conftest.py              # Shared fixtures
│   ├── fixtures/
│   │   └── sample_face.jpg      # Benchmark test image
│   ├── test_tracker.py          # Tracker & gesture locking tests
│   ├── test_stabilizer.py       # 1€ filter & coasting tests
│   └── test_dual_camera.py      # Dual-camera, gestures & Re-ID handoff tests
├── models/
│   └── .gitkeep                 # Local cache directory for model binaries
├── pyproject.toml               # PEP 517/621 package build configuration
├── requirements.txt             # Core dependencies
├── main.py                      # Backward-compatible root launcher
└── LICENSE                      # MIT License
```

---

## Installation

### Prerequisites
- Python 3.9 or higher
- A webcam (or two webcams for dual-camera tracking)
- Linux / macOS / Windows

### Editable Install (Recommended)

Clone the repository and install in editable mode:

```bash
git clone https://github.com/CooperElektrik/mediapipe-face-tracker.git
cd mediapipe-face-tracker

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install package with development dependencies
pip install -e ".[dev]"
```

Models (`blaze_face_short_range.tflite` and `hand_landmarker.task`) are automatically downloaded to `./models/` on first run if not already present.

---

## Quick Start

You can run tracking using either the installed `face-tracker` command or `python main.py`:

### 1. Single Camera Mode (Always Master & Engaged)

```bash
face-tracker
# or: python main.py
```

### 2. Dual Camera Mode (Two Physical Webcams)

```bash
face-tracker --cameras 0 1
```

### 3. Virtual Dual Camera Mode (Single Webcam Simulated as Dual)

Test all dual-camera gestures and master/follower dynamics using a single physical webcam:

```bash
face-tracker --virtual-dual
```

### 4. Single Image Processing

```bash
face-tracker --image tests/fixtures/sample_face.jpg --save-output output.jpg
```

---

## Dual Camera System & Gestures

### 1. Camera Control Gestures

| Camera | Action | Gesture | Description |
|---|---|---|---|
| **Right Camera** | **ENGAGE** | Right hand moves **UP then RIGHT** (L-shape) | Activates right camera tracking |
| **Right Camera** | **ENGAGE AS MASTER** | Right hand **L-shape** while **Left hand is held still** | Right camera becomes Master; Left camera follows |
| **Right Camera** | **DISENGAGE** | Right hand moves in a **counter-clockwise circle** (user's POV) | Disengages right camera and releases master role |
| **Left Camera** | **ENGAGE** | Left hand moves **UP then LEFT** (mirror L-shape) | Activates left camera tracking |
| **Left Camera** | **ENGAGE AS MASTER** | Left hand **mirror L-shape** while **Right hand is held still** | Left camera becomes Master; Right camera follows |
| **Left Camera** | **DISENGAGE** | Left hand moves in a **clockwise circle** (user's POV) | Disengages left camera and releases master role |

### 2. Master / Follower Behavior & Automatic Handoff

- **Master Camera**: The authoritative tracking camera that determines target coordinates.
- **Follower Camera & Visual Re-ID**: When a camera is Master, it computes a normalized HSV appearance signature of the tracked subject (face + torso histograms). The Follower camera continuously compares visible subjects against this signature and locks onto the matching person.
- **Automatic Master Handoff**: When the subject moves out of the Master camera's Field of View (FoV) but is visible in the Follower camera's FoV, the Follower **automatically promotes itself to MASTER**, ensuring uninterrupted tracking.
- **Single Camera Safety Rule**: In single-camera setups, the camera is permanently designated as Master and Engaged; disengage gestures are safely ignored.

### 3. Subject Locking Gestures

- **Lock Target**: Raise **TWO hands** above shoulder level simultaneously $\rightarrow$ Locks onto that subject.
- **Unlock Target**: Cover face with **ONE hand** $\rightarrow$ Unlocks and returns to free tracking.

---

## Keyboard Controls

| Key | Action |
|---|---|
| **`1`** or **`l`** | Toggle Left Camera engage/disengage |
| **`2`** or **`r`** | Toggle Right Camera engage/disengage |
| **`m`** | Toggle Master role between Left and Right cameras |
| **`q`** or **ESC** | Quit application |

---

## CLI Options

```text
usage: face-tracker [-h]
                    [--camera CAMERA | --cameras LEFT RIGHT | --video VIDEO | --image IMAGE]
                    [--virtual-dual] [--target {center,nose,eyes_center}]
                    [--stabilizer {smooth,cinematic,responsive,off}]
                    [--device {auto,cpu,gpu}] [--gesture-lock]
                    [--no-gesture-lock] [--min-cutoff MIN_CUTOFF]
                    [--beta BETA] [--deadband DEADBAND] [--conf CONF]
                    [--smooth SMOOTH] [--flip] [--no-flip] [--headless]
                    [--save-output SAVE_OUTPUT] [--max-frames MAX_FRAMES]
                    [--print-coords]
```

| Argument | Description | Default |
|---|---|---|
| `--camera INDEX` | Primary webcam index (single camera mode) | `0` |
| `--cameras LEFT RIGHT` | Dual webcam device indices (e.g. `--cameras 0 1`) | `None` |
| `--virtual-dual` | Simulate dual cameras from 1 webcam | `False` |
| `--device DELEGATE` | Compute acceleration: `auto` (hybrid GPU/CPU), `gpu`, or `cpu` | `auto` |
| `--target MODE` | Target anchor point: `center`, `nose`, or `eyes_center` | `center` |
| `--stabilizer PRESET` | 1€ filter preset: `smooth`, `cinematic`, `responsive`, or `off` | `smooth` |
| `--gesture-lock` | Enable 2-hands-up / cover-face subject locking | `True` |
| `--no-gesture-lock` | Disable subject locking gestures | `False` |
| `--headless` | Run headless without GUI (streams coordinates to stdout) | `False` |
| `--save-output PATH` | Save annotated video or image | `None` |
| `--max-frames COUNT` | Process up to COUNT frames before exiting | `None` |

---

## Running Tests

Run the full automated pytest suite (23 unit and integration tests):

```bash
pytest -v
```

---

## License

This project is licensed under the [MIT License](LICENSE).
