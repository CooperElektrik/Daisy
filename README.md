# MediaPipe Face Tracker & Targeting: Dual Camera, Gesture Control & Stabilization

Real-time human face tracking and targeting using Google's **MediaPipe Tasks Vision** API (FaceDetector + HandLandmarker) and OpenCV.

Supports **Dual Camera Tracking** with independent engage/disengage states, **Master / Follower** synchronization, **1€ Filter** jitter stabilization, and dynamic **gesture-based camera control**.

---

## Dual Camera System & Gestures

### 1. Camera Control Gestures

| Camera | Action | Gesture | Notes |
|---|---|---|---|
| **Right Camera** | **ENGAGE** | Right hand moves **UP then RIGHT** (L-shape) | Activates right camera tracking |
| **Right Camera** | **ENGAGE AS MASTER** | Right hand **L-shape** while **Left hand is held still** | Right camera becomes Master; Left camera follows |
| **Right Camera** | **DISENGAGE** | Right hand moves in a **counter-clockwise circle** (person's POV) | Clockwise to camera. Disengages right camera and releases master |
| **Left Camera** | **ENGAGE** | Left hand moves **UP then LEFT** (mirror L-shape) | Activates left camera tracking |
| **Left Camera** | **ENGAGE AS MASTER** | Left hand **mirror L-shape** while **Right hand is held still** | Left camera becomes Master; Right camera follows |
| **Left Camera** | **DISENGAGE** | Left hand moves in a **clockwise circle** (person's POV) | Counter-clockwise to camera. Disengages left camera and releases master |

### 2. Master / Follower Behavior & Automatic Handoff
- **Master Camera**: The primary tracking camera.
- **Follower Camera & Visual Re-ID**: When one camera is designated as Master, it extracts a normalized HSV visual appearance signature (face + clothing). The Follower camera scans incoming subjects and automatically locks onto the matching person.
- **Automatic Master Handoff**: If the subject exits the Master camera's Field of View (FoV) and enters/is in the Follower camera's FoV, the Follower **automatically promotes to MASTER**, keeping tracking seamless without breaking.
- **Disengaging Master**: Executing the normal disengage circle gesture on the Master disengages that camera and releases its Master status.

### 3. Single Camera Rule
- **If only 1 camera is available/configured**, that camera is **permanently MASTER** and **permanently ENGAGED**.
- Disengage gestures are safely ignored in single camera mode.

---

## Features

- **Dual Camera Tracking & Side-by-Side HUD**:
  - Split-screen composite display with center divider line.
  - Independent status badges: `[MASTER 👑]`, `[FOLLOWER]`, `[ENGAGED]`, or `[DISENGAGED ⏸️]`.
  - Desaturated standby overlay for disengaged cameras with re-engagement gesture hints.
  - Animated gesture alert banners.
  - Motion trails rendering real-time hand stroke feedback.
- **Virtual Dual Mode (`--virtual-dual`)**:
  - Test dual-camera tracking and all gestures on laptops/machines with only 1 physical webcam.
- **Subject Locking Gestures**:
  - **Raise 2 hands up**: Locks onto the subject.
  - **Cover face with 1 hand**: Unlocks the subject.
- **Multi-Subject Tracking**:
  - Assigns persistent IDs (`Subject #1`, `Subject #2`, ...).
- **1€ Filter Adaptive Stabilization**:
  - Zero stationary jitter + zero fast-motion lag.
  - Sub-pixel deadband locking and bounding box stabilization.
  - Coasting buffer across momentary 1–4 frame blinks.

---

## Quick Start

### 1. Single Camera Mode (Always Master & Engaged)

```bash
.venv/bin/python main.py
```

### 2. Dual Camera Mode (Two Physical Webcams)

```bash
.venv/bin/python main.py --cameras 0 1
```

### 3. Virtual Dual Camera Mode (Single Webcam Simulated as Dual)

Test all dual-camera gestures and master/follower dynamics using a single webcam:

```bash
.venv/bin/python main.py --virtual-dual
```

---

## Keyboard Controls

| Key | Action |
|---|---|
| **`1`** or **`l`** | Toggle Left Camera engage/disengage |
| **`2`** or **`r`** | Toggle Right Camera engage/disengage |
| **`m`** | Toggle Master role between Left and Right |
| **`q`** or **ESC** | Quit application |

---

## CLI Options

| Argument | Description | Default |
|---|---|---|
| `--camera INDEX` | Primary webcam index (single camera mode) | `0` |
| `--cameras LEFT RIGHT` | Dual webcam device indices (e.g. `--cameras 0 1`) | `None` |
| `--virtual-dual` | Simulate dual cameras from 1 webcam | `False` |
| `--device DELEGATE` | Compute acceleration: `auto` (hybrid GPU/CPU), `gpu`, or `cpu` | `auto` |
| `--target MODE` | Target point: `center`, `nose`, or `eyes_center` | `center` |
| `--stabilizer PRESET` | `smooth`, `cinematic`, `responsive`, or `off` | `smooth` |
| `--gesture-lock` | Enable 2-hands-up / cover-face subject locking | `True` |
| `--no-gesture-lock` | Disable subject locking gestures | `False` |
| `--headless` | Stream tracking coordinates to stdout | `False` |
| `--save-output PATH` | Save annotated video or image | `None` |

---

## Running Tests

Run the full automated test suite (21 unit and integration tests):

```bash
pytest -v
```
