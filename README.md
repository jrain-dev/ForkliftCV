# ForkliftCV

A dual-camera, edge-deployable computer vision safety system that watches for people entering a forklift's blind-spot or danger zone and sounds an alarm in real time. Built around YOLO person/pose detection, OpenCV, and Raspberry Pi camera hardware (Picamera2), with a webcam fallback for development on a regular desktop.

## Overview

ForkliftCV runs two camera feeds side by side — e.g. front and rear, or two blind spots on a forklift — and continuously checks whether a detected person falls inside a user-defined polygonal "alarm zone" on each feed. When someone is detected inside a zone, the system raises a visual alert and plays an audible alarm, and (in the CLI demo) records a video clip of the event for later review.

There are two ways to run it, aimed at different stages of use:

- **`drivers/driverDemo.py`** — a terminal + OpenCV-window demo for testing cameras, testing the YOLO model, drawing zones, and running the live detection/alarm/recording loop end-to-end.
- **`drivers/driverRC.py`** — a polished PyQt6 GUI with two live camera panels, bounding-box + pose-keypoint overlays, draggable polygon zone editing, and the same alarm behavior, meant for actual deployment/operation.

## Features

- 🎥 **Dual-camera monitoring** — two independent feeds, each with its own zone and detection state.
- 🧍 **YOLO-based person detection** (via [Ultralytics](https://github.com/ultralytics/ultralytics)), with support for pose-keypoint models (default weights: `yolo11n-pose.pt`).
- 🟩 **Configurable polygon danger zones** per camera, defined by simple click-based point placement and persisted to `zones.json`.
- 🚨 **Audible + visual alarms** — plays a sound (via `pygame`) and highlights the camera view when a person is detected inside a zone.
- 🎬 **Automatic event recording** — the CLI demo saves an `.mp4` clip and appends a summary row to a CSV log every time a person triggers the alarm.
- 🖥️ **Two front ends** — a scriptable OpenCV demo for testing/tuning, and a PyQt6 GUI for day-to-day use.
- 🍓 **Raspberry Pi–first, desktop-friendly** — built for `Picamera2` on Raspberry Pi OS, with automatic fallback to standard `cv2.VideoCapture` webcams when Picamera2 isn't available.

## How It Works

1. **Capture** — each driver opens two camera sources (`Picamera2(0)`/`Picamera2(1)` on a Pi, or `VideoCapture(0)`/`VideoCapture(1)` elsewhere) at a shared low resolution (default `256x192`) tuned for fast inference on constrained hardware.
2. **Detect** — every frame is passed through an Ultralytics YOLO model; person detections (class `0`) and, where the model supports it, pose keypoints are extracted.
3. **Zone check** — each detected person's position is tested against that camera's alarm polygon (stored in `zones.json`, e.g. `cameraA`/`cameraB` as lists of `[x, y]` points in frame coordinates).
4. **Alert** — if a person falls inside the zone, the UI border/overlay flags red and an alarm sound plays; the CLI demo additionally starts recording and logs the event.

## Repository Layout

```
ForkliftCV/
├── drivers/
│   ├── driverDemo.py      # CLI/OpenCV demo: camera test → YOLO test → draw zones → live detection loop
│   └── driverRC.py        # PyQt6 GUI: live dual-camera view, zone editing, alarm, pose overlays
├── models/                # YOLO model weights (e.g. yolo11n-pose.pt)
├── sounds/                # Alarm audio (e.g. alarm.mp3)
├── detections/            # Output: recorded clips (person_YYYYMMDD_HHMMSS.mp4) + log.csv
├── testfiles/             # Test assets / scratch files
├── zones.json             # Persisted polygon alarm zones per camera
└── README_DRIVERS.md      # Detailed usage guide for both driver programs
```

## Requirements

- Python 3.11+
- Core dependencies:

```bash
python -m pip install opencv-python numpy ultralytics pygame PyQt6 picamera2
```

Notes:

- `picamera2` only works on Raspberry Pi OS / libcamera setups — both drivers fall back to standard webcams automatically if it isn't available.
- `ultralytics` needs valid model weights in `models/` (see configuration below).
- `pygame` powers the alarm sound; without it, the alarm is silent but detection still works.

## Configuration

Both drivers expose their key settings as simple constants at the top of the file:

| Driver | Setting | Default | Purpose |
| --- | --- | --- | --- |
| `driverDemo.py` | `YOLOPATH` | `models/yolo11n-pose.pt` | YOLO model weights |
| | `RESOLUTION` | `(256, 192)` | Capture/inference resolution |
| | `RECPATH` | `detections/` | Where recorded clips + `log.csv` are saved |
| | `NOISE` | `sounds/alarm.mp3` | Alarm sound file |
| `driverRC.py` | `YOLO_PATH` | `models/yolo11n-pose.pt` | YOLO model weights |
| | `RES` | `(256, 192)` | Capture/inference resolution |
| | `ALARM_SOUND` | `sounds/alarm.mp3` | Alarm sound file |
| | `ZONES_JSON` | `zones.json` | Persisted per-camera polygon zones |

`zones.json` stores each camera's danger-zone polygon as a list of `[x, y]` pixel coordinates in the capture resolution, for example:

```json
{
  "cameraA": [[0, 140], [255, 144], [255, 191], [0, 191]],
  "cameraB": [[0, 114], [255, 109], [255, 191], [0, 191], [0, 126]]
}
```

## Usage

### 1. CLI Demo (`driverDemo.py`)

Good for first-time setup, hardware testing, and tuning zones.

```bash
python drivers/driverDemo.py
```

Flow:

1. **Camera test** — press `n` to advance, `ESC` to quit.
2. **YOLO test** — shows live detection overlays, press `n` to continue.
3. **Draw zone (Camera A)** — left-click to place polygon points, right-click to finish.
4. **Draw zone (Camera B)** — same controls.
5. **Live detection loop** — plays the alarm and records a clip whenever a person is inside a zone. Press `q` or `ESC` to stop.

Outputs land in `detections/`: an `.mp4` clip per event (`person_YYYYMMDD_HHMMSS.mp4`) plus a running `log.csv` of event summaries.

### 2. GUI (`driverRC.py`)

Meant for ongoing/operational use.

```bash
python drivers/driverRC.py
```

- Two live camera panels with bounding boxes and (if the model supports it) pose keypoints.
- Click-and-drag polygon editing: click an existing point to drag it, click empty space on the image to add a new point.
- The view border turns red and the alarm sound plays when a person (class `0`) is inside either zone.
- Zones load from `zones.json` at startup; persisting edits currently requires wiring up an explicit `save_zones(a, b)` call (see [Recommended Improvements](#recommended-improvements)).
- Close the window to exit.

## Troubleshooting

- **No camera found / black frames** — confirm cameras are attached (`/dev/video*`, or test with `v4l2-ctl --list-devices` / `libcamera-hello` on a Pi).
- **`ModuleNotFoundError`** for `picamera2`, `PyQt6`, `pygame`, or `ultralytics` — install the missing package into your active virtual environment.
- **Alarm sound not playing** — confirm `pygame` is installed and the alarm file exists in a supported format (mp3/wav); some platforms need extra audio backends.
- **Model errors** — verify `models/yolo11n-pose.pt` (or your chosen weights) exists at the configured path. For better performance on non-Pi hardware, consider exporting the model to ONNX/OpenVINO.

## Recommended Improvements

- Add an explicit "Save Zones" action in `driverRC.py` so polygon edits persist automatically instead of requiring a manual `save_zones()` call.
- Add a CLI `--debug` flag for verbose logging and tensor-shape output when switching model formats.
- Support single-camera setups and let camera indices be chosen from the command line.
- Export the YOLO model to ONNX/OpenVINO for lower-latency inference on constrained hardware (e.g. Raspberry Pi).

## Further Documentation

See [`README_DRIVERS.md`](./README_DRIVERS.md) for the full, detailed walkthrough of both driver programs, including all configuration constants, controls, and troubleshooting steps.

