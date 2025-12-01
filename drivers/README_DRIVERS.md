# ForkliftCV - Driver Programs README

This README documents how to use the two driver programs included in `drivers/`:

- `driverDemo.py` — a command-line / OpenCV-based dual-camera demo that allows you to draw alarm zones, test cameras, run YOLO person detection, record events, and run offline analysis on saved recordings.
- `driverRC.py` — a PyQt6 GUI that shows two camera views, overlays detections + pose keypoints (if available), allows polygon editing for alarm zones, and plays an alarm sound when a person is detected inside a zone.

Both programs are designed to work with Picamera2 on supported Raspberry Pi platforms, but also include fallbacks for standard webcams (OpenCV `VideoCapture`) in some cases.

---

## Requirements

Install Python 3.11+ (the repo was tested with a venv). Recommended packages (install into your virtual environment):

```bash
# activate your venv, then
python -m pip install -r requirements_drivers.txt
```

If you don't have a `requirements_drivers.txt`, install the main dependencies manually:

```bash
python -m pip install opencv-python numpy ultralytics pygame PyQt6 picamera2
```

Notes:
- `picamera2` only works on Raspberry Pi OS / libcamera setups. If running on desktop, the programs will attempt to use webcams (device 0 and 1).
- `ultralytics` (YOLO) expects model weights under `models/` (see `YOLOPATH`/`YOLO_PATH` below).
- `pygame` is used to play alarm sounds; if not available the alarm feature is silent.

---

## Files and Config

- `drivers/driverDemo.py`
  - `YOLOPATH` — path to YOLO weights (default: `models/yolo11n-pose.pt`).
  - `RESOLUTION` — camera resolution tuple used for capture and inference (default `(256, 192)`).
  - `RECPATH` — output directory used to save recorded clips (default `detections/`).
  - `NOISE` — alarm sound file path (default: `sounds/alarm.mp3`).

- `drivers/driverRC.py`
  - `RES` — camera resolution used by the GUI (default `(256, 192)`).
  - `YOLO_PATH` — path to the YOLO model (default `models/yolo11n-pose.pt`).
  - `ALARM_SOUND` — alarm sound path (default `sounds/alarm.mp3`).
  - `ZONES_JSON` — zones JSON file created/read by the UI (default `zones.json`) — saved in the current working directory.

Both programs expect the `models/` folder to exist with model weights. There are also sample models in the repo under `models/`.

---

## driverDemo.py — Quick guide

This is a simple demo script that runs in the terminal and uses OpenCV windows.

High-level flow:
1. Test cameras (press `n` to continue, `ESC` to quit).
2. Test YOLO: shows detection overlays, press `n` to continue.
3. Draw alarm zone for Camera A (left-click to place points, right-click to finish the polygon).
4. Draw alarm zone for Camera B (same controls).
5. Run detection loop. The script plays the alarm sound when a person is detected inside the polygon zone and records video clips while a person is present.

How to run:

```bash
# from repo root
python drivers/driverDemo.py
```

Controls while running:
- During camera/model tests: press `n` to advance, `ESC` to exit.
- While drawing a zone: left-click to add points, right-click to finish the polygon. After finishing, the program proceeds.
- In the main detection loop: press `q` or `ESC` to stop and exit.

Outputs:
- Recorded clips are saved into the `detections/` folder as `person_YYYYMMDD_HHMMSS.mp4`.
- A CSV log `detections/log.csv` is appended with summary stats for any recordings.

Notes:
- The script uses the Ultralytics YOLO API. `YOLOPATH` should point to a model trained for person detection (or capable of detecting the `person` class).
- If your platform doesn't support `picamera2`, you need two webcams attached (indices 0 and 1) or modify the script to use a single camera.

---

## driverRC.py — GUI guide

This is an interactive PyQt6 GUI with two camera panels and a logging sidebar.

Features:
- Live camera previews for Camera A and Camera B.
- Detection overlay showing bounding boxes and (if available) pose keypoints.
- Polygon-based alarm zones for each camera (editable by clicking and dragging the points).
- Plays an alarm sound when a person (class 0) is detected inside any zone.
- Logging panel records detection status/time for each frame.

How to run:

```bash
python drivers/driverRC.py
```

Controls and interactions:
- Editing zones:
  - Click on an existing polygon point to start dragging it to a new location.
  - Click on the image area to add a new polygon point.
  - Release mouse to finish a drag.
  - The GUI automatically loads `zones.json` if present (file is created in the current working directory when you save zones via the `save_zones` helper if you wire it in). The default `load_zones` provides sane defaults.
- Alarm:
  - When a person is detected inside the polygon for either camera, the view border turns red and the alarm sound plays (if `pygame` and your alarm file are available).
- Exiting:
  - Close the window to exit the GUI.

Notes for running on Raspberry Pi with Picamera2:
- `driverRC.py` attempts to initialize `Picamera2(0)` and `Picamera2(1)`. If Picamera2 is not available or fails, it falls back to OpenCV `VideoCapture(0)` and `VideoCapture(1)`.
- Model loading: the script uses `ultralytics.YOLO(YOLO_PATH)` and spawns a background `YOLOThread` to run inference. Ensure the model path is valid and you have enough CPU/RAM for the model.

Zones persistence:
- `driverRC.py` uses `load_zones()` at startup and will look for `zones.json`. You can persist edited zones by adding an explicit call to `save_zones(a,b)` at the desired point in the code (the GUI currently loads zones but doesn't auto-save on edit).

---

## Troubleshooting

- No camera found / black frames:
  - Verify cameras are attached and available as `/dev/video*` for V4L2, or that `picamera2` is supported and enabled on Raspberry Pi.
  - Test using `v4l2-ctl --list-devices` or `libcamera-hello` on Pi.

- `ModuleNotFoundError` for `picamera2`, `PyQt6`, `pygame`, or `ultralytics`:
  - Install the missing packages into your venv (see Requirements).

- Alarm sound not playing:
  - Confirm `pygame` is installed and `ALARM_SOUND`/`NOISE` exists and is a supported audio format (mp3/wav). On some platforms you need additional audio backends.

- Model-related errors:
  - Make sure `models/yolo11n-pose.pt` (or your preferred model) exists.
  - For improved performance on non-Pi platforms, consider converting the model to OpenVINO/ONNX and using a more optimized runtime.

---

## Recommended Improvements

- Add an explicit "Save Zones" button to `driverRC.py` so that polygon edits persist automatically.
- Provide a CLI `--debug` switch for verbose logging and optional output of model tensor shapes (helpful when switching model formats).
- Add a fallback for single-camera setups and an option to select camera indices from the command line.
- Convert the Ultraytics model call to use an OpenVINO/ONNX runtime for better performance on constrained hardware.

---

## Contact / Next steps

If you want, I can:
- Add an argument parser to both scripts (model path, camera indices, debug flag, output folder).
- Add an auto-save feature for zones and a UI button in `driverRC.py`.
- Convert detection to use OpenVINO for lower-latency inference on CPU.

Tell me which next step you'd like and I'll implement it.
