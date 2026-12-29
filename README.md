# Real-Time Drone Detection & Tracking System

A real-time object detection and tracking pipeline built with **Ultralytics YOLO** and **OpenCV**. It detects objects from a live webcam feed above a configurable confidence threshold and hands off the detected bounding box to OpenCV's lightweight **MOSSE** tracker for continuous real-time tracking.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-contrib-green)
![Ultralytics](https://img.shields.io/badge/YOLO-Ultralytics-purple)

## Features

- **Real-Time YOLO Detection** — Runs frame inference via Ultralytics when no active target is locked.
- **Confidence Filtering** — Only initializes tracking for detections above `CONFIDENCE_THRESHOLD` (`0.5` by default).
- **MOSSE Object Tracking** — Uses `cv2.legacy.TrackerMOSSE_create()` to track the detected bounding box between detections for low-latency frame updates.
- **Live Coordinate Overlay** — Draws the bounding box and displays `x`, `y`, `w`, `h` coordinates directly on the webcam feed and prints initial detections to stdout.
- **Automatic Re-Detection** — Falls back to YOLO inference automatically if the tracker loses the target.
- **Configurable Weights** — Reads the model path from `YOLO_MODEL_PATH` (defaults to `yolov10n.pt`, auto-downloaded by Ultralytics, or pass any `.pt` file such as `yolov8n.pt` or custom drone-trained weights).

## Project Structure

```text
drone-detection-yolov8/
├── drone_detection.py   # Real-time webcam detection & MOSSE tracking loop
├── requirements.txt     # Python dependencies (opencv-contrib-python, ultralytics, numpy)
├── .gitignore           # Excludes caches, virtual envs, and local model weights (*.pt)
└── README.md
```

## Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> `opencv-contrib-python` is required (instead of base `opencv-python`) because the MOSSE tracker lives in `cv2.legacy`.

### 2. Run the detector

```bash
python drone_detection.py
```

Press **`q`** in the webcam window to quit.

### 3. (Optional) Use custom YOLO weights

By default, the script loads `yolov10n.pt`. To use `yolov8n.pt` or your own fine-tuned drone weights:

**PowerShell:**
```powershell
$env:YOLO_MODEL_PATH="path\to\your_model.pt"
python drone_detection.py
```

**macOS / Linux:**
```bash
export YOLO_MODEL_PATH="path/to/your_model.pt"
python drone_detection.py
```

## How It Works

1. Opens the default webcam (`cv2.VideoCapture(0)`).
2. While no target is tracked (`initBB is None`), runs YOLO inference on each frame.
3. Takes the first detection with confidence > `0.5`, converts its box from `(x_min, y_min, x_max, y_max)` to `(x, y, w, h)`, and initializes the MOSSE tracker.
4. On subsequent frames, updates the MOSSE tracker and renders the bounding box and coordinates overlay.
5. If tracking fails (`success == False`), clears `initBB` so YOLO automatically re-acquires a target on the next frame.

## Tech Stack

- **Python 3.x**
- **Ultralytics YOLO** — Object detection inference
- **OpenCV (`opencv-contrib-python`)** — Webcam capture, drawing overlays, and MOSSE tracking (`cv2.legacy`)
- **NumPy** — Array dependency for OpenCV/Ultralytics

## Notes & Future Improvements

- Default COCO weights (`yolov10n.pt` / `yolov8n.pt`) detect general objects rather than a dedicated `drone` class; supplying fine-tuned drone weights via `YOLO_MODEL_PATH` enables drone-specific detection.
- Planned enhancements: multi-object tracking (e.g. ByteTrack / DeepSORT), class-label filtering with custom drone-trained weights, and threat alerting.
