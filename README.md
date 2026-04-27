# Lane-Change-Signal-Detection-with-Computer-Vision

Tracks vehicles on traffic camera footage and flags lane changes — with or without a turn signal.

![demo](demo.gif)

---

## How It Works

Lane regions are defined manually on the video frame. When a vehicle moves from one region to another, it is marked as a lane change. At that moment, the vehicle's bounding box is analyzed for orange/amber pixel patterns to determine whether a turn signal was active.

- 🟢 Green bounding box → **Signal ON**  
- 🔴 Red bounding box → **Signal OFF**  

---

## Technologies

- [YOLOv8](https://github.com/ultralytics/ultralytics) — vehicle detection and tracking
- OpenCV — video processing, HSV color analysis
- NumPy — region geometry, pixel analysis

---

## Installation

```bash
pip install ultralytics opencv-python numpy
```

The `yolov8l.pt` model is downloaded automatically on first run.

---

## Usage

Press `Q` or `ESC` to exit.

