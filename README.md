# Lane-Change-Signal-Detection-with-Computer-Vision

Tracks vehicles on traffic camera footage and flags lane changes — with or without a turn signal.

![demo](demo.gif)

---

## How It Works

Lane regions are defined manually on the video frame. When a vehicle moves from one region to another, it is marked as a lane change. At that moment, the vehicle's bounding box is analyzed for orange/amber pixel patterns to determine whether a turn signal was active.

- **Signal ON** → Green bounding box
- **Signal OFF** → Red bounding box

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

Set the video path and lane regions at the top of `Lane-Car-Detection.py` according to your camera angle:

```python
kamera = cv2.VideoCapture('video.mp4')

regions = [
    np.array([...]).reshape((-1,1,2)),  # lane 1
    np.array([...]).reshape((-1,1,2)),  # lane 2
    np.array([...]).reshape((-1,1,2)),  # lane 3
]
```

Then run:

```bash
python Lane-Car-Detection.py
```

Press `Q` or `ESC` to exit.

---

## Parameters

| Parameter | Description |
|---|---|
| `HISTORY_LEN` | Number of frames kept in the signal history buffer |
| `ORANGE_MIN_PX` | Minimum orange pixels required to consider signal as active |
| `BLINK_TRANSITIONS` | Minimum on/off transitions to confirm blinking |
| `ETIKET_SURE` | How many frames the result label stays on screen |
