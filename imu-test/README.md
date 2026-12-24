# BlindAssist — first distance experiment (uncalibrated)

This is a controlled, first-pass experiment. It estimates the horizontal distance to a point on the floor using:
- camera height above the floor,
- an approximate vertical camera field of view (FOV),
- camera downward pitch,
- the pixel where the object's base touches the floor.

**No camera calibration is performed in this version.** The FOV is an approximation, so results are exploratory, not validated metric measurements. Do not describe them as accurate until tested against ground truth and repeated after camera calibration.

## Dataset to collect

For the first run, use **the same object in all 3 images**, at three different measured distances (for example 1.5 m, 2.0 m, 2.5 m). Keep:
- the same phone, rear main camera, 1x zoom, resolution and portrait/landscape orientation;
- the same camera height and phone pitch;
- the same flat floor and object;
- the object fully visible, with its base touching the floor.

Measure horizontal distance from the point directly below the camera lens to the object's floor-contact point. Record camera height from floor to lens.

Take one image per distance. Keep the phone still. Export phyphox accelerometer and gyroscope data for each trial into `dataset/sensors/`. The current script does not yet parse sensor exports; we'll inspect the CSV format and add the correct sensor-to-camera orientation conversion once you provide a sample export. For now, enter the camera's downward pitch in the script prompt (degrees).

## Install

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/estimate_distance.py
```

The script asks for image path, camera height, approximate vertical FOV, and downward pitch. It opens the image; click the point where the object's base touches the floor, then press Enter. It prints the estimated distance and lets you compare it with the manually measured distance.

## Important geometry

The script uses a pinhole-camera approximation:
- focal length in pixels is estimated from the supplied vertical FOV;
- the selected pixel determines the ray's angle relative to the optical axis;
- camera pitch and camera height determine the ground-plane intersection.

The estimate is only valid when the selected point lies on the same flat floor plane. It is sensitive to FOV error, pitch error, lens distortion, and choosing the wrong contact pixel.
