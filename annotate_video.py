#!/usr/bin/env python3
"""
annotate_video.py — Standalone YOLO detection + ByteTrack tracking and
annotation script for BlindAssistv2.

Runs the existing YOLO detection model (models/yolo26n.pt) together with
Ultralytics' built-in ByteTrack tracker on every frame of a video, draws
each person's bounding box, class label, confidence score and tracking
ID, and saves the annotated output. No pose, no optical flow, no camera
motion, no IMU, no gait, no ground motion — just detection, tracking,
and drawing.

Only COCO class 0 (person) is detected and tracked (classes=[0]). The
tracker therefore only ever produces person tracks.

Person identities (ByteTrack tracking IDs) are assigned by Ultralytics'
ByteTrack implementation across frames as long as the tracker state
persists between calls (persist=True). Tracking IDs are NOT guaranteed
to survive long occlusions or tracking failures — ByteTrack may drop a
track after a gap or reassign a new ID when a person re-enters the
scene. This is expected behaviour of any online tracker and is not
corrected in this script.

Run from the BlindAssistv2 project root:

    python annotate_video.py

or with custom paths by editing the settings block at the top of the file.

Press Q (or q) during the preview to stop early; the output file is still
saved up to the point of interruption.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator


# --------------------------------------------------------------------- #
# Editable settings
# --------------------------------------------------------------------- #
# Input / output paths. Relative paths are resolved against the current
# working directory (the project root when running from there).
INPUT_VIDEO = (
    r"C:\CourseWork\4th Year\Sem 8\Project work\BlindAssistv2"
    r"\datasets\ADVIO\advio-22\trimmed_segment\iphone\frames.mov"
)

OUTPUT_VIDEO = (
    r"C:\CourseWork\4th Year\Sem 8\Project work\BlindAssistv2"
    r"\datasets\ADVIO\advio-22\trimmed_segment\iphone\frames_annotated.mp4"
)

# Same detection model used by BlindAssistv2's main pipeline.
MODEL_PATH = "models/yolo26n.pt"

# Detection tuning — matches the model's usual defaults.
CONFIDENCE_THRESHOLD = 0.25
IMGSZ = 640

# Device selection:
#   None        -> Ultralytics auto-selects CUDA if available, else CPU.
#   "cpu"       -> force CPU.
#   "cuda:0"    -> force a specific CUDA device.
DEVICE = None

# COCO class id for "person". Restricting detection + tracking to this
# class means every track in the output corresponds to a person.
PERSON_CLASS_ID = 0

# Ultralytics tracker config. Uses the built-in ByteTrack tracker
# bundled with the ultralytics package
# (ultralytics/cfg/trackers/bytetrack.yaml).
TRACKER_CONFIG = "bytetrack.yaml"

# Box and label colours (BGR). Applied uniformly to every person track.
BOX_COLOR = (0, 255, 0)   # green
TEXT_COLOR = (0, 0, 0)    # black — readable against the green box

# Display the annotated video in a window while processing.
# When False, the script runs headless and only saves the output file.
SHOW_PREVIEW = True
PREVIEW_WINDOW_NAME = "annotate_video"
# --------------------------------------------------------------------- #


def main() -> int:
    input_path = Path(INPUT_VIDEO)
    output_path = Path(OUTPUT_VIDEO)
    model_path = Path(MODEL_PATH)

    if not input_path.is_file():
        print(f"ERROR: input video not found: {input_path}")
        return 1
    if not model_path.is_file():
        print(f"ERROR: model not found: {model_path}")
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Input video : {input_path}")
    print(f"[INFO] Output video: {output_path}")
    print(f"[INFO] Model       : {model_path}")
    print(f"[INFO] Tracker     : {TRACKER_CONFIG} (ByteTrack)")
    print(f"[INFO] Classes     : [{PERSON_CLASS_ID}] (person)")

    # ---- Load YOLO model once ----
    t0 = time.time()
    model = YOLO(str(model_path))
    print(f"[INFO] Model loaded in {time.time() - t0:.2f} s")

    if DEVICE is None:
        print(
            "[INFO] Device      : auto "
            "(CUDA if available, else CPU)"
        )
    else:
        print(f"[INFO] Device      : {DEVICE}")

    # ---- Open input video ----
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"ERROR: cannot open input video: {input_path}")
        return 1

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    # Guard against NaN and non-positive values.
    if not src_fps or src_fps <= 0 or not (src_fps == src_fps):
        src_fps = 30.0
        print(f"[WARN] Invalid FPS from video; defaulting to {src_fps}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        print(f"ERROR: invalid video dimensions: {width}x{height}")
        return 1

    print(f"[INFO] Source FPS  : {src_fps:.2f}")
    print(f"[INFO] Resolution  : {width}x{height}")
    print(f"[INFO] Conf thresh : {CONFIDENCE_THRESHOLD}")
    print(f"[INFO] imgsz       : {IMGSZ}")
    print(f"[INFO] Preview     : {'on' if SHOW_PREVIEW else 'off'}")

    # ---- Open output writer (same resolution + FPS as input) ----
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path), fourcc, float(src_fps), (width, height)
    )
    if not writer.isOpened():
        cap.release()
        print(f"ERROR: cannot open output writer: {output_path}")
        return 1

    # ---- Frame loop ----
    frame_count = 0
    total_detections = 0
    tracked_frames = 0
    start_time = time.perf_counter()
    interrupted = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # ---- YOLO detection + ByteTrack tracking ----
            # persist=True keeps the tracker's internal state between
            # calls so tracking IDs are stable across frames.
            # classes=[0] restricts both detection and tracking to the
            # COCO "person" class.
            results = model.track(
                frame,
                persist=True,
                tracker=TRACKER_CONFIG,
                classes=[PERSON_CLASS_ID],
                verbose=False,
                conf=CONFIDENCE_THRESHOLD,
                imgsz=IMGSZ,
                device=DEVICE,
            )

            # ---- Annotate the frame ----
            # Ultralytics' Annotator is used to draw each box with an
            # explicitly constructed label that includes the ByteTrack
            # tracking ID when it is available. result.plot() is not
            # relied upon for ID rendering because its ID-display
            # behaviour depends on the installed Ultralytics version.
            # result.boxes.id is the actual tracking output, so the ID
            # shown here is the real ByteTrack ID.
            annotated = frame
            if results and len(results) > 0:
                result = results[0]
                boxes = result.boxes
                names = result.names

                if boxes is not None and len(boxes) > 0:
                    # Batched CPU transfers: a handful of small tensor
                    # copies per frame instead of one per detection. On
                    # CUDA this keeps GPU synchronisation overhead
                    # minimal.
                    xyxy = boxes.xyxy.cpu().numpy()
                    cls_arr = boxes.cls.cpu().numpy().astype(int)
                    conf_arr = boxes.conf.cpu().numpy()
                    if boxes.id is not None:
                        id_arr = boxes.id.cpu().numpy().astype(int)
                    else:
                        # Tracker hasn't produced IDs for this frame's
                        # detections (very first frame, or the tracker
                        # is still warming up). Draw boxes and conf
                        # without fabricating an ID.
                        id_arr = None

                    annotator = Annotator(frame)

                    frame_detections = int(len(xyxy))
                    total_detections += frame_detections
                    if id_arr is not None and frame_detections > 0:
                        tracked_frames += 1

                    # Normalise names to a dict for uniform lookup
                    # across Ultralytics versions.
                    if not isinstance(names, dict):
                        names = {i: n for i, n in enumerate(names)}

                    for i in range(frame_detections):
                        x1, y1, x2, y2 = xyxy[i].tolist()
                        c = int(cls_arr[i])
                        cf = float(conf_arr[i])
                        class_name = names.get(c, str(c))

                        if id_arr is not None:
                            label = (
                                f"ID {int(id_arr[i])} "
                                f"{class_name} {cf:.2f}"
                            )
                        else:
                            label = f"{class_name} {cf:.2f}"

                        annotator.box_label(
                            (x1, y1, x2, y2),
                            label,
                            color=BOX_COLOR,
                            txt_color=TEXT_COLOR,
                        )

                    annotated = annotator.result()

            # Defensive resize: Annotator returns an image at the same
            # resolution it was constructed with, so this should not
            # fire. Guard against any version that resizes.
            if (
                annotated.shape[0] != height
                or annotated.shape[1] != width
            ):
                annotated = cv2.resize(
                    annotated, (width, height),
                    interpolation=cv2.INTER_LINEAR,
                )

            writer.write(annotated)
            frame_count += 1

            if SHOW_PREVIEW:
                cv2.imshow(PREVIEW_WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    print(
                        "[INFO] Preview interrupted by user; stopping."
                    )
                    interrupted = True
                    break
    finally:
        cap.release()
        writer.release()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time
    avg_fps = (frame_count / elapsed) if elapsed > 0 else 0.0

    print("=" * 56)
    print(f"[DONE] Processed frames : {frame_count}")
    print(f"[DONE] Elapsed time     : {elapsed:.2f} s")
    print(f"[DONE] Average proc FPS : {avg_fps:.2f}")
    print(f"[DONE] Total detections : {total_detections}")
    print(f"[DONE] Frames with IDs  : {tracked_frames}")
    print(f"[DONE] Output video     : {output_path}")
    if interrupted:
        print(
            "[DONE] Stopped early — the output contains only the "
            "frames processed before interruption."
        )
    print("=" * 56)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())