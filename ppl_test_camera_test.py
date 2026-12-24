#!/usr/bin/env python3
"""
ppl_test_camera_test.py — Experimental diagnostic pipeline that integrates
the existing camera-motion, object-motion and temporal-filter modules into
the pedestrian pose tracking loop WITHOUT changing any classification
thresholds or state-machine logic.

Verified against actual source:
  * backend/motion/camera_motion.py  (CameraMotionEstimator, CameraMotionResult)
  * backend/motion/object_motion.py  (ObjectMotionEstimator, ObjectMotionResult)
  * backend/motion/motion_filter.py  (TemporalMotionFilter, FilteredMotionResult)

Preserves the exact YOLO26-Pose + ByteTrack pipeline from ppl_test.py.
Preserves GaitTrack classification exactly as it appears in ppl_test.py.
Adds a diagnostic CSV and an annotated video side-by-side with the
existing GaitTrack labels.

Run from project root (BlindAssistv2/):

    python backend/ppl_test_camera_test.py --source data/test_videos/your_video.mp4

Outputs (derived from the input stem, next to the input file):

    <stem>_camera_test.mp4
    <stem>_camera_test_diag.csv

The existing ppl_test.py, main.py and motion/*.py files are NOT modified.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Import path — find backend/ on sys.path so both project and motion imports
# work regardless of CWD. Mirrors how main.py imports work.
# --------------------------------------------------------------------------- #
_THIS_DIR = Path(__file__).resolve().parent       # .../BlindAssistv2/backend
_PROJECT_ROOT = _THIS_DIR.parent                  # .../BlindAssistv2
for _p in (str(_PROJECT_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ultralytics import YOLO                       # noqa: E402

# Verified module imports — matches your source.
from backend.motion.camera_motion import (         # noqa: E402
    CameraMotionEstimator,
    CameraMotionResult,
)
from backend.motion.object_motion import (         # noqa: E402
    ObjectMotionEstimator,
    ObjectMotionResult,
)
from backend.motion.motion_filter import (         # noqa: E402
    TemporalMotionFilter,
    FilteredMotionResult,
)

# Reuse GaitTrack from ppl_test.py without modifying that file.
try:
    from backend.ppl_test import GaitTrack  # noqa: F401,E402
except Exception:  # pragma: no cover - fallback when running from backend/
    from ppl_test import GaitTrack  # noqa: F401,E402


# --------------------------------------------------------------------------- #
# Tunables
# --------------------------------------------------------------------------- #
# Matches ObjectMotionEstimator default max_age_frames. Used to decide when
# the temporal filter's per-track history is provably stale (estimator has
# forgotten the track, so it can no longer produce a fresh ObjectMotionResult).
OBJECT_MOTION_MAX_AGE_FRAMES = 30

# Track expiry for GaitTrack state (matches ppl_test.py behaviour).
TRACK_MAX_IDLE_SECONDS = 3.0

# Colours for annotation
LABEL_COLORS_BGR = {
    "MOVING":      (0, 220, 0),
    "NOT MOVING":  (0, 0, 220),
    "UNCERTAIN":   (0, 165, 255),
}
CAM_OK_COLOR   = (0, 255, 255)
CAM_BAD_COLOR  = (0, 0, 255)


# --------------------------------------------------------------------------- #
# TrackedObject shim
#
# Both motion modules read attributes off each tracked object:
#   CameraMotionEstimator  -> obj.bbox               (mask regions)
#   ObjectMotionEstimator  -> obj.track_id, obj.centroid,
#                             obj.frame_index, obj.timestamp, obj.class_name
#
# This shim mirrors the project's TrackedObject without importing it (which
# would pull in `supervision` unnecessarily). Attributes are slots to keep
# per-frame allocation cheap.
# --------------------------------------------------------------------------- #
class TrackedObjectShim:
    __slots__ = (
        "track_id", "class_name", "confidence",
        "bbox", "centroid", "frame_index", "timestamp",
    )

    def __init__(
        self,
        track_id: int,
        class_name: str,
        confidence: float,
        bbox,
        centroid,
        frame_index: int,
        timestamp: float,
    ):
        self.track_id = int(track_id)
        self.class_name = str(class_name)
        self.confidence = float(confidence)
        self.bbox = tuple(bbox)          # (x1, y1, x2, y2)
        self.centroid = tuple(centroid)  # (cx, cy)
        self.frame_index = int(frame_index)
        self.timestamp = float(timestamp)


# --------------------------------------------------------------------------- #
# Small format helpers
# --------------------------------------------------------------------------- #
def _fnum(value, fmt=".6f"):
    if value is None:
        return ""
    try:
        return format(float(value), fmt)
    except (TypeError, ValueError):
        return ""


def _fmt_bbox(bbox):
    if bbox is None:
        return ["", "", "", ""]
    try:
        return [f"{float(v):.3f}" for v in bbox]
    except (TypeError, ValueError):
        return ["", "", "", ""]


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def _draw_bbox_label(frame, bbox, text, color):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    ly = y1 - baseline - 4
    if ly - th < 0:
        ly = y1 + th + 4
    lx = max(0, x1)
    bg_x2 = min(frame.shape[1], lx + tw + 6)
    cv2.rectangle(frame, (lx, ly - th - 2), (bg_x2, ly + baseline),
                  color, -1)
    cv2.putText(frame, text, (lx + 3, ly), font, scale, (0, 0, 0),
                thickness, cv2.LINE_AA)


def _draw_camera_panel(frame, cam_result, live_fps):
    if (cam_result is not None
            and getattr(cam_result, "valid", False)
            and cam_result.camera_translation is not None):
        cam_dx, cam_dy = cam_result.camera_translation
        inliers = cam_result.num_inliers
        bg = cam_result.num_background_points
        ratio = inliers / bg if bg > 0 else 0.0
        lines = [
            f"FPS: {live_fps:5.1f}",
            f"CamMotion: OK  dx={cam_dx:+.2f} dy={cam_dy:+.2f}",
            f"  inliers={inliers}/{bg} ({ratio * 100:.1f}%)",
        ]
        color = CAM_OK_COLOR
    elif cam_result is not None:
        bg = getattr(cam_result, "num_background_points", 0)
        lines = [
            f"FPS: {live_fps:5.1f}",
            "CamMotion: N/A",
            f"  bg_points={bg}",
        ]
        color = CAM_BAD_COLOR
    else:
        lines = [f"FPS: {live_fps:5.1f}", "CamMotion: not run"]
        color = CAM_BAD_COLOR

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    pad = 8
    line_h = 18
    max_w = 0
    for line in lines:
        (w, _), _ = cv2.getTextSize(line, font, scale, thickness)
        max_w = max(max_w, w)
    pw = max_w + 2 * pad
    ph = len(lines) * line_h + 2 * pad
    x0, y0 = 10, 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph), (35, 35, 35), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, dst=frame)
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), color, 1)
    y = y0 + pad + line_h - 4
    for line in lines:
        cv2.putText(frame, line, (x0 + pad, y), font, scale,
                    (220, 220, 220), thickness, cv2.LINE_AA)
        y += line_h


# --------------------------------------------------------------------------- #
# Diagnostic CSV schema
# --------------------------------------------------------------------------- #
DIAG_FIELDS = [
    "frame_index", "timestamp_s", "track_id", "class_name",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "bbox_cx", "bbox_cy", "bbox_height",
    "gait_classification", "gait_vote_reason",
    "camera_valid", "camera_dx", "camera_dy",
    "camera_inliers", "camera_background_points", "camera_inlier_ratio",
    "raw_dx", "raw_dy", "raw_speed",
    "comp_valid", "comp_dx", "comp_dy", "comp_speed",
    "filtered_dx", "filtered_dy", "filtered_speed",
    "filter_history_length", "filter_ready",
    "no_object_motion_result", "no_filtered_result",
]


# --------------------------------------------------------------------------- #
# Main experimental loop
# --------------------------------------------------------------------------- #
def process_video(source: Path, model_path: str) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Video file not found: {source}")

    output_video = source.with_name(f"{source.stem}_camera_test.mp4")
    output_csv = source.with_name(f"{source.stem}_camera_test_diag.csv")

    model = YOLO(model_path)

    # ---- Existing motion modules ------------------------------------- #
    camera_motion = CameraMotionEstimator()                       # verified
    object_motion = ObjectMotionEstimator(max_age_frames=30)      # verified
    motion_filter = TemporalMotionFilter(                         # verified
        window_size=5,
        minimum_history=3,
        max_missing_frames=10,
    )

    # ---- Video IO ---------------------------------------------------- #
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
        print(f"[WARN] Invalid FPS from video; defaulting to {fps:.2f}.")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video dimensions: {width}x{height}")

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video writer for {output_video}")

    print(f"[INFO] Source      : {source}")
    print(f"[INFO] Model       : {model_path}")
    print(f"[INFO] Video       : {width}x{height} @ {fps:.2f} fps")
    print(f"[INFO] Output video: {output_video}")
    print(f"[INFO] Output CSV  : {output_csv}")

    # ---- Per-track state --------------------------------------------- #
    tracks: dict[int, GaitTrack] = {}
    prev_seen_frame: dict[int, int] = {}

    frame_index = 0
    start_time = time.perf_counter()
    last_fps_print = start_time

    csv_file = open(output_csv, mode="w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(DIAG_FIELDS)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Video-derived timestamp — never wall-clock.
            timestamp = frame_index / fps

            # Single pose tracking call per frame.
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
                classes=[0],
            )

            # Parse this frame's detections into our shim + keypoint store.
            current_tracked: list = []
            pose_by_tid: dict[int, dict] = {}

            if results and len(results) > 0:
                r0 = results[0]
                boxes = getattr(r0, "boxes", None)
                keypoints = getattr(r0, "keypoints", None)
                if boxes is not None and keypoints is not None:
                    try:
                        xyxy = boxes.xyxy.cpu().numpy()
                        ids = (boxes.id.cpu().numpy().astype(int)
                               if boxes.id is not None else None)
                        kp_xy_all = keypoints.xy.cpu().numpy()
                        kp_conf_attr = getattr(keypoints, "conf", None)
                        kp_conf_all = (kp_conf_attr.cpu().numpy()
                                       if kp_conf_attr is not None else None)
                    except Exception as exc:
                        print(f"[WARN] frame {frame_index}: "
                              f"failed to read model tensors: {exc}")
                        xyxy = None
                        ids = None

                    if (xyxy is not None and ids is not None
                            and kp_xy_all is not None):
                        for i in range(len(xyxy)):
                            tid = int(ids[i])
                            x1, y1, x2, y2 = (
                                float(xyxy[i][0]), float(xyxy[i][1]),
                                float(xyxy[i][2]), float(xyxy[i][3]),
                            )
                            bbox_h = max(1.0, y2 - y1)
                            cx = (x1 + x2) / 2.0
                            cy = (y1 + y2) / 2.0

                            # Shim provides .frame_index and .timestamp —
                            # both required by ObjectMotionEstimator.update().
                            obj = TrackedObjectShim(
                                track_id=tid,
                                class_name="person",
                                confidence=1.0,
                                bbox=(x1, y1, x2, y2),
                                centroid=(cx, cy),
                                frame_index=frame_index,
                                timestamp=timestamp,
                            )
                            current_tracked.append(obj)

                            kp_xy = np.asarray(kp_xy_all[i], dtype=np.float64)
                            if kp_conf_all is not None:
                                kp_conf = np.asarray(
                                    kp_conf_all[i], dtype=np.float64
                                ).reshape(-1)
                            else:
                                kp_conf = np.ones(
                                    kp_xy.shape[0], dtype=np.float64
                                )
                            pose_by_tid[tid] = {
                                "bbox": (x1, y1, x2, y2),
                                "bbox_h": bbox_h,
                                "cx": cx, "cy": cy,
                                "kp_xy": kp_xy, "kp_conf": kp_conf,
                            }

            # ---- GaitTrack update (unchanged logic) ------------------ #
            gait_records: dict[int, dict] = {}
            for tid, p in pose_by_tid.items():
                track = tracks.get(tid)
                if track is None:
                    track = GaitTrack(tid, fps=fps)
                    tracks[tid] = track

                prev_fi = prev_seen_frame.get(tid, -1)
                gap = (frame_index - prev_fi) if prev_fi >= 0 else -1
                if gap > 1:
                    if hasattr(track, "_reset_motion_baseline"):
                        track._reset_motion_baseline()
                    # Estimator has forgotten this track if gap exceeded its
                    # max_age_frames; the filter history for this tid is
                    # therefore stale and must be cleared before new data
                    # arrives, otherwise the next median mixes old and new.
                    if gap > OBJECT_MOTION_MAX_AGE_FRAMES:
                        try:
                            motion_filter.reset(tid)
                        except Exception as exc:
                            print(f"[WARN] motion_filter.reset({tid}) "
                                  f"failed: {exc}")
                prev_seen_frame[tid] = frame_index

                # GaitTrack.update() — try the v5 signature first,
                # fall back to the older signature without bbox_xyxy.
                try:
                    rec = track.update(
                        frame_index=frame_index,
                        timestamp=timestamp,
                        bbox_height=p["bbox_h"],
                        bbox_xyxy=p["bbox"],
                        kp_xy=p["kp_xy"],
                        kp_conf=p["kp_conf"],
                    )
                except TypeError:
                    rec = track.update(
                        frame_index=frame_index,
                        timestamp=timestamp,
                        bbox_height=p["bbox_h"],
                        kp_xy=p["kp_xy"],
                        kp_conf=p["kp_conf"],
                    )
                gait_records[tid] = rec

            # ---- Camera motion -------------------------------------- #
            try:
                cam_result: CameraMotionResult = camera_motion.update(
                    frame, current_tracked,
                )
            except Exception as exc:
                print(f"[WARN] camera_motion.update failed at frame "
                      f"{frame_index}: {exc}")
                cam_result = None

            # ---- Object motion (compensated) ------------------------ #
            try:
                object_motion_results = object_motion.update(
                    current_tracked,
                    cam_result,
                )
            except Exception as exc:
                print(f"[WARN] object_motion.update failed at frame "
                      f"{frame_index}: {exc}")
                object_motion_results = []

            om_by_tid: dict[int, ObjectMotionResult] = {
                int(r.track_id): r for r in (object_motion_results or [])
            }

            # ---- Temporal filter ------------------------------------ #
            try:
                filtered_results = motion_filter.update(
                    object_motion_results or [],
                )
            except Exception as exc:
                print(f"[WARN] motion_filter.update failed at frame "
                      f"{frame_index}: {exc}")
                filtered_results = []

            fm_by_tid: dict[int, FilteredMotionResult] = {
                int(r.track_id): r for r in (filtered_results or [])
            }

            # ---- Track age-out -------------------------------------- #
            active_tids = set(pose_by_tid.keys())
            for tid in list(tracks.keys()):
                if tid in active_tids:
                    continue
                prev_fi = prev_seen_frame.get(tid, -1)
                if prev_fi < 0:
                    continue
                if (frame_index - prev_fi) / fps > TRACK_MAX_IDLE_SECONDS:
                    del tracks[tid]
                    prev_seen_frame.pop(tid, None)
                    try:
                        motion_filter.reset(tid)
                    except Exception:
                        pass

            # ---- CSV rows + annotation ------------------------------ #
            counts = {"MOVING": 0, "NOT MOVING": 0, "UNCERTAIN": 0}

            for tid, p in pose_by_tid.items():
                x1, y1, x2, y2 = p["bbox"]
                gait_rec = gait_records.get(tid, {})
                gait_label = gait_rec.get("classification", "UNCERTAIN")
                gait_reason = gait_rec.get("classification_reason", "") or ""
                counts[gait_label] = counts.get(gait_label, 0) + 1

                om = om_by_tid.get(tid)
                fm = fm_by_tid.get(tid)

                cam_valid = bool(
                    cam_result is not None
                    and getattr(cam_result, "valid", False)
                )
                if cam_valid and cam_result.camera_translation is not None:
                    cam_dx = float(cam_result.camera_translation[0])
                    cam_dy = float(cam_result.camera_translation[1])
                else:
                    cam_dx = cam_dy = None
                cam_inliers = (int(cam_result.num_inliers)
                               if cam_result is not None else None)
                cam_bg = (int(cam_result.num_background_points)
                          if cam_result is not None else None)
                cam_ratio = (cam_inliers / cam_bg
                             if cam_inliers is not None
                             and cam_bg is not None and cam_bg > 0
                             else None)

                comp_valid = bool(
                    om is not None
                    and getattr(om, "camera_compensation_valid", False)
                )

                csv_writer.writerow([
                    frame_index,
                    f"{timestamp:.6f}",
                    tid,
                    "person",
                    *_fmt_bbox(p["bbox"]),
                    _fnum(p["cx"]),
                    _fnum(p["cy"]),
                    _fnum(p["bbox_h"]),
                    gait_label,
                    gait_reason,
                    int(cam_valid),
                    _fnum(cam_dx),
                    _fnum(cam_dy),
                    _fnum(cam_inliers, ".0f"),
                    _fnum(cam_bg, ".0f"),
                    _fnum(cam_ratio),
                    _fnum(getattr(om, "observed_dx", None)) if om else "",
                    _fnum(getattr(om, "observed_dy", None)) if om else "",
                    _fnum(getattr(om, "observed_speed", None)) if om else "",
                    int(comp_valid),
                    _fnum(getattr(om, "compensated_dx", None)) if om else "",
                    _fnum(getattr(om, "compensated_dy", None)) if om else "",
                    _fnum(getattr(om, "compensated_speed", None)) if om else "",
                    _fnum(getattr(fm, "filtered_dx", None)) if fm else "",
                    _fnum(getattr(fm, "filtered_dy", None)) if fm else "",
                    _fnum(getattr(fm, "filtered_speed", None)) if fm else "",
                    int(getattr(fm, "history_length", 0)) if fm else 0,
                    int(bool(getattr(fm, "filter_ready", False)))
                    if fm else 0,
                    0 if om is not None else 1,
                    0 if fm is not None else 1,
                ])

                # ---- Annotation ---- #
                g_color = LABEL_COLORS_BGR.get(gait_label, (255, 255, 255))
                _draw_bbox_label(
                    frame, p["bbox"],
                    f"ID {tid} | {gait_label}", g_color,
                )

                if comp_valid and fm is not None \
                        and getattr(fm, "filtered_speed", None) is not None:
                    comp_text = f"comp_v={fm.filtered_speed:.3f} bh/s"
                    comp_color = CAM_OK_COLOR
                elif comp_valid and om is not None \
                        and getattr(om, "compensated_speed", None) is not None:
                    comp_text = f"comp={om.compensated_speed:.3f}"
                    comp_color = CAM_OK_COLOR
                elif om is not None:
                    comp_text = "comp=N/A"
                    comp_color = CAM_BAD_COLOR
                else:
                    comp_text = "comp=not_run"
                    comp_color = CAM_BAD_COLOR

                cv2.putText(
                    frame, comp_text,
                    (int(x1), int(min(frame.shape[0] - 6, y2 + 16))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    comp_color, 1, cv2.LINE_AA,
                )

            # ---- Diagnostic panels ---------------------------------- #
            elapsed = time.perf_counter() - start_time
            live_fps = ((frame_index + 1) / elapsed) if elapsed > 0 else 0.0
            _draw_camera_panel(frame, cam_result, live_fps)

            panel_lines = [
                f"Tracked: {len(pose_by_tid)}",
                f"MOVING: {counts['MOVING']}",
                f"NOT MOVING: {counts['NOT MOVING']}",
                f"UNCERTAIN: {counts['UNCERTAIN']}",
            ]
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.5
            pad = 8
            line_h = 18
            x0, y0 = 10, 90
            pw = 190
            ph = len(panel_lines) * line_h + 2 * pad
            overlay = frame.copy()
            cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph),
                          (35, 35, 35), -1)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, dst=frame)
            cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph),
                          (120, 120, 120), 1)
            y = y0 + pad + line_h - 4
            for line in panel_lines:
                cv2.putText(frame, line, (x0 + pad, y),
                            font, scale, (220, 220, 220), 1, cv2.LINE_AA)
                y += line_h

            writer.write(frame)
            frame_index += 1

            now = time.perf_counter()
            if now - last_fps_print >= 2.0:
                last_fps_print = now
                print(f"[INFO] frame={frame_index} fps={live_fps:.1f} "
                      f"tracks={len(pose_by_tid)} "
                      f"cam_valid={bool(cam_result and cam_result.valid)} "
                      f"moving={counts['MOVING']} "
                      f"static={counts['NOT MOVING']} "
                      f"uncertain={counts['UNCERTAIN']}")

    finally:
        cap.release()
        writer.release()
        csv_file.close()

    total_elapsed = time.perf_counter() - start_time
    avg_fps = frame_index / total_elapsed if total_elapsed > 0 else 0.0
    print(f"[DONE] {frame_index} frames in {total_elapsed:.1f}s "
          f"({avg_fps:.1f} fps avg)")
    print(f"[DONE] Video: {output_video}")
    print(f"[DONE] CSV  : {output_csv}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnostic camera-motion + object-motion experiment "
                    "for pedestrian pose tracking."
    )
    parser.add_argument("--source", required=True, type=str,
                        help="Path to the input test video.")
    parser.add_argument("--model", default="yolo26n-pose.pt", type=str,
                        help="YOLO26 pose model path "
                             "(default: yolo26n-pose.pt).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_video(Path(args.source), args.model)


if __name__ == "__main__":
    main()