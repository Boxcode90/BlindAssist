#!/usr/bin/env python3
"""
Standalone real-video validation runner for Phase 2 (diagnostic only).

Runs the existing detection / tracking / camera-motion / object-motion /
optical-flow modules on one video, evaluates the standalone Phase 2
parallax and flow-confidence modules on real data, and writes:

    data/logs/_phase2_validation/<run_name>/phase2_validation_frames.csv
    data/logs/_phase2_validation/<run_name>/phase2_validation_summary.json
    data/logs/_phase2_validation/<run_name>/annotated.mp4

Does NOT modify main.py, any Phase 1 module, any test, or any existing CSV.
Refuses to run if the per-video output directory already exists; use
`--run-name` to select a fresh subdirectory.

Usage:
    # Full video, headless, annotation saved to disk
    python backend/tools/validate_phase2.py `
        --video data/test_videos/moving_cam_static_scene.mp4

    # Live preview while processing (press q to stop early)
    python backend/tools/validate_phase2.py `
        --video data/test_videos/moving_cam_static_scene.mp4 --display

    # Process only the first 30 frames (explicit smoke test)
    python backend/tools/validate_phase2.py `
        --video data/test_videos/moving_cam_static_scene.mp4 --max-frames 30

    # Run again without deleting the previous output
    python backend/tools/validate_phase2.py `
        --video data/test_videos/moving_cam_static_scene.mp4 --run-name run2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# backend/ must be on sys.path so `detection.*`, `motion.*`, `input.*`
# resolve exactly the way they do for backend/main.py.
# --------------------------------------------------------------------------- #
_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from detection.detector import ObjectDetector  # noqa: E402
from detection.tracker import ByteTrackTracker  # noqa: E402
from motion.camera_motion import CameraMotionEstimator  # noqa: E402
from motion.object_motion import ObjectMotionEstimator  # noqa: E402
from motion.object_optical_flow import ObjectOpticalFlowEstimator  # noqa: E402
from motion.depth_estimation import estimate_depth  # noqa: E402
from motion.parallax import compensate as parallax_compensate  # noqa: E402
from motion.cue_confidences import (  # noqa: E402
    compute_flow_confidence,
    compute_consistency_factor,
)


# --------------------------------------------------------------------------- #
# Engineering-choice dominant-direction function (unchanged).
# --------------------------------------------------------------------------- #
def _vector_sum_dominant_direction(flow_x, flow_y):
    sx = float(np.sum(flow_x))
    sy = float(np.sum(flow_y))
    if not (math.isfinite(sx) and math.isfinite(sy)):
        return None
    if abs(sx) < 1e-12 and abs(sy) < 1e-12:
        return None
    return (sx, sy)


# --------------------------------------------------------------------------- #
# CSV schema (unchanged from the previous runner).
# --------------------------------------------------------------------------- #
CSV_COLUMNS = [
    "frame_index", "timestamp",
    "n_detections", "n_tracked_objects",
    "track_id", "class_name",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "centroid_x", "centroid_y",
    "camera_valid", "camera_dx", "camera_dy",
    "camera_num_inliers", "camera_num_background_points",
    "camera_homography_available",
    "has_object_motion",
    "observed_dx", "observed_dy", "observed_speed",
    "phase1_valid",
    "phase1_dx", "phase1_dy", "phase1_speed",
    "depth",
    "parallax_valid", "parallax_method", "parallax_factor",
    "parallax_dx", "parallax_dy", "parallax_speed",
    "flow_available",
    "flow_median_dx", "flow_median_dy",
    "flow_median_magnitude", "flow_mean_magnitude",
    "flow_pixel_count",
    "roi_flow_available",
    "flow_confidence_available", "flow_confidence",
    "flow_consistency_factor",
    "position_confidence_available", "position_confidence",
    "position_confidence_unavailable_reason",
]


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def _fmt(x):
    """Format a finite float for CSV. None / NaN / Inf -> empty."""
    if x is None:
        return ""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(f):
        return ""
    return f"{f:.6f}"


def _safe_hypot(dx, dy):
    if dx is None or dy is None:
        return None
    try:
        h = math.hypot(float(dx), float(dy))
    except (TypeError, ValueError):
        return None
    return h if math.isfinite(h) else None


def _fmt_annot(value, ndigits=2):
    """For on-frame text: 'N/A' for None/NaN/Inf, else the number."""
    if value is None:
        return "N/A"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(f):
        return "N/A"
    return f"{f:.{ndigits}f}"


def _resize_for_display(frame, max_width=1280, max_height=800):
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return frame
    scale = min(max_width / w, max_height / h, 1.0)
    if scale >= 1.0:
        return frame
    return cv2.resize(
        frame, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


# --------------------------------------------------------------------------- #
# Annotation
# --------------------------------------------------------------------------- #
def _draw_annotations(
    frame,
    detections,
    tracked_objects,
    motion_by_tid,
    parallax_by_tid,
    cam_result,
    cam_dx,
    cam_dy,
    frame_index,
    total_frames_reported,
    fps,
):
    """
    Draw on a copy of the frame:
      - raw YOLO detections: thin cyan rectangles (no label)
      - tracked objects: thick green rectangle + label with ID, class, conf
      - per-track motion line: raw / phase1 / phase2 speeds, N/A for missing
      - top-left camera-motion status
      - top-right frame counter
    Returns the annotated frame.
    """
    canvas = frame.copy()

    # --- Raw detections (thin cyan) -------------------------------------
    for det in detections:
        try:
            x1, y1, x2, y2 = (int(round(v)) for v in det["bbox"])
        except Exception:
            continue
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 0), 1)

    # --- Tracked objects (thick green) with labels -----------------------
    for obj in tracked_objects:
        try:
            x1, y1, x2, y2 = (int(round(v)) for v in obj.bbox)
        except Exception:
            continue

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = (
            f"ID {obj.track_id} | {obj.class_name} | {obj.confidence:.2f}"
        )
        (tw, th), base = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            canvas,
            (x1, max(0, y1 - th - base - 2)),
            (x1 + tw + 2, y1),
            (0, 255, 0),
            -1,
        )
        cv2.putText(
            canvas, label, (x1 + 1, y1 - base - 1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )

        # Motion line: raw / phase1 / phase2 with N/A for missing.
        m = motion_by_tid.get(obj.track_id)
        par = parallax_by_tid.get(obj.track_id)

        raw_v = m.observed_speed if m is not None else None

        if m is not None and m.camera_compensation_valid:
            phase1_v = m.compensated_speed
        else:
            phase1_v = None

        if par is not None and par.valid:
            phase2_v = _safe_hypot(par.compensated_dx, par.compensated_dy)
        else:
            phase2_v = None

        motion_line = (
            f"raw={_fmt_annot(raw_v)} "
            f"p1={_fmt_annot(phase1_v)} "
            f"p2={_fmt_annot(phase2_v)}"
        )
        cv2.putText(
            canvas, motion_line, (x1, min(canvas.shape[0] - 4, y2 + 14)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA,
        )

    # --- Camera-motion status (top-left) ---------------------------------
    if cam_result is not None and cam_result.valid:
        cam_label = (
            f"Camera OK | dx={_fmt_annot(cam_dx)} dy={_fmt_annot(cam_dy)} "
            f"| inl={cam_result.num_inliers}/{cam_result.num_background_points}"
        )
        cam_color = (0, 255, 255)
    else:
        cam_label = (
            f"Camera N/A | bg_pts="
            f"{cam_result.num_background_points if cam_result else 0}"
        )
        cam_color = (0, 0, 255)

    cv2.putText(
        canvas, cam_label, (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, cam_color, 2, cv2.LINE_AA,
    )

    # --- Frame counter (top-right) ---------------------------------------
    if total_frames_reported and total_frames_reported > 0:
        counter = f"frame {frame_index} / {total_frames_reported} (fps={fps:.1f})"
    else:
        counter = f"frame {frame_index} (fps={fps:.1f})"
    (cw, ch), _ = cv2.getTextSize(counter, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(
        canvas, counter, (canvas.shape[1] - cw - 10, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
    )

    return canvas


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="Phase 2 real-video diagnostic runner."
    )
    parser.add_argument(
        "--video",
        default="data/test_videos/moving_cam_static_scene.mp4",
        help="Path to the input video.",
    )
    parser.add_argument(
        "--model", default="models/yolov8n.pt",
        help="YOLO weights path.",
    )
    parser.add_argument(
        "--output-root", default="data/logs/_phase2_validation",
        help="Root for diagnostic outputs.",
    )
    parser.add_argument(
        "--run-name", default=None,
        help=(
            "Name of the per-video output subdirectory. Defaults to the "
            "video stem. Use this to run twice without deleting the "
            "previous output."
        ),
    )
    parser.add_argument(
        "--max-frames", type=int, default=0,
        help=(
            "Process at most N frames. 0 (the default) means process the "
            "entire video. Any other value is an explicit limit."
        ),
    )
    parser.add_argument(
        "--display", action="store_true",
        help=(
            "Show annotated frames in a live OpenCV window while "
            "processing. Press q to stop early. The runner works headlessly "
            "without this flag."
        ),
    )
    parser.add_argument(
        "--no-video", action="store_true",
        help="Skip writing the annotated MP4 (CSV and JSON still written).",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.is_file():
        print(f"ERROR: video not found: {video_path}")
        sys.exit(1)

    stem = video_path.stem
    run_name = args.run_name if args.run_name else stem

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = output_root / run_name
    if output_dir.exists():
        print(f"ERROR: output directory already exists; refusing to overwrite: {output_dir}")
        print("Options:")
        print("  - pass --run-name <new_name> to write into a fresh subdirectory")
        print("  - pass --output-root <other_root> to write elsewhere")
        print("  - delete the existing directory if you are sure")
        sys.exit(2)
    output_dir.mkdir()

    csv_path = output_dir / "phase2_validation_frames.csv"
    summary_path = output_dir / "phase2_validation_summary.json"
    video_out_path = output_dir / "annotated.mp4"

    # ------------------------------------------------------------------ #
    # Video probe
    # ------------------------------------------------------------------ #
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: cv2 could not open video: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    print(f"Video: {video_path}")
    print(f"  fps={fps:.3f}  reported_frame_count={total_frames}  size={width}x{height}")
    print(f"  output directory: {output_dir}")
    print(f"  max_frames argument: "
          f"{'all frames' if args.max_frames == 0 else args.max_frames}")
    print(f"  display: {'on' if args.display else 'off'}")

    # ------------------------------------------------------------------ #
    # One instance of each stateful module for THIS video
    # ------------------------------------------------------------------ #
    detector = ObjectDetector(str(args.model))
    tracker = ByteTrackTracker(
        class_names=detector.model.names,
        frame_rate=int(round(fps)) or 30,
    )
    camera_motion = CameraMotionEstimator()
    object_motion = ObjectMotionEstimator(max_age_frames=30)
    optical_flow = ObjectOpticalFlowEstimator(return_roi_flow=True)

    # ------------------------------------------------------------------ #
    # Video writer
    # ------------------------------------------------------------------ #
    writer = None
    writer_opened = False
    frames_written = 0

    if not args.no_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(video_out_path), fourcc, fps if fps > 0 else 30.0,
            (width, height),
        )
        if not writer.isOpened():
            print(f"WARNING: could not open video writer for {video_out_path}")
            print("         annotation output will be skipped for this run.")
            writer = None
        else:
            writer_opened = True

    # ------------------------------------------------------------------ #
    # Aggregates for the summary
    # ------------------------------------------------------------------ #
    stats = {
        "video_path": str(video_path),
        "video_stem": stem,
        "run_name": run_name,
        "fps": float(fps),
        "reported_frame_count": total_frames,
        "width": width,
        "height": height,
        "frames_processed": 0,
        "frames_with_detections": 0,
        "frames_with_tracks": 0,
        "frames_with_valid_camera": 0,
        "rows_total": 0,
        "rows_with_object_motion": 0,
        "rows_phase1_valid": 0,
        "rows_parallax_valid": 0,
        "rows_parallax_method_homography": 0,
        "rows_parallax_method_translation": 0,
        "rows_parallax_method_invalid": 0,
        "rows_roi_flow_available": 0,
        "rows_flow_confidence_available": 0,
        "rows_position_confidence_available": 0,
        "unique_track_ids": set(),
        "observed_speed_values": [],
        "phase1_speed_values": [],
        "parallax_speed_values": [],
        "flow_confidence_values": [],
        "notes": [],
        "early_stop": False,
        "max_frames_argument": args.max_frames,
        "display_enabled": bool(args.display),
        "video_output_requested": not args.no_video,
    }

    # ------------------------------------------------------------------ #
    # Frame loop
    # ------------------------------------------------------------------ #
    csv_f = open(csv_path, "w", newline="")
    writer_csv = csv.writer(csv_f)
    writer_csv.writerow(CSV_COLUMNS)

    exit_code = 0
    try:
        frame_index = -1
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_index += 1
            if args.max_frames and frame_index >= args.max_frames:
                break

            timestamp = frame_index / fps
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            detections = detector.detect(frame)
            tracked_objects = tracker.update(
                detections=detections,
                frame_index=frame_index,
                timestamp=timestamp,
            )
            cam_result = camera_motion.update(frame, tracked_objects, gray=gray)
            motion_results = object_motion.update(tracked_objects, cam_result)
            flow_results = optical_flow.update(
                frame, tracked_objects, frame_index, timestamp, gray=gray,
            )

            stats["frames_processed"] += 1
            if detections:
                stats["frames_with_detections"] += 1
            if tracked_objects:
                stats["frames_with_tracks"] += 1
            if cam_result.valid:
                stats["frames_with_valid_camera"] += 1

            motion_by_tid = {m.track_id: m for m in motion_results}
            flow_by_tid = {f.track_id: f for f in flow_results}

            cam_dx = (
                cam_result.camera_translation[0]
                if cam_result.camera_translation else None
            )
            cam_dy = (
                cam_result.camera_translation[1]
                if cam_result.camera_translation else None
            )
            cam_h_avail = 1 if cam_result.homography is not None else 0

            # ---------- Per-track rows and per-track parallax ----------
            parallax_by_tid = {}
            for obj in tracked_objects:
                stats["rows_total"] += 1
                stats["unique_track_ids"].add(int(obj.track_id))

                m = motion_by_tid.get(obj.track_id)
                fl = flow_by_tid.get(obj.track_id)
                depth = estimate_depth(obj.bbox, width, height)

                # --- Phase 1 ---
                if m is not None:
                    stats["rows_with_object_motion"] += 1
                    observed_dx = m.observed_dx
                    observed_dy = m.observed_dy
                    observed_speed = m.observed_speed
                    stats["observed_speed_values"].append(observed_speed)
                    if m.camera_compensation_valid:
                        phase1_valid = 1
                        phase1_dx = m.compensated_dx
                        phase1_dy = m.compensated_dy
                        phase1_speed = m.compensated_speed
                        stats["rows_phase1_valid"] += 1
                        if phase1_speed is not None:
                            stats["phase1_speed_values"].append(phase1_speed)
                    else:
                        phase1_valid = 0
                        phase1_dx = phase1_dy = phase1_speed = None
                else:
                    observed_dx = observed_dy = observed_speed = None
                    phase1_valid = 0
                    phase1_dx = phase1_dy = phase1_speed = None

                # --- Phase 2 parallax ---
                par = None
                if m is not None:
                    try:
                        par = parallax_compensate(
                            m.previous_centroid,
                            m.current_centroid,
                            depth,
                            cam_result,
                        )
                    except Exception as exc:  # noqa: BLE001
                        stats["notes"].append(
                            f"parallax_compensate raised at frame "
                            f"{frame_index} track {obj.track_id}: {exc!r}"
                        )
                        par = None

                if par is not None:
                    parallax_by_tid[obj.track_id] = par

                if par is not None and par.valid:
                    parallax_valid = 1
                    parallax_method = par.method
                    parallax_factor = par.parallax_factor
                    parallax_dx = par.compensated_dx
                    parallax_dy = par.compensated_dy
                    parallax_speed = _safe_hypot(parallax_dx, parallax_dy)
                    stats["rows_parallax_valid"] += 1
                    if parallax_method == "homography":
                        stats["rows_parallax_method_homography"] += 1
                    elif parallax_method == "translation":
                        stats["rows_parallax_method_translation"] += 1
                    if parallax_speed is not None:
                        stats["parallax_speed_values"].append(parallax_speed)
                else:
                    parallax_valid = 0
                    parallax_method = par.method if par is not None else ""
                    parallax_factor = par.parallax_factor if par is not None else None
                    parallax_dx = parallax_dy = parallax_speed = None
                    stats["rows_parallax_method_invalid"] += 1

                # --- Optical flow ---
                if fl is not None:
                    flow_available = 1
                    flow_median_dx = fl.median_flow_dx
                    flow_median_dy = fl.median_flow_dy
                    flow_median_mag = fl.median_flow_magnitude
                    flow_mean_mag = fl.mean_flow_magnitude
                    flow_pixels = fl.flow_pixel_count
                    roi_flow_available = 1 if fl.roi_flow_x is not None else 0
                    if roi_flow_available:
                        stats["rows_roi_flow_available"] += 1
                else:
                    flow_available = 0
                    flow_median_dx = flow_median_dy = None
                    flow_median_mag = flow_mean_mag = None
                    flow_pixels = None
                    roi_flow_available = 0

                # --- Flow confidence (engineering-choice direction) ---
                flow_conf_available = 0
                flow_conf = None
                consistency = None
                if (
                    fl is not None
                    and fl.roi_flow_x is not None
                    and math.isfinite(fl.mean_flow_magnitude)
                    and math.isfinite(depth)
                ):
                    try:
                        consistency = compute_consistency_factor(
                            fl.roi_flow_x,
                            fl.roi_flow_y,
                            _vector_sum_dominant_direction,
                        )
                    except Exception:  # noqa: BLE001
                        consistency = None
                    if consistency is not None:
                        fc_res = compute_flow_confidence(
                            fl.mean_flow_magnitude, consistency, depth,
                        )
                        if fc_res.valid:
                            flow_conf = fc_res.flow_confidence
                            flow_conf_available = 1
                            stats["rows_flow_confidence_available"] += 1
                            if flow_conf is not None:
                                stats["flow_confidence_values"].append(flow_conf)

                # --- Position confidence: not computed ---
                position_conf_available = 0
                position_conf = None
                position_reason = (
                    "paper does not define sensitivity_factor(depth); "
                    "cannot be computed faithfully"
                )

                # --- Write row ---
                writer_csv.writerow([
                    frame_index, _fmt(timestamp),
                    len(detections), len(tracked_objects),
                    int(obj.track_id), obj.class_name,
                    _fmt(obj.bbox[0]), _fmt(obj.bbox[1]),
                    _fmt(obj.bbox[2]), _fmt(obj.bbox[3]),
                    _fmt(obj.centroid[0]), _fmt(obj.centroid[1]),
                    int(cam_result.valid), _fmt(cam_dx), _fmt(cam_dy),
                    cam_result.num_inliers, cam_result.num_background_points,
                    cam_h_avail,
                    int(m is not None),
                    _fmt(observed_dx), _fmt(observed_dy), _fmt(observed_speed),
                    phase1_valid,
                    _fmt(phase1_dx), _fmt(phase1_dy), _fmt(phase1_speed),
                    _fmt(depth),
                    parallax_valid, parallax_method, _fmt(parallax_factor),
                    _fmt(parallax_dx), _fmt(parallax_dy), _fmt(parallax_speed),
                    flow_available,
                    _fmt(flow_median_dx), _fmt(flow_median_dy),
                    _fmt(flow_median_mag), _fmt(flow_mean_mag),
                    flow_pixels if flow_pixels is not None else "",
                    roi_flow_available,
                    flow_conf_available,
                    _fmt(flow_conf),
                    _fmt(consistency),
                    position_conf_available,
                    _fmt(position_conf),
                    position_reason,
                ])

            # ---------- Annotation + optional display ----------
            if writer is not None or args.display:
                annotated = _draw_annotations(
                    frame=frame,
                    detections=detections,
                    tracked_objects=tracked_objects,
                    motion_by_tid=motion_by_tid,
                    parallax_by_tid=parallax_by_tid,
                    cam_result=cam_result,
                    cam_dx=cam_dx,
                    cam_dy=cam_dy,
                    frame_index=frame_index,
                    total_frames_reported=total_frames,
                    fps=fps,
                )

                if writer is not None:
                    writer.write(annotated)
                    frames_written += 1

                if args.display:
                    cv2.imshow("Phase 2 validation", _resize_for_display(annotated))
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        stats["early_stop"] = True
                        stats["notes"].append(
                            f"early stop at frame {frame_index} via --display q"
                        )
                        break

            if frame_index and frame_index % 60 == 0:
                print(
                    f"  frame {frame_index}: "
                    f"detections={len(detections)} "
                    f"tracked={len(tracked_objects)} "
                    f"cam_valid={int(cam_result.valid)}"
                )

    except Exception as exc:  # noqa: BLE001
        stats["notes"].append(f"runner exception: {exc!r}")
        print(f"ERROR during processing: {exc!r}")
        exit_code = 3

    finally:
        # ------------------------------------------------------------------ #
        # Always release capture, writer, window
        # ------------------------------------------------------------------ #
        try:
            cap.release()
        except Exception:
            pass
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass
        if args.display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        try:
            csv_f.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # Summary JSON + terminal report
    # ------------------------------------------------------------------ #
    def _mean(vals):
        return float(np.mean(vals)) if vals else None

    def _median(vals):
        return float(np.median(vals)) if vals else None

    n = stats["frames_processed"]

    video_out_written = (
        frames_written if (writer_opened and not args.no_video) else 0
    )

    summary = {
        "video_path": stats["video_path"],
        "video_stem": stats["video_stem"],
        "run_name": stats["run_name"],
        "fps": stats["fps"],
        "reported_frame_count": stats["reported_frame_count"],
        "width": stats["width"],
        "height": stats["height"],
        "frames_processed": n,
        "max_frames_argument": stats["max_frames_argument"],
        "display_enabled": stats["display_enabled"],
        "early_stop": stats["early_stop"],
        "frames_with_detections": stats["frames_with_detections"],
        "frames_with_tracks": stats["frames_with_tracks"],
        "frames_with_valid_camera": stats["frames_with_valid_camera"],
        "frames_with_valid_camera_pct": (
            100.0 * stats["frames_with_valid_camera"] / n if n else None
        ),
        "unique_track_ids": len(stats["unique_track_ids"]),
        "rows_total": stats["rows_total"],
        "rows_with_object_motion": stats["rows_with_object_motion"],
        "rows_phase1_valid": stats["rows_phase1_valid"],
        "rows_parallax_valid": stats["rows_parallax_valid"],
        "rows_parallax_method_homography": stats["rows_parallax_method_homography"],
        "rows_parallax_method_translation": stats["rows_parallax_method_translation"],
        "rows_parallax_method_invalid": stats["rows_parallax_method_invalid"],
        "rows_roi_flow_available": stats["rows_roi_flow_available"],
        "rows_flow_confidence_available": stats["rows_flow_confidence_available"],
        "rows_position_confidence_available": stats["rows_position_confidence_available"],
        "observed_speed_mean": _mean(stats["observed_speed_values"]),
        "observed_speed_median": _median(stats["observed_speed_values"]),
        "phase1_speed_mean": _mean(stats["phase1_speed_values"]),
        "phase1_speed_median": _median(stats["phase1_speed_values"]),
        "parallax_speed_mean": _mean(stats["parallax_speed_values"]),
        "parallax_speed_median": _median(stats["parallax_speed_values"]),
        "flow_confidence_mean": _mean(stats["flow_confidence_values"]),
        "flow_confidence_median": _median(stats["flow_confidence_values"]),
        "annotated_video_requested": not args.no_video,
        "annotated_video_opened": bool(writer_opened),
        "annotated_video_path": str(video_out_path) if writer_opened else None,
        "annotated_video_frames_written": int(video_out_written),
        "notes": stats["notes"][:50],
        "units": {
            "observed_dx/dy": "pixels (current centroid minus previous centroid)",
            "observed_speed": "pixels per frame (hypot of observed dx, dy)",
            "phase1_dx/dy": "pixels (observed minus camera_translation)",
            "phase1_speed": "pixels per frame",
            "parallax_dx/dy": "pixels (observed minus parallax-scaled camera part)",
            "parallax_speed": "pixels per frame",
            "depth": "dimensionless in [0, 1] (higher = farther)",
            "flow_median_magnitude / flow_mean_magnitude": "pixels per frame (original-image units)",
            "flow_confidence": "dimensionless in [0, 1]",
        },
        "engineering_choices": [
            "Flow-confidence dominant-direction function = vector sum of ROI flow "
            "(magnitude-weighted circular mean). The paper does not define how "
            "the dominant flow direction is computed, so flow_confidence in this "
            "CSV is an engineering approximation, NOT a paper-faithful value.",
            "Position confidence is NOT computed: the paper does not define "
            "sensitivity_factor(depth).",
            "Parallax compensation uses Algorithm 2 factors. Homography is used "
            "when available; otherwise the translation fallback is used. The "
            "parallax factor is applied ONCE to whichever branch produced the "
            "camera-part estimate. Homography and translation are never combined.",
            "Timestamps are video-time (frame_index / fps). main.py uses wall-clock "
            "time; no Phase 1 or Phase 2 algorithm reads `timestamp`.",
            "One instance of each stateful module is created per video; frames are "
            "processed in chronological order; no frames are skipped unless "
            "--max-frames is explicitly set.",
        ],
    }

    try:
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: could not write summary JSON: {exc!r}")

    print()
    print("=" * 72)
    print("PHASE 2 REAL-VIDEO VALIDATION SUMMARY")
    print("=" * 72)
    print(f"Video: {summary['video_path']}")
    print(f"Frames processed: {summary['frames_processed']} of "
          f"{summary['reported_frame_count']}")
    print(f"Frames with detections: {summary['frames_with_detections']}")
    print(f"Frames with tracks: {summary['frames_with_tracks']}")
    pct = summary["frames_with_valid_camera_pct"]
    print(f"Frames with valid camera estimate: {summary['frames_with_valid_camera']}"
          + (f" ({pct:.1f}%)" if pct is not None else ""))
    print(f"Unique track IDs: {summary['unique_track_ids']}")
    print(f"Total track-frame rows: {summary['rows_total']}")
    print(f"  rows with object motion:        {summary['rows_with_object_motion']}")
    print(f"  rows with phase1 compensation:  {summary['rows_phase1_valid']}")
    print(f"  rows with parallax valid:       {summary['rows_parallax_valid']}")
    print(f"    via homography:               {summary['rows_parallax_method_homography']}")
    print(f"    via translation:              {summary['rows_parallax_method_translation']}")
    print(f"    invalid:                      {summary['rows_parallax_method_invalid']}")
    print(f"  rows with ROI flow available:   {summary['rows_roi_flow_available']}")
    print(f"  rows with flow confidence:      {summary['rows_flow_confidence_available']}")
    print(f"  rows with position confidence:  {summary['rows_position_confidence_available']}"
          " (not computed)")
    print()
    print("Speed statistics (pixels per frame):")
    print(f"  observed  mean={summary['observed_speed_mean']}  "
          f"median={summary['observed_speed_median']}")
    print(f"  phase1    mean={summary['phase1_speed_mean']}  "
          f"median={summary['phase1_speed_median']}")
    print(f"  parallax  mean={summary['parallax_speed_mean']}  "
          f"median={summary['parallax_speed_median']}")
    print()
    print(f"CSV:              {csv_path}")
    print(f"Summary JSON:     {summary_path}")
    if summary["annotated_video_requested"]:
        if summary["annotated_video_opened"]:
            print(f"Annotated video:  {summary['annotated_video_path']} "
                  f"({summary['annotated_video_frames_written']} frames written)")
        else:
            print("Annotated video:  NOT WRITTEN (writer failed to open)")
    print()
    print("This is a diagnostic, not a system evaluation. No moving/static")
    print("decision is made. See summary JSON for engineering-choice disclosures.")
    print("Position confidence is deliberately NOT computed because the paper")
    print("does not define sensitivity_factor(depth).")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()