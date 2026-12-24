#!/usr/bin/env python3
"""
Standalone motion predictor for BlindAssistv2.

Runs the existing detection / tracking / camera-motion / object-motion /
temporal-filter pipeline on one video and emits, for every tracked object
in every frame, a per-track prediction:

    MOVING    -- confirmed by consecutive above-threshold filtered speed
    STATIC    -- confirmed by consecutive below-threshold filtered speed
    UNCERTAIN -- insufficient evidence, invalid camera, or track gap

Writes:
    data/logs/_motion_predictions/<run_name>/predictions.csv
    data/logs/_motion_predictions/<run_name>/predictions_summary.json
    data/logs/_motion_predictions/<run_name>/annotated.mp4

Does NOT modify main.py, validate_phase2.py, MotionCueTracker, any Phase 1
module, or any existing CSV schema.

Position accumulator semantics:
  - A "window" begins when a track is first observed with a VALID camera-
    compensated motion result. Anchor = that frame's previous_centroid
    (raw image position at the frame the first valid delta departs from).
  - Each subsequent VALID, CONSECUTIVE observation adds its compensated
    delta to the accumulated position.
  - ANY interruption -- camera-invalid, missing delta, non-finite delta,
    non-finite anchor, or track gap -- closes the window. Internal state
    is reset (anchor, accumulated position, and consecutive-valid count
    all cleared). The next VALID observation starts a fresh window; the
    old cumulative is NOT carried forward.
  - AFTER each accumulation step, both the newly accumulated position
    and the derived cumulative displacement are validated as finite. If
    either has overflowed to inf (possible with extreme finite input
    magnitudes), the window is closed and the observation is reported as
    unavailable via a dedicated reason code, never as a partial value.
  - Missing / invalid values are never reported as zero; they are
    reported as None with an explicit reason.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2


_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from detection.detector import ObjectDetector  # noqa: E402
from detection.tracker import ByteTrackTracker  # noqa: E402
from motion.camera_motion import CameraMotionEstimator  # noqa: E402
from motion.object_motion import ObjectMotionEstimator  # noqa: E402
from motion.motion_filter import TemporalMotionFilter  # noqa: E402


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
PREDICTION_MOVING = "MOVING"
PREDICTION_STATIC = "STATIC"
PREDICTION_UNCERTAIN = "UNCERTAIN"

_PREDICTION_COLORS = {
    PREDICTION_MOVING:    (0, 220, 0),
    PREDICTION_STATIC:    (0, 0, 220),
    PREDICTION_UNCERTAIN: (0, 165, 255),
}

_RAW_DETECTION_COLOR = (255, 255, 0)


# --------------------------------------------------------------------------- #
# MotionPredictor (unchanged)
# --------------------------------------------------------------------------- #
@dataclass
class _TrackPredictorState:
    last_seen_frame: int
    moving_streak: int = 0
    static_streak: int = 0
    post_gap_observations: int = 0
    in_gap_recovery: bool = False
    current_prediction: str = PREDICTION_UNCERTAIN
    current_reason: str = ""


class MotionPredictor:
    """
    Small, isolated per-track hysteresis predictor on top of a filtered
    compensated-speed signal.

    Evidence is strictly consecutive over VALID observations. Any
    interruption resets the streaks. On gap detection the predictor also
    flushes TemporalMotionFilter history via motion_filter.reset(track_id).
    """

    def __init__(
        self,
        threshold: float,
        min_consecutive: int,
        min_history: int = 3,
        post_gap_warmup: int = 3,
        max_missing_frames: int = 10,
        motion_filter=None,
    ):
        if threshold <= 0:
            raise ValueError("threshold must be > 0")
        if int(min_consecutive) < 1:
            raise ValueError("min_consecutive must be >= 1")
        if int(min_history) < 1:
            raise ValueError("min_history must be >= 1")
        if int(post_gap_warmup) < 0:
            raise ValueError("post_gap_warmup must be >= 0")
        if int(max_missing_frames) < 0:
            raise ValueError("max_missing_frames must be >= 0")

        self.threshold = float(threshold)
        self.min_consecutive = int(min_consecutive)
        self.min_history = int(min_history)
        self.post_gap_warmup = int(post_gap_warmup)
        self.max_missing_frames = int(max_missing_frames)
        self._motion_filter = motion_filter

        self._states: dict = {}

    def update(
        self,
        track_id: int,
        frame_index: int,
        camera_valid: bool,
        filtered_speed,
        filter_ready: bool,
    ):
        state = self._states.get(track_id)
        if state is None:
            state = _TrackPredictorState(
                last_seen_frame=int(frame_index),
                current_prediction=PREDICTION_UNCERTAIN,
                current_reason="first_observation",
            )
            self._states[track_id] = state
            self._evict(int(frame_index))
            return PREDICTION_UNCERTAIN, "first_observation", 0

        gap_detected = int(frame_index) > state.last_seen_frame + 1
        state.last_seen_frame = int(frame_index)

        if gap_detected:
            state.moving_streak = 0
            state.static_streak = 0
            state.post_gap_observations = 0
            state.in_gap_recovery = True
            state.current_prediction = PREDICTION_UNCERTAIN
            state.current_reason = "track_gap"
            if self._motion_filter is not None:
                try:
                    self._motion_filter.reset(track_id)
                except Exception:
                    pass
            self._evict(int(frame_index))
            return PREDICTION_UNCERTAIN, "track_gap", 0

        if not camera_valid:
            state.moving_streak = 0
            state.static_streak = 0
            state.current_prediction = PREDICTION_UNCERTAIN
            state.current_reason = "camera_invalid"
            self._evict(int(frame_index))
            return PREDICTION_UNCERTAIN, "camera_invalid", 0

        if filtered_speed is None or not _is_finite(filtered_speed):
            state.moving_streak = 0
            state.static_streak = 0
            state.current_prediction = PREDICTION_UNCERTAIN
            state.current_reason = "no_motion_measurement"
            self._evict(int(frame_index))
            return PREDICTION_UNCERTAIN, "no_motion_measurement", 0

        if not filter_ready:
            state.moving_streak = 0
            state.static_streak = 0
            state.current_prediction = PREDICTION_UNCERTAIN
            state.current_reason = "insufficient_history"
            self._evict(int(frame_index))
            return PREDICTION_UNCERTAIN, "insufficient_history", 0

        if state.in_gap_recovery:
            state.post_gap_observations += 1
            if state.post_gap_observations >= self.post_gap_warmup:
                state.in_gap_recovery = False
            else:
                state.moving_streak = 0
                state.static_streak = 0
                state.current_prediction = PREDICTION_UNCERTAIN
                state.current_reason = "post_gap_recovery"
                self._evict(int(frame_index))
                return PREDICTION_UNCERTAIN, "post_gap_recovery", 0

        speed = float(filtered_speed)

        if speed >= self.threshold:
            state.moving_streak += 1
            state.static_streak = 0
            count = state.moving_streak
            if state.moving_streak >= self.min_consecutive:
                pred = PREDICTION_MOVING
                reason = "confirmed_moving"
            else:
                pred = state.current_prediction
                reason = "confirming_moving"
        else:
            state.static_streak += 1
            state.moving_streak = 0
            count = state.static_streak
            if state.static_streak >= self.min_consecutive:
                pred = PREDICTION_STATIC
                reason = "confirmed_static"
            else:
                pred = state.current_prediction
                reason = "confirming_static"

        state.current_prediction = pred
        state.current_reason = reason
        self._evict(int(frame_index))
        return pred, reason, count

    def get_state(self, track_id: int):
        return self._states.get(int(track_id))

    def reset(self):
        self._states.clear()

    def _evict(self, current_frame_index: int) -> None:
        cutoff = current_frame_index - self.max_missing_frames
        stale = [
            tid for tid, st in self._states.items()
            if st.last_seen_frame < cutoff
        ]
        for tid in stale:
            del self._states[tid]


# --------------------------------------------------------------------------- #
# Step 1: position / centroid-movement diagnostic
# --------------------------------------------------------------------------- #
@dataclass
class _PositionCueState:
    """
    Per-track state for the diagnostic position cue.

    A valid window exists iff anchor_cx/cy and comp_cx/cy are not None
    and n_consecutive_valid >= 1. Any interruption resets all three to
    None / 0.
    """
    last_seen_frame: int
    anchor_cx: Optional[float] = None
    anchor_cy: Optional[float] = None
    comp_cx: Optional[float] = None
    comp_cy: Optional[float] = None
    n_consecutive_valid: int = 0


def _empty_position_fields(reason: str) -> dict:
    return {
        "position_available": 0,
        "position_history_len": 0,
        "position_last_cx": None,
        "position_last_cy": None,
        "position_cumulative_dx": None,
        "position_cumulative_dy": None,
        "position_cumulative_displacement": None,
        "position_step_available": 0,
        "position_step_displacement": None,
        "position_reason": reason,
    }


def _report_position_state(state: _PositionCueState, step_displacement, reason: str) -> dict:
    if state.n_consecutive_valid < 1 or state.anchor_cx is None or state.comp_cx is None:
        return _empty_position_fields(reason or "insufficient_history")

    cum_dx = state.comp_cx - state.anchor_cx
    cum_dy = state.comp_cy - state.anchor_cy

    # Post-subtraction finite check: even when comp and anchor are each
    # finite, their difference can overflow (e.g. comp = +1e308,
    # anchor = -1e308 -> 2e308 = inf). If so, close the window and
    # report unavailable rather than propagating a bad value.
    if not (math.isfinite(cum_dx) and math.isfinite(cum_dy)):
        _reset_position_state(state)
        return _empty_position_fields("cumulative_non_finite")

    cum_disp = math.hypot(cum_dx, cum_dy)
    if not math.isfinite(cum_disp):
        _reset_position_state(state)
        return _empty_position_fields("cumulative_non_finite")

    available = 1 if state.n_consecutive_valid >= 2 else 0
    if not reason:
        reason = "" if available else "insufficient_history"

    return {
        "position_available": available,
        "position_history_len": state.n_consecutive_valid,
        "position_last_cx": state.comp_cx,
        "position_last_cy": state.comp_cy,
        "position_cumulative_dx": cum_dx,
        "position_cumulative_dy": cum_dy,
        "position_cumulative_displacement": cum_disp,
        "position_step_available": 1 if step_displacement is not None else 0,
        "position_step_displacement": step_displacement,
        "position_reason": reason,
    }


def _valid_anchor(motion_result) -> Optional[Tuple[float, float]]:
    """Finite (px, py) from motion_result.previous_centroid, or None."""
    if motion_result is None:
        return None
    prev = getattr(motion_result, "previous_centroid", None)
    if prev is None:
        return None
    try:
        px, py = prev
        px = float(px)
        py = float(py)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return (px, py)


def _delta_is_finite(motion_result) -> bool:
    """True iff compensated_dx/dy are present, finite, and flagged valid."""
    if motion_result is None:
        return False
    if not bool(getattr(motion_result, "camera_compensation_valid", False)):
        return False
    dx = getattr(motion_result, "compensated_dx", None)
    dy = getattr(motion_result, "compensated_dy", None)
    if dx is None or dy is None:
        return False
    try:
        return math.isfinite(float(dx)) and math.isfinite(float(dy))
    except (TypeError, ValueError):
        return False


def _observation_is_valid(motion_result) -> bool:
    """Both a finite anchor and a finite delta are required."""
    return _valid_anchor(motion_result) is not None and _delta_is_finite(motion_result)


def _reset_position_state(state: _PositionCueState) -> None:
    state.anchor_cx = None
    state.anchor_cy = None
    state.comp_cx = None
    state.comp_cy = None
    state.n_consecutive_valid = 0


def _fresh_anchor_from(motion_result) -> Optional[_PositionCueState]:
    """
    Build a fresh state anchored at motion_result.previous_centroid.
    Returns None if no valid anchor exists on this motion result.
    """
    anchor = _valid_anchor(motion_result)
    if anchor is None:
        return None
    s = _PositionCueState(
        last_seen_frame=-1,  # caller overwrites
        anchor_cx=anchor[0],
        anchor_cy=anchor[1],
        comp_cx=anchor[0],
        comp_cy=anchor[1],
        n_consecutive_valid=1,
    )
    return s


def _compute_position_diagnostic(
    track_id: int,
    frame_index: int,
    motion_result,
    state_dict: dict,
) -> dict:
    """
    Diagnostic-only position / centroid-movement cue.

    Uses a self-contained accumulator. Does NOT modify MotionCueTracker,
    ObjectMotionEstimator, or any Phase 1 module. Does NOT feed into the
    MOVING / STATIC / UNCERTAIN decision.

    Any interruption (invalid current observation, gap, non-finite
    anchor or delta, post-accumulation overflow) resets the window. The
    next valid observation starts a fresh anchor; the old cumulative is
    not carried forward.
    """
    state = state_dict.get(track_id)
    is_valid = _observation_is_valid(motion_result)

    # ---- Case A: track never seen before --------------------------------
    if state is None:
        if not is_valid:
            state_dict[track_id] = _PositionCueState(last_seen_frame=frame_index)
            return _empty_position_fields("first_observation_no_valid_motion")
        fresh = _fresh_anchor_from(motion_result)
        fresh.last_seen_frame = frame_index
        state_dict[track_id] = fresh
        return _report_position_state(fresh, None, "insufficient_history")

    prev_last_seen = state.last_seen_frame
    state.last_seen_frame = frame_index

    # ---- Case B: gap (track was absent for at least one frame) ----------
    if prev_last_seen is not None and prev_last_seen != frame_index - 1:
        if not is_valid:
            _reset_position_state(state)
            return _empty_position_fields("gap_no_valid_motion")
        fresh = _fresh_anchor_from(motion_result)
        state.anchor_cx = fresh.anchor_cx
        state.anchor_cy = fresh.anchor_cy
        state.comp_cx = fresh.comp_cx
        state.comp_cy = fresh.comp_cy
        state.n_consecutive_valid = 1
        return _report_position_state(state, None, "insufficient_history")

    # ---- Case C: no gap, current observation invalid --------------------
    if not is_valid:
        _reset_position_state(state)
        return _empty_position_fields("not_valid_this_frame")

    # ---- Case D: no gap, current observation valid ----------------------
    # If there is no valid anchor yet (e.g. the previous frame(s) were
    # invalid), initialize fresh instead of accumulating onto None.
    if state.comp_cx is None or state.anchor_cx is None:
        fresh = _fresh_anchor_from(motion_result)
        state.anchor_cx = fresh.anchor_cx
        state.anchor_cy = fresh.anchor_cy
        state.comp_cx = fresh.comp_cx
        state.comp_cy = fresh.comp_cy
        state.n_consecutive_valid = 1
        return _report_position_state(state, None, "insufficient_history")

    # Accumulate the current delta.
    cdx = float(motion_result.compensated_dx)
    cdy = float(motion_result.compensated_dy)

    new_comp_cx = state.comp_cx + cdx
    new_comp_cy = state.comp_cy + cdy

    # Post-accumulation finite check: inputs were validated as finite, but
    # extremely large finite magnitudes can overflow to inf on addition.
    # If that happened, close the window and report unavailable rather
    # than propagating a bad value.
    if not (math.isfinite(new_comp_cx) and math.isfinite(new_comp_cy)):
        _reset_position_state(state)
        return _empty_position_fields("accumulation_non_finite")

    state.comp_cx = new_comp_cx
    state.comp_cy = new_comp_cy
    state.n_consecutive_valid += 1
    step_displacement = math.hypot(cdx, cdy)
    return _report_position_state(state, step_displacement, "")


def _evict_position_states(state_dict: dict, current_frame: int, max_missing: int) -> None:
    cutoff = current_frame - max_missing
    stale = [tid for tid, st in state_dict.items() if st.last_seen_frame < cutoff]
    for tid in stale:
        del state_dict[tid]


# --------------------------------------------------------------------------- #
# Utils
# --------------------------------------------------------------------------- #
def _is_finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _fmt_csv(x) -> str:
    if x is None:
        return ""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(f):
        return ""
    return f"{f:.6f}"


def _fmt_annotation(x, ndigits=2) -> str:
    if x is None:
        return "N/A"
    try:
        f = float(x)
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
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# Annotation
# --------------------------------------------------------------------------- #
def _draw_annotations(
    frame,
    detections,
    tracked_objects,
    prediction_by_tid,
    motion_by_tid,
    filtered_by_tid,
    cam_result,
    cam_dx,
    cam_dy,
    frame_index,
    total_frames,
    fps,
):
    canvas = frame.copy()

    for det in detections:
        try:
            x1, y1, x2, y2 = (int(round(v)) for v in det["bbox"])
        except Exception:
            continue
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _RAW_DETECTION_COLOR, 1)

    for obj in tracked_objects:
        try:
            x1, y1, x2, y2 = (int(round(v)) for v in obj.bbox)
        except Exception:
            continue

        pred, reason, count = prediction_by_tid.get(
            obj.track_id, (PREDICTION_UNCERTAIN, "missing", 0)
        )
        color = _PREDICTION_COLORS.get(pred, (255, 255, 255))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        m = motion_by_tid.get(obj.track_id)
        f = filtered_by_tid.get(obj.track_id)

        observed_speed = m.observed_speed if m is not None else None
        comp_speed = (
            m.compensated_speed
            if (m is not None and m.camera_compensation_valid) else None
        )
        filt_speed = f.filtered_speed if f is not None else None

        line1 = f"ID {obj.track_id} | {obj.class_name} | {pred}"
        line2 = (
            f"obs={_fmt_annotation(observed_speed)} "
            f"c={_fmt_annotation(comp_speed)} "
            f"f={_fmt_annotation(filt_speed)}"
        )

        (tw1, th1), base1 = cv2.getTextSize(
            line1, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        (tw2, th2), base2 = cv2.getTextSize(
            line2, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
        )
        box_w = max(tw1, tw2) + 4
        box_h = th1 + th2 + base1 + base2 + 6
        top = max(0, y1 - box_h)
        cv2.rectangle(canvas, (x1, top), (x1 + box_w, y1), color, -1)
        cv2.putText(
            canvas, line1, (x1 + 2, top + th1 + 1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, line2, (x1 + 2, top + th1 + base1 + th2 + 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA,
        )

    if cam_result is not None and cam_result.valid:
        cam_label = (
            f"Camera OK | dx={_fmt_annotation(cam_dx)} dy={_fmt_annotation(cam_dy)} "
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

    if total_frames and total_frames > 0:
        counter = f"frame {frame_index} / {total_frames} (fps={fps:.1f})"
    else:
        counter = f"frame {frame_index} (fps={fps:.1f})"
    (cw, ch), _ = cv2.getTextSize(counter, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(
        canvas, counter, (canvas.shape[1] - cw - 10, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
    )

    return canvas


# --------------------------------------------------------------------------- #
# CSV schema
# --------------------------------------------------------------------------- #
CSV_COLUMNS = [
    "frame_index", "timestamp",
    "track_id", "class_name",
    "observed_speed", "compensated_speed", "filtered_speed",
    "camera_valid", "filter_ready",
    "consecutive_count",
    "prediction", "reason",
    "position_available",
    "position_history_len",
    "position_last_cx",
    "position_last_cy",
    "position_cumulative_dx",
    "position_cumulative_dy",
    "position_cumulative_displacement",
    "position_step_available",
    "position_step_displacement",
    "position_reason",
]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="Motion predictor prototype (MOVING / STATIC / UNCERTAIN)."
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--model", default="models/yolov8n.pt",
                        help="YOLO weights path.")
    parser.add_argument("--output-root", default="data/logs/_motion_predictions",
                        help="Root for predictor outputs.")
    parser.add_argument("--run-name", default=None,
                        help="Per-run subdirectory name.")
    parser.add_argument("--threshold", type=float, default=3.0,
                        help="Compensated-speed threshold (engineering choice).")
    parser.add_argument("--min-consecutive", type=int, default=3)
    parser.add_argument("--smoothing-window", type=int, default=5)
    parser.add_argument("--min-history", type=int, default=3)
    parser.add_argument("--post-gap-warmup", type=int, default=3)
    parser.add_argument("--max-missing-frames", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.is_file():
        print(f"ERROR: video not found: {video_path}")
        sys.exit(1)

    stem = video_path.stem
    run_name = args.run_name if args.run_name else f"{stem}_predict"

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = output_root / run_name
    if output_dir.exists():
        print(f"ERROR: output directory already exists; refusing to overwrite: {output_dir}")
        sys.exit(2)
    output_dir.mkdir()

    csv_path = output_dir / "predictions.csv"
    summary_path = output_dir / "predictions_summary.json"
    video_out_path = output_dir / "annotated.mp4"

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
    print(f"  threshold={args.threshold} px/frame  "
          f"min_consecutive={args.min_consecutive}")
    print(f"  max_frames: {'all' if args.max_frames == 0 else args.max_frames}")

    detector = ObjectDetector(str(args.model))
    tracker = ByteTrackTracker(
        class_names=detector.model.names,
        frame_rate=int(round(fps)) or 30,
    )
    camera_motion = CameraMotionEstimator()
    object_motion = ObjectMotionEstimator(max_age_frames=30)
    motion_filter = TemporalMotionFilter(
        window_size=args.smoothing_window,
        minimum_history=args.min_history,
        max_missing_frames=args.max_missing_frames,
    )
    predictor = MotionPredictor(
        threshold=args.threshold,
        min_consecutive=args.min_consecutive,
        min_history=args.min_history,
        post_gap_warmup=args.post_gap_warmup,
        max_missing_frames=args.max_missing_frames,
        motion_filter=motion_filter,
    )

    position_state: dict = {}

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
            writer = None
        else:
            writer_opened = True

    prediction_counts = Counter()
    reason_counts = Counter()
    unique_track_ids = set()
    frames_processed = 0
    rows_total = 0

    position_rows_available = 0
    position_rows_step_available = 0
    position_reason_counts = Counter()
    position_cumulative_displacements = []

    csv_f = open(csv_path, "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(CSV_COLUMNS)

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

            frames_processed += 1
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
            filtered_results = motion_filter.update(motion_results)

            motion_by_tid = {m.track_id: m for m in motion_results}
            filtered_by_tid = {f.track_id: f for f in filtered_results}

            cam_dx = (
                cam_result.camera_translation[0]
                if cam_result.camera_translation else None
            )
            cam_dy = (
                cam_result.camera_translation[1]
                if cam_result.camera_translation else None
            )

            prediction_by_tid = {}

            for obj in tracked_objects:
                unique_track_ids.add(int(obj.track_id))
                rows_total += 1

                m = motion_by_tid.get(obj.track_id)
                f = filtered_by_tid.get(obj.track_id)

                observed_speed = (
                    m.observed_speed if m is not None else None
                )
                compensated_speed = (
                    m.compensated_speed
                    if (m is not None and m.camera_compensation_valid)
                    else None
                )
                filtered_speed = f.filtered_speed if f is not None else None
                filter_ready = f.filter_ready if f is not None else False

                pred, reason, count = predictor.update(
                    track_id=obj.track_id,
                    frame_index=frame_index,
                    camera_valid=bool(cam_result.valid),
                    filtered_speed=filtered_speed,
                    filter_ready=filter_ready,
                )
                prediction_by_tid[obj.track_id] = (pred, reason, count)
                prediction_counts[pred] += 1
                reason_counts[reason] += 1

                pos = _compute_position_diagnostic(
                    track_id=int(obj.track_id),
                    frame_index=frame_index,
                    motion_result=m,
                    state_dict=position_state,
                )
                if pos["position_available"]:
                    position_rows_available += 1
                    if pos["position_cumulative_displacement"] is not None:
                        position_cumulative_displacements.append(
                            float(pos["position_cumulative_displacement"])
                        )
                if pos["position_step_available"]:
                    position_rows_step_available += 1
                position_reason_counts[pos["position_reason"] or "available"] += 1

                csv_w.writerow([
                    frame_index, _fmt_csv(timestamp),
                    int(obj.track_id), obj.class_name,
                    _fmt_csv(observed_speed),
                    _fmt_csv(compensated_speed),
                    _fmt_csv(filtered_speed),
                    int(bool(cam_result.valid)),
                    int(bool(filter_ready)),
                    int(count),
                    pred, reason,
                    pos["position_available"],
                    pos["position_history_len"],
                    _fmt_csv(pos["position_last_cx"]),
                    _fmt_csv(pos["position_last_cy"]),
                    _fmt_csv(pos["position_cumulative_dx"]),
                    _fmt_csv(pos["position_cumulative_dy"]),
                    _fmt_csv(pos["position_cumulative_displacement"]),
                    pos["position_step_available"],
                    _fmt_csv(pos["position_step_displacement"]),
                    pos["position_reason"],
                ])

            _evict_position_states(position_state, frame_index, args.max_missing_frames)

            if writer is not None or args.display:
                annotated = _draw_annotations(
                    frame=frame,
                    detections=detections,
                    tracked_objects=tracked_objects,
                    prediction_by_tid=prediction_by_tid,
                    motion_by_tid=motion_by_tid,
                    filtered_by_tid=filtered_by_tid,
                    cam_result=cam_result,
                    cam_dx=cam_dx,
                    cam_dy=cam_dy,
                    frame_index=frame_index,
                    total_frames=total_frames,
                    fps=fps,
                )
                if writer is not None:
                    writer.write(annotated)
                    frames_written += 1
                if args.display:
                    cv2.imshow("Motion predictor", _resize_for_display(annotated))
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

            if frame_index and frame_index % 60 == 0:
                print(
                    f"  frame {frame_index}: det={len(detections)} "
                    f"tracks={len(tracked_objects)} "
                    f"cam_valid={int(cam_result.valid)}"
                )

    except Exception as exc:  # noqa: BLE001
        print(f"ERROR during processing: {exc!r}")
        exit_code = 3
    finally:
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

    total_predictions = sum(prediction_counts.values())
    summary = {
        "video_path": str(video_path),
        "video_stem": stem,
        "run_name": run_name,
        "fps": float(fps),
        "reported_frame_count": total_frames,
        "width": width,
        "height": height,
        "frames_processed": frames_processed,
        "unique_tracks": len(unique_track_ids),
        "rows_total": rows_total,
        "prediction_counts": dict(prediction_counts),
        "prediction_pct": {
            k: (100.0 * v / total_predictions if total_predictions else 0.0)
            for k, v in prediction_counts.items()
        },
        "reason_counts": dict(reason_counts),
        "threshold": args.threshold,
        "min_consecutive": args.min_consecutive,
        "smoothing_window": args.smoothing_window,
        "min_history": args.min_history,
        "post_gap_warmup": args.post_gap_warmup,
        "max_missing_frames": args.max_missing_frames,
        "position_rows_available": position_rows_available,
        "position_rows_step_available": position_rows_step_available,
        "position_reason_counts": dict(position_reason_counts),
        "position_cumulative_displacement_mean": (
            float(sum(position_cumulative_displacements) / len(position_cumulative_displacements))
            if position_cumulative_displacements else None
        ),
        "position_cumulative_displacement_max": (
            float(max(position_cumulative_displacements))
            if position_cumulative_displacements else None
        ),
        "annotated_video_requested": not args.no_video,
        "annotated_video_opened": bool(writer_opened),
        "annotated_video_path": str(video_out_path) if writer_opened else None,
        "annotated_video_frames_written": int(frames_written),
        "engineering_choices": [
            "Motion threshold and min_consecutive are engineering choices. "
            "NOT scientifically calibrated. No paper constant is used here.",
            "TemporalMotionFilter is reused for smoothing; its filter_ready "
            "flag gates classification. On track-gap detection the "
            "predictor calls motion_filter.reset(track_id) so stale pre-gap "
            "samples do not corrupt the post-gap filtered_speed.",
            "Evidence is strictly consecutive over valid observations. Any "
            "interruption resets the streaks; the prediction becomes "
            "UNCERTAIN until fresh consecutive evidence accumulates.",
            "TemporalHysteresis (paper component) is NOT used.",
            "Missing values are never treated as zero.",
            "Position diagnostic: per-track self-contained accumulator. "
            "A window is anchored at the first valid observation's "
            "previous_centroid. Every subsequent VALID consecutive "
            "observation adds its compensated delta. ANY interruption "
            "(camera-invalid, missing delta, non-finite delta, non-finite "
            "anchor, or track gap) closes the window and resets state. "
            "After every accumulation step, both the newly accumulated "
            "position and the derived cumulative displacement are "
            "validated as finite; overflow to inf (possible with extreme "
            "finite inputs) closes the window with a dedicated reason "
            "code ('accumulation_non_finite' / 'cumulative_non_finite'). "
            "Anchor finiteness is validated before use. Cumulative and "
            "step values are pixels / px-per-frame in ORIGINAL image "
            "coordinates.",
            "Position diagnostic does NOT feed into MOVING/STATIC/UNCERTAIN.",
        ],
    }

    try:
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: could not write summary JSON: {exc!r}")

    print()
    print("=" * 72)
    print("MOTION PREDICTOR SUMMARY")
    print("=" * 72)
    print(f"Video: {video_path}")
    print(f"Frames processed: {frames_processed} of {total_frames}")
    print(f"Unique tracks: {len(unique_track_ids)}")
    print(f"Track-frame rows: {rows_total}")
    print()
    print("Prediction counts (per track-frame):")
    for label in (PREDICTION_MOVING, PREDICTION_STATIC, PREDICTION_UNCERTAIN):
        c = prediction_counts.get(label, 0)
        pct = (100.0 * c / total_predictions) if total_predictions else 0.0
        print(f"  {label:10s} {c:6d}  ({pct:5.1f}%)")
    print()
    print("Reason breakdown:")
    for reason, c in sorted(reason_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {reason:25s} {c:6d}")
    print()
    print("Position diagnostic (informational):")
    print(f"  rows with cumulative available: {position_rows_available}")
    print(f"  rows with step available:       {position_rows_step_available}")
    print(f"  reason breakdown:")
    for r, c in sorted(position_reason_counts.items(), key=lambda kv: -kv[1]):
        print(f"    {r:35s} {c:6d}")
    if summary["position_cumulative_displacement_mean"] is not None:
        print(f"  cumulative displacement mean: "
              f"{summary['position_cumulative_displacement_mean']:.3f} px")
        print(f"  cumulative displacement max:  "
              f"{summary['position_cumulative_displacement_max']:.3f} px")
    print()
    print(f"CSV:            {csv_path}")
    print(f"Summary JSON:   {summary_path}")
    if not args.no_video:
        if writer_opened:
            print(f"Annotated MP4:  {video_out_path} ({frames_written} frames)")
        else:
            print("Annotated MP4:  NOT WRITTEN")
    print()
    print("Position diagnostic does not affect MOVING/STATIC/UNCERTAIN.")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()