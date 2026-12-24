#!/usr/bin/env python3
"""
ppl_test.py — Standalone pedestrian movement classifier using YOLO26-Pose.
v7 — cadence-aware pose sampling (works when pose inference runs every
     N frames rather than every frame; see the Cadence-awareness notes
     below).

Single-file experiment. Does NOT import any BlindAssist modules and does not
modify any existing project files.

Model: yolo26n-pose.pt — person detection + COCO-17 keypoints in one pass.
Tracking: Ultralytics ByteTrack via model.track(..., persist=True).

Classification: MOVING / NOT MOVING / UNCERTAIN.

Run:
    python ppl_test.py --source test_video.mp4
    python ppl_test.py --source test_video.mp4 --model models/yolo26n-pose.pt

Outputs (derived from the input stem, placed next to the source file):
    <stem>_gait.mp4     annotated video
    <stem>_gait.csv     per-person per-frame features + label

------------------------------------------------------------------
Cadence-awareness (v7)
------------------------------------------------------------------
main.py may run pose inference on only a subset of frames (e.g. every
2nd frame) and call GaitTrack.update() on every frame with NaN / zero-
confidence keypoints for the skipped frames. v6 treated those frames as
pose-observation failures, which broke pose-derived velocity, vertical
reversal, and periodicity features under that schedule.

v7 separates two baselines:

  * Per-frame bbox anchor baseline. Updated on every call. Used for the
    anchor static path. Unchanged from v6 — anchor velocities and window
    statistics are computed from consecutive frames exactly as before.

  * Per-leg pose baseline. Only updated when the current frame actually
    contains valid hip + ankle keypoints. On pose-skipped frames the
    baseline is preserved, so the next valid pose sample can compute
    velocity over the true (multi-frame) interval. Gaps larger than
    MAX_POSE_FRAME_GAP frames or MAX_POSE_DT seconds are rejected so a
    long pose outage does not fabricate a velocity sample.

Pose-derived temporal features are also made cadence-aware:

  * Vertical reversals accept successive valid pose samples (up to
    MAX_POSE_FRAME_GAP apart) instead of requiring adjacent frame indices.
  * Periodicity resamples the pose velocity series onto a uniform time
    grid using the median inter-sample interval before autocorrelation,
    so a given autocorrelation lag maps to a consistent time delay even
    when pose samples are irregularly spaced.
  * Alternation uses per-leg velocity vectors computed with each leg's own
    dt; Pearson correlation is scale-invariant so mixed per-leg dts are
    safe.

The pose "valid-fraction" gate now uses the number of pose-valid frames in
the window as denominator (not the total number of frames), so deliberately
skipped pose frames are not counted as failures. A `pose_valid` column is
written to the CSV so consumers can distinguish skipped-from-failed.

------------------------------------------------------------------
Decision rules (unchanged from v6 unless noted)
------------------------------------------------------------------
MOVING — short 1.5 s window:

    velocity_short >= 0.40 bh/s                            -> MOVING
    0.15 <= velocity_short < 0.40 AND any of:
        alternation >= 0.30  OR
        vertical    >= 0.05  OR
        periodicity >= 0.25                                -> MOVING

    Short-window quality gates MOVING only. Failures here do NOT
    prevent the static path from running.

NOT MOVING — anchor-primary:

    A person-level anchor (bbox footpoint) is evaluated over a
    STATIC_WINDOW_SECONDS = 3.5 s window. All of these must hold:

        * window span          >= 3.0 s
        * valid-frame fraction >= 0.60
        * anchor velocity samples >= 25
        * anchor MEDIAN velocity  <= 0.05 bh/s
        * anchor P90    velocity  <= 0.10 bh/s
        * anchor MAD    velocity  <= 0.03 bh/s
        * anchor NET displacement between first-half and second-half
          window medians         <= 0.10 bh

    AND the pose gait evidence must not strongly contradict:

        * pose_support_count < 2

    If anchor confirms static AND pose_support_count < 2  -> NOT MOVING.
    If anchor confirms static AND pose_support_count >= 2 -> UNCERTAIN.

NOT MOVING — ankle fallback (supporting):

    If the anchor path did not run or did not confirm, the previous
    ankle-based static evaluation may still fire:
        median_v <= 0.10, p90_v <= 0.20, low_frac >= 0.70,
        vertical available and <= 0.03, no alternation/periodicity
    The valid-fraction denominator now counts pose-valid frames only.

UNCERTAIN — everything else, with a clear reason string.

Temporal persistence (state machine — unchanged from v6):

  UNCERTAIN -> definitive:
      Definitive vote must hold for HYSTERESIS_SECONDS uninterrupted.

  MOVING -> NOT MOVING:
      10 consecutive valid NOT MOVING votes required.

  NOT MOVING -> MOVING:
      3 consecutive valid MOVING votes required.

  No-new-evidence frames pause the counter across bounded tracking gaps.

------------------------------------------------------------------
How to evaluate against ground truth (documentation only)
------------------------------------------------------------------
See v6 docstring; the CSV schema is backwards-compatible and the new
cadence-aware columns are appended at the end.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# --------------------------------------------------------------------------- #
# COCO-17 keypoint indices (lower body)
# --------------------------------------------------------------------------- #
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16

LOWER_BODY_SKELETON = [
    (KP_LEFT_HIP, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_LEFT_KNEE),
    (KP_LEFT_KNEE, KP_LEFT_ANKLE),
    (KP_RIGHT_HIP, KP_RIGHT_KNEE),
    (KP_RIGHT_KNEE, KP_RIGHT_ANKLE),
]


# --------------------------------------------------------------------------- #
# Configurable constants
#
# All values are engineering defaults, NOT validated against labelled data.
# --------------------------------------------------------------------------- #

# --- History / windowing ---------------------------------------------- #
HISTORY_SECONDS = 4.0
MOVING_WINDOW_SECONDS = 1.5
STATIC_WINDOW_SECONDS = 3.5
MIN_OBSERVATION_SECONDS = 1.0
MIN_STATIC_OBSERVATION_SECONDS = 3.0

# --- Keypoint quality gates ------------------------------------------- #
MIN_KEYPOINT_CONF = 0.30
MIN_VALID_FRACTION = 0.60

# --- Sample-count gates ----------------------------------------------- #
MIN_VELOCITY_SAMPLES = 10
STATIC_MIN_VELOCITY_SAMPLES = 20
MIN_ALTERNATION_PAIRS = 10
MIN_VERTICAL_DELTAS = 8

# --- Velocity thresholds (bbox-heights / second) ---------------------- #
MOVING_ANKLE_VELOCITY_THRESHOLD = 0.40
STATIONARY_ANKLE_VELOCITY_THRESHOLD = 0.15

# --- Directional alternation ----------------------------------------- #
ALT_MOVING_THRESHOLD = 0.30
ALT_STATIONARY_THRESHOLD = 0.15
MIN_DIRECTION_SAMPLES = 10
MIN_DIRECTION_QUALITY = 0.55

# --- Vertical reversal ----------------------------------------------- #
MIN_VERTICAL_DELTA_NORM = 0.005
VERT_MOVING_THRESHOLD = 0.05
VERT_STATIONARY_THRESHOLD = 0.02
STATIC_VERT_MAX = 0.03

# --- Periodicity ----------------------------------------------------- #
PERIOD_MOVING_THRESHOLD = 0.25
GAIT_MIN_PERIOD_S = 0.40
GAIT_MAX_PERIOD_S = 1.50
MIN_PERIODICITY_SAMPLES = 15
MIN_PAIRS_PER_LAG = 5

# --- Robust ankle-based static thresholds (v5 — supporting path) ----- #
STATIC_MEDIAN_VELOCITY_MAX = 0.10
STATIC_P90_VELOCITY_MAX = 0.20
STATIC_LOW_FRACTION_MIN = 0.70
STATIC_LOW_VELOCITY_CUTOFF = 0.15

# --- Anchor-based static thresholds (v6 — primary path) -------------- #
STATIC_ANCHOR_MEDIAN_VELOCITY_MAX = 0.05
STATIC_ANCHOR_P90_VELOCITY_MAX = 0.10
STATIC_ANCHOR_MAD_VELOCITY_MAX = 0.03
STATIC_ANCHOR_NET_DISPLACEMENT_MAX = 0.10

STATIC_ANCHOR_MIN_SAMPLES = 25
STATIC_ANCHOR_MIN_VELOCITY_SAMPLES = 20
STATIC_ANCHOR_VALID_FRACTION_MIN = 0.60

POSE_BLOCK_STATIC_SUPPORT_COUNT = 2

# --- Temporal persistence -------------------------------------------- #
HYSTERESIS_SECONDS = 0.33
MOVING_TO_NOT_MOVING_FRAMES = 10
NOT_MOVING_TO_MOVING_FRAMES = 3
MAX_GAP_FOR_COUNTER_PRESERVATION_SECONDS = 1.0

# --- Track cleanup --------------------------------------------------- #
TRACK_MAX_IDLE_SECONDS = 3.0

# --- Max dt for adjacent-sample feature computation ------------------ #
# Used for the per-frame anchor velocity only. Pose velocities use the
# cadence-aware bounds below.
MAX_DT_FOR_FEATURES = 0.10

# --- Cadence-aware pose sampling bounds (v7) ------------------------- #
# main.py may run pose inference every N frames and pass NaN keypoints
# for the skipped frames. These bounds allow the pose path to compute a
# velocity across the true multi-frame interval while rejecting long
# outages that would otherwise fabricate spurious samples.
#
# MAX_POSE_FRAME_GAP: maximum accepted frame-index delta between two
#   successive valid pose samples. Pose every 2 frames → df = 2; a single
#   missed pose attempt → df = 4; two misses → df = 6. Beyond that we
#   treat the gap as a real outage.
MAX_POSE_FRAME_GAP = 6
# MAX_POSE_DT: maximum accepted time delta between successive valid
#   pose samples (seconds). Redundant with the frame-gap bound at typical
#   fps, but guards very-low-fps inputs and non-monotonic timestamps.
MAX_POSE_DT = 0.35
# -------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Labels and colours
# --------------------------------------------------------------------------- #
LABEL_MOVING = "MOVING"
LABEL_NOT_MOVING = "NOT MOVING"
LABEL_UNCERTAIN = "UNCERTAIN"

LABEL_COLORS_BGR = {
    LABEL_MOVING:    (0, 220, 0),
    LABEL_NOT_MOVING: (0, 0, 220),
    LABEL_UNCERTAIN: (0, 165, 255),
}


# --------------------------------------------------------------------------- #
# Math helpers
# --------------------------------------------------------------------------- #
def _pearson(a, b) -> float:
    if len(a) < 2 or len(a) != len(b):
        return 0.0
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denom < 1e-9:
        return 0.0
    return float(np.clip((a * b).sum() / denom, -1.0, 1.0))


def _estimate_walking_axis(velocities):
    if len(velocities) < MIN_DIRECTION_SAMPLES:
        return None, None
    V = np.asarray(velocities, dtype=np.float64)
    if V.ndim != 2 or V.shape[1] != 2:
        return None, None
    Vc = V - V.mean(axis=0, keepdims=True)
    cov = Vc.T @ Vc / float(len(Vc))
    try:
        eigvals, eigvecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return None, None
    total = float(eigvals.sum())
    if total < 1e-12:
        return None, 0.0
    quality = float(eigvals[-1]) / total
    axis = eigvecs[:, -1]
    if axis[1] < 0.0 or (abs(axis[1]) < 1e-9 and axis[0] < 0.0):
        axis = -axis
    if quality < MIN_DIRECTION_QUALITY:
        return None, float(quality)
    return axis.astype(np.float64), float(quality)


def _count_reversals_consecutive(pairs, min_delta_norm,
                                 max_df=MAX_POSE_FRAME_GAP,
                                 max_dt=MAX_POSE_DT):
    """
    Count sign changes in a series of (frame_index, timestamp, y) tuples.

    Accepts successive valid pose samples separated by up to ``max_df``
    frames and ``max_dt`` seconds — this is what makes vertical reversal
    detection work when pose inference is sparse. A pair that exceeds
    either bound is skipped and resets the running sign, so a long pose
    outage cannot bridge two unrelated reversal events.
    """
    n_reversals = 0
    n_deltas = 0
    last_sign = 0
    prev_obs = None
    for obs in pairs:
        if prev_obs is not None:
            df = obs[0] - prev_obs[0]
            dt = obs[1] - prev_obs[1]
            if 1 <= df <= max_df and 0.0 < dt <= max_dt:
                n_deltas += 1
                d = obs[2] - prev_obs[2]
                if abs(d) > min_delta_norm:
                    sign = 1 if d > 0 else -1
                    if last_sign != 0 and sign != last_sign:
                        n_reversals += 1
                    last_sign = sign
            else:
                last_sign = 0
        prev_obs = obs
    return n_reversals, n_deltas


def _autocorr_peak_fps(series, fps, min_period_s, max_period_s,
                       min_pairs_per_lag=MIN_PAIRS_PER_LAG):
    n = len(series)
    if n < MIN_PERIODICITY_SAMPLES:
        return 0.0, f"too_few_samples_{n}"
    lag_min = max(1, int(round(min_period_s * fps)))
    lag_max = int(round(max_period_s * fps))
    if lag_max <= lag_min:
        return 0.0, "invalid_lag_range"
    upper = min(lag_max, n - min_pairs_per_lag)
    if upper < lag_min:
        return 0.0, "insufficient_lag_range"
    s = np.asarray(series, dtype=np.float64)
    s = s - s.mean()
    full = np.correlate(s, s, mode="full")
    acf = full[n - 1:]
    if acf[0] < 1e-9:
        return 0.0, "flat_signal"
    acf = acf / acf[0]
    best = 0.0
    for lag in range(lag_min, upper + 1):
        v = float(acf[lag])
        if v > best:
            best = v
    return float(np.clip(best, 0.0, 1.0)), ""


# --------------------------------------------------------------------------- #
# Per-track state
# --------------------------------------------------------------------------- #
class GaitTrack:
    def __init__(self, track_id: int, fps: float):
        self.track_id = int(track_id)
        self.fps = float(fps)

        maxlen = max(90, int(np.ceil(HISTORY_SECONDS * self.fps)) + 15)
        self.history = deque(maxlen=maxlen)

        self.current_label = LABEL_UNCERTAIN
        self.pending_label = LABEL_UNCERTAIN
        self.pending_start_time = 0.0

        # Persistence: transition counter (v5 semantics)
        self.contrary_count = 0
        self.contrary_last_time = 0.0
        self.transition_reason = ""

        # Diagnostic streak counters
        self.static_streak = 0
        self.moving_streak = 0

        self.last_seen_frame = -1
        self.last_seen_time = 0.0

        # ---- Per-frame anchor baseline (bbox footpoint) ----------- #
        # Updated on every call while the track is alive. `prev_frame_index`
        # is read by main.py to detect tracking gaps, so the name must stay.
        self.prev_frame_index = -1
        self.prev_timestamp = 0.0
        self.prev_anchor_xy = None

        # ---- Per-leg pose baselines ------------------------------- #
        # Only updated on frames where the current frame actually carries
        # valid hip + ankle keypoints. Preserved across pose-skipped frames
        # so the next valid pose sample can compute velocity over the true
        # multi-frame interval (subject to MAX_POSE_FRAME_GAP / MAX_POSE_DT).
        self.prev_left_pose_frame_index = -1
        self.prev_left_pose_timestamp = 0.0
        self.prev_left_rel_norm = None

        self.prev_right_pose_frame_index = -1
        self.prev_right_pose_timestamp = 0.0
        self.prev_right_rel_norm = None

    def _reset_motion_baseline(self):
        # Anchor baseline
        self.prev_frame_index = -1
        self.prev_timestamp = 0.0
        self.prev_anchor_xy = None
        # Pose baselines
        self.prev_left_pose_frame_index = -1
        self.prev_left_pose_timestamp = 0.0
        self.prev_left_rel_norm = None
        self.prev_right_pose_frame_index = -1
        self.prev_right_pose_timestamp = 0.0
        self.prev_right_rel_norm = None

    # ------------------------------------------------------------------ #
    def update(
        self, frame_index, timestamp, bbox_height, bbox_xyxy, kp_xy, kp_conf,
    ):
        self.last_seen_frame = frame_index
        self.last_seen_time = timestamp
        prev_state = self.current_label

        def _kp(idx):
            c = float(kp_conf[idx]) if idx < len(kp_conf) else 0.0
            x, y = kp_xy[idx]
            ok = (c >= MIN_KEYPOINT_CONF
                  and np.isfinite(x) and np.isfinite(y))
            return np.array([x, y], dtype=np.float64) if ok else None, c

        la, la_conf = _kp(KP_LEFT_ANKLE)
        ra, ra_conf = _kp(KP_RIGHT_ANKLE)
        lh, _ = _kp(KP_LEFT_HIP)
        rh, _ = _kp(KP_RIGHT_HIP)

        hip_center = None
        if lh is not None and rh is not None:
            hip_center = (lh + rh) / 2.0
        elif lh is not None:
            hip_center = lh.copy()
        elif rh is not None:
            hip_center = rh.copy()

        # `pose_valid` means "this frame carries a usable pose sample".
        # It is the denominator for pose validity-fraction gates so that
        # deliberately skipped frames are not counted as failures.
        pose_valid = hip_center is not None

        bbox_h = max(1.0, float(bbox_height))

        # --- Anchor: bbox footpoint (cx, y2). ------------------------ #
        anchor_xy = None
        if bbox_xyxy is not None and len(bbox_xyxy) == 4:
            ax1, ay1, ax2, ay2 = (float(v) for v in bbox_xyxy)
            if all(np.isfinite(v) for v in (ax1, ay1, ax2, ay2)):
                anchor_xy = np.array(
                    [(ax1 + ax2) / 2.0, ay2], dtype=np.float64
                )

        left_rel_norm = None
        right_rel_norm = None
        if hip_center is not None:
            if la is not None:
                left_rel_norm = (la - hip_center) / bbox_h
            if ra is not None:
                right_rel_norm = (ra - hip_center) / bbox_h

        # ------------------------------------------------------------- #
        # Anchor velocity: per-frame, unchanged from v6.
        # ------------------------------------------------------------- #
        anchor_vel = None
        if self.prev_frame_index >= 0:
            df_a = frame_index - self.prev_frame_index
            dt_a = timestamp - self.prev_timestamp
            if df_a == 1 and 0.0 < dt_a <= MAX_DT_FOR_FEATURES:
                if (anchor_xy is not None
                        and self.prev_anchor_xy is not None):
                    disp = float(
                        np.linalg.norm(anchor_xy - self.prev_anchor_xy)
                    )
                    anchor_vel = disp / (bbox_h * dt_a)

        # ------------------------------------------------------------- #
        # Pose velocities: per-leg, cadence-aware.
        #
        # The pose baselines are only refreshed on frames that actually
        # contain the relevant keypoints. On pose-skipped frames the last
        # valid baseline is preserved so the next valid pose sample
        # computes velocity over the real sampling interval.
        # ------------------------------------------------------------- #
        left_vel_vec = None
        right_vel_vec = None
        left_vel_mag = None
        right_vel_mag = None
        left_pose_dt = None
        right_pose_dt = None

        if left_rel_norm is not None:
            if self.prev_left_rel_norm is not None:
                df_l = frame_index - self.prev_left_pose_frame_index
                dt_l = timestamp - self.prev_left_pose_timestamp
                if (1 <= df_l <= MAX_POSE_FRAME_GAP
                        and 0.0 < dt_l <= MAX_POSE_DT):
                    left_vel_vec = (
                        left_rel_norm - self.prev_left_rel_norm
                    ) / dt_l
                    left_vel_mag = float(np.linalg.norm(left_vel_vec))
                    left_pose_dt = float(dt_l)
            # Refresh baseline with this valid sample whether or not a
            # velocity was computed, so the next valid sample compares
            # against the most recent observation.
            self.prev_left_pose_frame_index = frame_index
            self.prev_left_pose_timestamp = timestamp
            self.prev_left_rel_norm = left_rel_norm.copy()

        if right_rel_norm is not None:
            if self.prev_right_rel_norm is not None:
                df_r = frame_index - self.prev_right_pose_frame_index
                dt_r = timestamp - self.prev_right_pose_timestamp
                if (1 <= df_r <= MAX_POSE_FRAME_GAP
                        and 0.0 < dt_r <= MAX_POSE_DT):
                    right_vel_vec = (
                        right_rel_norm - self.prev_right_rel_norm
                    ) / dt_r
                    right_vel_mag = float(np.linalg.norm(right_vel_vec))
                    right_pose_dt = float(dt_r)
            self.prev_right_pose_frame_index = frame_index
            self.prev_right_pose_timestamp = timestamp
            self.prev_right_rel_norm = right_rel_norm.copy()

        # Anchor baseline is refreshed every frame (bbox is per-frame).
        self.prev_frame_index = frame_index
        self.prev_timestamp = timestamp
        self.prev_anchor_xy = (
            anchor_xy.copy() if anchor_xy is not None else None
        )

        frame_has_new_evidence = (
            left_vel_mag is not None or right_vel_mag is not None
            or anchor_vel is not None
        )

        record = {
            "frame_index": int(frame_index),
            "timestamp": float(timestamp),
            "track_id": int(self.track_id),
            "bbox_height": bbox_h,
            "left_ankle_conf": float(la_conf),
            "right_ankle_conf": float(ra_conf),
            "left_ankle_abs": la,
            "right_ankle_abs": ra,
            "left_rel_norm": left_rel_norm,
            "right_rel_norm": right_rel_norm,
            "left_vel": left_vel_mag,
            "right_vel": right_vel_mag,
            "left_vel_vec": left_vel_vec,
            "right_vel_vec": right_vel_vec,
            "anchor_x": float(anchor_xy[0]) if anchor_xy is not None else None,
            "anchor_y": float(anchor_xy[1]) if anchor_xy is not None else None,
            "anchor_vel": anchor_vel,
            "kp_xy": kp_xy,
            "kp_conf": kp_conf,
            # Cadence-aware diagnostics
            "pose_valid": bool(pose_valid),
            "left_pose_dt": left_pose_dt,
            "right_pose_dt": right_pose_dt,
        }
        self.history.append(record)

        features = self._aggregate(reference_time=timestamp)
        record.update(features)

        self._update_streaks(features["vote_label"])
        self._apply_state_update(
            vote_label=features["vote_label"],
            timestamp=timestamp,
            frame_has_new_evidence=frame_has_new_evidence,
        )

        record["previous_state"] = prev_state
        record["classification"] = self.current_label
        record["classification_reason"] = (
            features.get("vote_reason", "") or ""
        )
        record["transition_reason"] = self.transition_reason
        record["contrary_count"] = self.contrary_count
        record["static_confirmation_count"] = self.static_streak
        record["moving_persistence_count"] = self.moving_streak
        return record

    def _update_streaks(self, vote_label: str):
        """Diagnostic streak counters; do not affect decisions."""
        if vote_label == LABEL_NOT_MOVING:
            self.static_streak += 1
            self.moving_streak = 0
        elif vote_label == LABEL_MOVING:
            self.moving_streak += 1
            self.static_streak = 0
        # UNCERTAIN leaves both streaks unchanged (pauses without resetting).

    # ------------------------------------------------------------------ #
    def _aggregate(self, reference_time: float) -> dict:
        hist = list(self.history)
        if not hist:
            return self._uncertain_features("no_history")

        # ============================================================= #
        # LONG WINDOW — anchor evaluation runs FIRST and is independent.
        # ============================================================= #
        long_recent = [
            r for r in hist
            if reference_time - r["timestamp"] <= STATIC_WINDOW_SECONDS
        ]
        long_span = (
            long_recent[-1]["timestamp"] - long_recent[0]["timestamp"]
            if len(long_recent) >= 2 else 0.0
        )

        # ---------- Anchor static evaluation ------------------------ #
        anchor_eval, anchor_score, anchor_diag = (
            self._evaluate_anchor_static(long_recent, long_span)
        )

        # ---------- Ankle static evaluation (cadence-aware) --------- #
        # Numerator: frames that carry both ankle positions plus at least
        # one valid velocity sample (i.e. an actual ankle velocity sample).
        long_usable = sum(
            1 for r in long_recent
            if (r["left_ankle_abs"] is not None
                and r["right_ankle_abs"] is not None
                and (r["left_vel"] is not None
                     or r["right_vel"] is not None))
        )
        # Denominator: frames that actually carried a usable pose sample.
        # This makes deliberately skipped pose frames neutral rather than
        # failed, which is essential when main.py schedules pose every N
        # frames.
        long_pose_valid = sum(
            1 for r in long_recent if r.get("pose_valid", False)
        )
        long_valid_fraction = (
            long_usable / float(long_pose_valid)
            if long_pose_valid > 0 else 0.0
        )

        long_vels = []
        for r in long_recent:
            if r["left_vel"] is not None:
                long_vels.append(r["left_vel"])
            if r["right_vel"] is not None:
                long_vels.append(r["right_vel"])
        static_sample_count = len(long_vels)
        static_median = None
        static_p90 = None
        static_low_frac = None
        if static_sample_count > 0:
            arr = np.asarray(long_vels, dtype=np.float64)
            static_median = float(np.median(arr))
            static_p90 = float(np.percentile(arr, 90))
            static_low_frac = float(
                (arr <= STATIC_LOW_VELOCITY_CUTOFF).mean()
            )

        left_y_pairs_long = [
            (r["frame_index"], r["timestamp"], float(r["left_rel_norm"][1]))
            for r in long_recent if r["left_rel_norm"] is not None
        ]
        right_y_pairs_long = [
            (r["frame_index"], r["timestamp"], float(r["right_rel_norm"][1]))
            for r in long_recent if r["right_rel_norm"] is not None
        ]
        l_rev_l, l_deltas_l = _count_reversals_consecutive(
            left_y_pairs_long, MIN_VERTICAL_DELTA_NORM)
        r_rev_l, r_deltas_l = _count_reversals_consecutive(
            right_y_pairs_long, MIN_VERTICAL_DELTA_NORM)
        static_vert_revs = l_rev_l + r_rev_l
        static_vert_deltas = l_deltas_l + r_deltas_l
        static_vert_available = static_vert_deltas >= MIN_VERTICAL_DELTAS
        static_vert_score = (
            static_vert_revs / float(static_vert_deltas)
            if static_vert_available else None
        )

        # ============================================================= #
        # SHORT WINDOW — MOVING eligibility only.
        # ============================================================= #
        short_recent = [
            r for r in hist
            if reference_time - r["timestamp"] <= MOVING_WINDOW_SECONDS
        ]
        mean_velocity = 0.0
        velocity_samples = 0
        velocity_sufficient = False
        alt_available = False
        alt_score = None
        alt_reason = ""
        alt_pairs_count = 0
        vert_available = False
        vert_score = None
        vert_reason = ""
        total_revs = 0
        total_deltas = 0
        period_available = False
        period_score = None
        period_reason = ""
        axis_x = None
        axis_y = None
        axis_quality = None
        support_count = 0
        left_vels = []
        right_vels = []
        short_eligible_reason = "insufficient_history"
        usable_short_frac = 0.0

        short_ok = False
        if len(short_recent) >= 2:
            short_span = (
                short_recent[-1]["timestamp"]
                - short_recent[0]["timestamp"]
            )
            if short_span < MIN_OBSERVATION_SECONDS:
                short_eligible_reason = (
                    f"insufficient_history_{short_span:.2f}s"
                )
            else:
                usable_short = sum(
                    1 for r in short_recent
                    if (r["left_ankle_abs"] is not None
                        and r["right_ankle_abs"] is not None
                        and (r["left_vel"] is not None
                             or r["right_vel"] is not None))
                )
                # Cadence-aware denominator: only frames that carried a
                # usable pose sample. Deliberately skipped frames must not
                # be counted as failures.
                pose_valid_short = sum(
                    1 for r in short_recent if r.get("pose_valid", False)
                )
                if pose_valid_short == 0:
                    short_eligible_reason = "no_pose_samples_short_window"
                else:
                    usable_short_frac = (
                        usable_short / float(pose_valid_short)
                    )
                    if usable_short_frac < MIN_VALID_FRACTION:
                        short_eligible_reason = (
                            f"low_usable_fraction_{usable_short_frac:.2f}"
                        )
                    else:
                        short_ok = True

        if short_ok:
            left_vels = [r["left_vel"] for r in short_recent
                         if r["left_vel"] is not None]
            right_vels = [r["right_vel"] for r in short_recent
                          if r["right_vel"] is not None]
            all_vels = left_vels + right_vels
            mean_velocity = float(np.mean(all_vels)) if all_vels else 0.0
            velocity_samples = len(all_vels)
            velocity_sufficient = velocity_samples >= MIN_VELOCITY_SAMPLES

            vec_pool = []
            for r in short_recent:
                if r["left_vel_vec"] is not None:
                    vec_pool.append(r["left_vel_vec"])
                if r["right_vel_vec"] is not None:
                    vec_pool.append(r["right_vel_vec"])
            axis, axis_quality = _estimate_walking_axis(vec_pool)
            if axis is not None:
                axis_x = float(axis[0])
                axis_y = float(axis[1])

            if axis is None:
                alt_reason = (
                    "insufficient_direction_samples"
                    if axis_quality is None
                    else f"direction_unreliable_q={axis_quality:.2f}"
                )
            else:
                signed_pairs = []
                for r in short_recent:
                    lv = r["left_vel_vec"]
                    rv = r["right_vel_vec"]
                    if lv is None or rv is None:
                        continue
                    signed_pairs.append((float(lv @ axis), float(rv @ axis)))
                alt_pairs_count = len(signed_pairs)
                if alt_pairs_count >= MIN_ALTERNATION_PAIRS:
                    pear = _pearson(
                        [p[0] for p in signed_pairs],
                        [p[1] for p in signed_pairs],
                    )
                    alt_score = float(max(0.0, -pear))
                    alt_available = True
                else:
                    alt_reason = f"too_few_pairs_{alt_pairs_count}"

            left_y_pairs = [
                (r["frame_index"], r["timestamp"],
                 float(r["left_rel_norm"][1]))
                for r in short_recent if r["left_rel_norm"] is not None
            ]
            right_y_pairs = [
                (r["frame_index"], r["timestamp"],
                 float(r["right_rel_norm"][1]))
                for r in short_recent if r["right_rel_norm"] is not None
            ]
            l_rev, l_deltas = _count_reversals_consecutive(
                left_y_pairs, MIN_VERTICAL_DELTA_NORM)
            r_rev, r_deltas = _count_reversals_consecutive(
                right_y_pairs, MIN_VERTICAL_DELTA_NORM)
            total_revs = l_rev + r_rev
            total_deltas = l_deltas + r_deltas
            vert_available = total_deltas >= MIN_VERTICAL_DELTAS
            if vert_available:
                vert_score = total_revs / float(total_deltas)
            else:
                vert_reason = f"too_few_deltas_{total_deltas}"

            # ---- Periodicity (cadence-aware, timestamp-resampled) -- #
            # Collect (frame_index, timestamp, velocity) triples, then
            # split into contiguous segments using the pose frame gap
            # bound (not the "must be adjacent" rule). Within a segment,
            # resample the velocity series onto a uniform time grid
            # using the median inter-sample interval before running
            # autocorrelation, so a given lag maps to a consistent time
            # delay regardless of whether individual pose samples were
            # separated by 1, 2, 4, or MAX_POSE_FRAME_GAP frames.
            vel_samples = []
            for r in short_recent:
                lv, rv = r["left_vel"], r["right_vel"]
                if lv is not None and rv is not None:
                    v = (lv + rv) / 2.0
                elif lv is not None:
                    v = lv
                elif rv is not None:
                    v = rv
                else:
                    continue
                vel_samples.append(
                    (r["frame_index"], r["timestamp"], v)
                )
            if not vel_samples:
                period_reason = "no_velocity_samples"
            else:
                # Segments of pose samples separated by gaps no larger
                # than MAX_POSE_FRAME_GAP.
                best_seg = []
                cur_seg = [vel_samples[0]]
                for i in range(1, len(vel_samples)):
                    df = vel_samples[i][0] - vel_samples[i - 1][0]
                    if 1 <= df <= MAX_POSE_FRAME_GAP:
                        cur_seg.append(vel_samples[i])
                    else:
                        if len(cur_seg) > len(best_seg):
                            best_seg = cur_seg
                        cur_seg = [vel_samples[i]]
                if len(cur_seg) > len(best_seg):
                    best_seg = cur_seg

                if len(best_seg) < 2:
                    period_reason = f"too_few_samples_{len(best_seg)}"
                else:
                    seg_ts = np.asarray(
                        [s[1] for s in best_seg], dtype=np.float64
                    )
                    seg_vs = np.asarray(
                        [s[2] for s in best_seg], dtype=np.float64
                    )
                    span = float(seg_ts[-1] - seg_ts[0])
                    dts = np.diff(seg_ts)
                    if span <= 0.0 or np.any(dts <= 0.0):
                        period_reason = "invalid_timestamps"
                    else:
                        median_dt = float(np.median(dts))
                        if median_dt <= 0.0:
                            period_reason = "invalid_sampling"
                        else:
                            # Uniform grid at the median cadence.
                            n_target = int(
                                np.round(span / median_dt)
                            ) + 1
                            if n_target < MIN_PERIODICITY_SAMPLES:
                                period_reason = (
                                    f"too_few_samples_{n_target}"
                                )
                            else:
                                t_uniform = np.linspace(
                                    seg_ts[0], seg_ts[-1], n_target
                                )
                                v_uniform = np.interp(
                                    t_uniform, seg_ts, seg_vs
                                )
                                # Use the actual spacing of the uniform
                                # grid (span / (n_target - 1)) rather
                                # than 1/median_dt; they differ when
                                # n_target is rounded.
                                effective_fps = (
                                    (n_target - 1) / span
                                )
                                period_score, period_reason = (
                                    _autocorr_peak_fps(
                                        v_uniform,
                                        fps=effective_fps,
                                        min_period_s=GAIT_MIN_PERIOD_S,
                                        max_period_s=GAIT_MAX_PERIOD_S,
                                    )
                                )
                                period_available = (period_reason == "")

            alt_support = (
                alt_available and alt_score is not None
                and alt_score >= ALT_MOVING_THRESHOLD
            )
            vert_support = (
                vert_available and vert_score is not None
                and vert_score >= VERT_MOVING_THRESHOLD
            )
            period_support = (
                period_available and period_score is not None
                and period_score >= PERIOD_MOVING_THRESHOLD
            )
            support_count = (
                int(alt_support) + int(vert_support) + int(period_support)
            )

        # ============================================================= #
        # ANKLE STATIC EVALUATION (v5 supporting path, preserved).
        # ============================================================= #
        static_ankle_evaluation = self._evaluate_static_ankle(
            span_s=long_span,
            valid_fraction=long_valid_fraction,
            sample_count=static_sample_count,
            median_v=static_median,
            p90_v=static_p90,
            low_fraction=static_low_frac,
            vert_available=static_vert_available,
            vert_score=static_vert_score,
            alt_available=alt_available,
            alt_score=alt_score,
            period_available=period_available,
            period_score=period_score,
        )

        # ---------- Pose support summary for diagnostics ----------- #
        pose_support_parts = []
        if alt_available and alt_score is not None \
                and alt_score >= ALT_MOVING_THRESHOLD:
            pose_support_parts.append(f"alt={alt_score:.2f}")
        if vert_available and vert_score is not None \
                and vert_score >= VERT_MOVING_THRESHOLD:
            pose_support_parts.append(f"vert={vert_score:.2f}")
        if period_available and period_score is not None \
                and period_score >= PERIOD_MOVING_THRESHOLD:
            pose_support_parts.append(f"period={period_score:.2f}")
        static_pose_evaluation = (
            "+".join(pose_support_parts) if pose_support_parts else ""
        )

        # ---- Informational confidence ------------------------------- #
        parts = [0.4 * min(1.0, mean_velocity /
                           max(MOVING_ANKLE_VELOCITY_THRESHOLD, 1e-9))]
        weights = [0.4]
        if alt_available and alt_score is not None:
            parts.append(0.2 * alt_score)
            weights.append(0.2)
        if vert_available and vert_score is not None:
            parts.append(0.2 * min(1.0, vert_score /
                                   max(VERT_MOVING_THRESHOLD, 1e-9)))
            weights.append(0.2)
        if period_available and period_score is not None:
            parts.append(0.2 * period_score)
            weights.append(0.2)
        conf = (
            float(np.clip(sum(parts) / sum(weights), 0.0, 1.0))
            if sum(weights) > 0 else 0.0
        )

        # ---- Vote --------------------------------------------------- #
        vote_label, vote_reason = self._classify_vote(
            mean_velocity=mean_velocity,
            velocity_sufficient=(short_ok and velocity_sufficient),
            alt_available=alt_available,
            alt_score=alt_score,
            vert_available=vert_available,
            vert_score=vert_score,
            period_available=period_available,
            period_score=period_score,
            static_ankle_evaluation=static_ankle_evaluation,
            static_anchor_evaluation=anchor_eval,
            anchor_score=anchor_score,
            support_count=support_count,
            short_eligible_reason=short_eligible_reason,
        )

        return {
            "ankle_displacement": mean_velocity,
            "left_leg_motion": (
                float(np.mean(left_vels)) if left_vels else None),
            "right_leg_motion": (
                float(np.mean(right_vels)) if right_vels else None),
            "alternation_score": alt_score,
            "alternation_reason": alt_reason,
            "alternation_available": alt_available,
            "alternation_pairs_count": alt_pairs_count,
            "vertical_motion_score": vert_score,
            "vertical_reason": vert_reason,
            "vertical_deltas_count": total_deltas,
            "vertical_reversals_count": total_revs,
            "periodicity_score": period_score,
            "periodicity_reason": period_reason,
            "periodicity_available": period_available,
            "velocity_samples_count": velocity_samples,
            "walking_axis_x": axis_x,
            "walking_axis_y": axis_y,
            "walking_axis_quality": axis_quality,
            "movement_support_count": support_count,
            "gait_confidence": conf,
            "static_window_span_s": long_span,
            "static_valid_fraction": long_valid_fraction,
            "static_sample_count": static_sample_count,
            "static_median_velocity": static_median,
            "static_p90_velocity": static_p90,
            "static_low_fraction": static_low_frac,
            "static_evaluation": static_ankle_evaluation,
            "static_anchor_evaluation": anchor_eval,
            "static_pose_evaluation": static_pose_evaluation,
            "static_evidence_score": anchor_score,
            "anchor_median_velocity": anchor_diag.get("median"),
            "anchor_p90_velocity": anchor_diag.get("p90"),
            "anchor_mad_velocity": anchor_diag.get("mad"),
            "anchor_net_displacement": anchor_diag.get("net_disp"),
            "anchor_valid_samples": anchor_diag.get("samples", 0),
            "anchor_valid_fraction": anchor_diag.get("valid_frac", 0.0),
            "short_usable_fraction": usable_short_frac,
            "vote_label": vote_label,
            "vote_reason": vote_reason,
        }

    # ------------------------------------------------------------------ #
    @staticmethod
    def _evaluate_anchor_static(long_recent, span_s):
        """
        Person-level anchor static evaluation (per-frame bbox footpoint).
        Unchanged from v6 — anchor velocities are computed from consecutive
        frames so this path does not care about pose cadence.
        """
        anchors = []
        for r in long_recent:
            ax = r.get("anchor_x")
            ay = r.get("anchor_y")
            if ax is None or ay is None:
                continue
            anchors.append((
                r["frame_index"], r["timestamp"],
                float(ax), float(ay), float(r["bbox_height"]),
            ))
        n = len(anchors)

        diag = {
            "median": None, "p90": None, "mad": None,
            "net_disp": None, "samples": 0,
            "valid_frac": (n / float(len(long_recent))
                           if long_recent else 0.0),
        }

        if span_s < MIN_STATIC_OBSERVATION_SECONDS:
            return (
                f"anchor_span_{span_s:.2f}s"
                f"<{MIN_STATIC_OBSERVATION_SECONDS:.1f}",
                0.0, diag,
            )
        if n < STATIC_ANCHOR_MIN_SAMPLES:
            return (
                f"anchor_samples_{n}<{STATIC_ANCHOR_MIN_SAMPLES}",
                0.0, diag,
            )
        if diag["valid_frac"] < STATIC_ANCHOR_VALID_FRACTION_MIN:
            return (
                f"anchor_valid_frac_{diag['valid_frac']:.2f}"
                f"<{STATIC_ANCHOR_VALID_FRACTION_MIN}",
                0.0, diag,
            )

        vels = []
        for i in range(1, n):
            f0, t0, x0, y0, h0 = anchors[i - 1]
            f1, t1, x1, y1, h1 = anchors[i]
            if f1 - f0 != 1:
                continue
            dt = t1 - t0
            if not (0.0 < dt <= MAX_DT_FOR_FEATURES):
                continue
            h = max(1.0, (h0 + h1) / 2.0)
            disp = float(np.hypot(x1 - x0, y1 - y0))
            vels.append(disp / (h * dt))

        if len(vels) < STATIC_ANCHOR_MIN_VELOCITY_SAMPLES:
            return (
                f"anchor_vel_samples_{len(vels)}"
                f"<{STATIC_ANCHOR_MIN_VELOCITY_SAMPLES}",
                0.0, diag,
            )

        arr = np.asarray(vels, dtype=np.float64)
        median_v = float(np.median(arr))
        p90_v = float(np.percentile(arr, 90))
        mad_v = float(np.median(np.abs(arr - median_v)))
        diag.update({
            "median": median_v, "p90": p90_v, "mad": mad_v,
            "samples": len(vels),
        })

        half = n // 2
        first_half = anchors[:half]
        second_half = anchors[half:]
        med_x1 = float(np.median([a[2] for a in first_half]))
        med_y1 = float(np.median([a[3] for a in first_half]))
        med_x2 = float(np.median([a[2] for a in second_half]))
        med_y2 = float(np.median([a[3] for a in second_half]))
        med_h = float(np.median([a[4] for a in anchors]))
        net_disp = (
            float(np.hypot(med_x2 - med_x1, med_y2 - med_y1))
            / max(1.0, med_h)
        )
        diag["net_disp"] = net_disp

        evaluation = ""
        if median_v > STATIC_ANCHOR_MEDIAN_VELOCITY_MAX:
            evaluation = (
                f"anchor_median_{median_v:.3f}"
                f">{STATIC_ANCHOR_MEDIAN_VELOCITY_MAX}"
            )
        elif p90_v > STATIC_ANCHOR_P90_VELOCITY_MAX:
            evaluation = (
                f"anchor_p90_{p90_v:.3f}"
                f">{STATIC_ANCHOR_P90_VELOCITY_MAX}"
            )
        elif mad_v > STATIC_ANCHOR_MAD_VELOCITY_MAX:
            evaluation = (
                f"anchor_mad_{mad_v:.3f}"
                f">{STATIC_ANCHOR_MAD_VELOCITY_MAX}"
            )
        elif net_disp > STATIC_ANCHOR_NET_DISPLACEMENT_MAX:
            evaluation = (
                f"anchor_net_{net_disp:.3f}"
                f">{STATIC_ANCHOR_NET_DISPLACEMENT_MAX}"
            )

        margins = [
            1.0 - min(1.0, median_v / STATIC_ANCHOR_MEDIAN_VELOCITY_MAX),
            1.0 - min(1.0, p90_v / STATIC_ANCHOR_P90_VELOCITY_MAX),
            1.0 - min(1.0, mad_v / STATIC_ANCHOR_MAD_VELOCITY_MAX),
            1.0 - min(1.0, net_disp / STATIC_ANCHOR_NET_DISPLACEMENT_MAX),
        ]
        score = float(np.clip(np.mean(margins), 0.0, 1.0))

        return evaluation, score, diag

    @staticmethod
    def _evaluate_static_ankle(
        span_s, valid_fraction, sample_count,
        median_v, p90_v, low_fraction,
        vert_available, vert_score,
        alt_available, alt_score,
        period_available, period_score,
    ) -> str:
        if span_s < MIN_STATIC_OBSERVATION_SECONDS:
            return f"span_{span_s:.2f}s<{MIN_STATIC_OBSERVATION_SECONDS:.1f}"
        if valid_fraction < MIN_VALID_FRACTION:
            return f"valid_frac_{valid_fraction:.2f}<{MIN_VALID_FRACTION}"
        if sample_count < STATIC_MIN_VELOCITY_SAMPLES:
            return f"samples_{sample_count}<{STATIC_MIN_VELOCITY_SAMPLES}"
        if median_v is None:
            return "median_unavailable"
        if median_v > STATIC_MEDIAN_VELOCITY_MAX:
            return f"median_{median_v:.3f}>{STATIC_MEDIAN_VELOCITY_MAX}"
        if p90_v is None:
            return "p90_unavailable"
        if p90_v > STATIC_P90_VELOCITY_MAX:
            return f"p90_{p90_v:.3f}>{STATIC_P90_VELOCITY_MAX}"
        if low_fraction is None:
            return "low_frac_unavailable"
        if low_fraction < STATIC_LOW_FRACTION_MIN:
            return f"low_frac_{low_fraction:.2f}<{STATIC_LOW_FRACTION_MIN}"
        if not vert_available:
            return "vertical_unavailable"
        if vert_score is None:
            return "vertical_unavailable"
        if vert_score > STATIC_VERT_MAX:
            return f"vert_{vert_score:.3f}>{STATIC_VERT_MAX}"
        if alt_available and alt_score is not None \
                and alt_score >= ALT_MOVING_THRESHOLD:
            return f"alt_{alt_score:.2f}>={ALT_MOVING_THRESHOLD}"
        if period_available and period_score is not None \
                and period_score >= PERIOD_MOVING_THRESHOLD:
            return f"period_{period_score:.2f}>={PERIOD_MOVING_THRESHOLD}"
        return ""

    @staticmethod
    def _uncertain_features(reason: str) -> dict:
        return {
            "ankle_displacement": None,
            "left_leg_motion": None,
            "right_leg_motion": None,
            "alternation_score": None,
            "alternation_reason": reason,
            "alternation_available": False,
            "alternation_pairs_count": 0,
            "vertical_motion_score": None,
            "vertical_reason": reason,
            "vertical_deltas_count": 0,
            "vertical_reversals_count": 0,
            "periodicity_score": None,
            "periodicity_reason": reason,
            "periodicity_available": False,
            "velocity_samples_count": 0,
            "walking_axis_x": None,
            "walking_axis_y": None,
            "walking_axis_quality": None,
            "movement_support_count": 0,
            "gait_confidence": 0.0,
            "static_window_span_s": 0.0,
            "static_valid_fraction": 0.0,
            "static_sample_count": 0,
            "static_median_velocity": None,
            "static_p90_velocity": None,
            "static_low_fraction": None,
            "static_evaluation": reason,
            "static_anchor_evaluation": reason,
            "static_pose_evaluation": "",
            "static_evidence_score": 0.0,
            "anchor_median_velocity": None,
            "anchor_p90_velocity": None,
            "anchor_mad_velocity": None,
            "anchor_net_displacement": None,
            "anchor_valid_samples": 0,
            "anchor_valid_fraction": 0.0,
            "short_usable_fraction": 0.0,
            "vote_label": LABEL_UNCERTAIN,
            "vote_reason": reason,
        }

    # ------------------------------------------------------------------ #
    @staticmethod
    def _classify_vote(
        mean_velocity,
        velocity_sufficient,
        alt_available, alt_score,
        vert_available, vert_score,
        period_available, period_score,
        static_ankle_evaluation,
        static_anchor_evaluation,
        anchor_score,
        support_count,
        short_eligible_reason="",
    ):
        """
        Priority:
          1. MOVING  (short-window evidence)
          2. NOT MOVING via anchor (primary)
          3. NOT MOVING via ankle (supporting / v5 compatibility)
          4. UNCERTAIN
        """
        # ---- 1. MOVING ---------------------------------------------- #
        if velocity_sufficient:
            if mean_velocity >= MOVING_ANKLE_VELOCITY_THRESHOLD:
                return LABEL_MOVING, f"velocity_high_v={mean_velocity:.3f}"
            if mean_velocity >= STATIONARY_ANKLE_VELOCITY_THRESHOLD:
                fired = []
                if alt_available and alt_score is not None \
                        and alt_score >= ALT_MOVING_THRESHOLD:
                    fired.append(f"alt={alt_score:.2f}")
                if vert_available and vert_score is not None \
                        and vert_score >= VERT_MOVING_THRESHOLD:
                    fired.append(f"vert={vert_score:.2f}")
                if period_available and period_score is not None \
                        and period_score >= PERIOD_MOVING_THRESHOLD:
                    fired.append(f"period={period_score:.2f}")
                if fired:
                    return (LABEL_MOVING,
                            f"velocity_mod_v={mean_velocity:.3f}_"
                            + "+".join(fired))

        # ---- 2. ANCHOR-BASED STATIC (primary) ----------------------- #
        if static_anchor_evaluation == "":
            if support_count < POSE_BLOCK_STATIC_SUPPORT_COUNT:
                return (LABEL_NOT_MOVING,
                        f"anchor_confirmed_score={anchor_score:.2f}")
            return (LABEL_UNCERTAIN,
                    f"anchor_static_pose_contradicts_"
                    f"support={support_count}")

        # ---- 3. ANKLE-BASED STATIC (supporting / v5 compat) --------- #
        if static_ankle_evaluation == "":
            return (LABEL_NOT_MOVING,
                    f"ankle_confirmed_score={anchor_score:.2f}")

        # ---- 4. UNCERTAIN ------------------------------------------- #
        if velocity_sufficient:
            return (LABEL_UNCERTAIN,
                    f"anchor:{static_anchor_evaluation}|"
                    f"ankle:{static_ankle_evaluation}")
        if short_eligible_reason:
            return (LABEL_UNCERTAIN,
                    f"short_{short_eligible_reason}|"
                    f"anchor:{static_anchor_evaluation}|"
                    f"ankle:{static_ankle_evaluation}")
        return (LABEL_UNCERTAIN,
                f"velocity_insufficient|"
                f"anchor:{static_anchor_evaluation}|"
                f"ankle:{static_ankle_evaluation}")

    # ------------------------------------------------------------------ #
    def _apply_state_update(
        self, vote_label: str, timestamp: float,
        frame_has_new_evidence: bool,
    ):
        prev = self.current_label
        self.transition_reason = ""

        if self.contrary_count > 0:
            if (timestamp - self.contrary_last_time
                    > MAX_GAP_FOR_COUNTER_PRESERVATION_SECONDS):
                self.contrary_count = 0

        if prev == LABEL_UNCERTAIN:
            if vote_label == LABEL_UNCERTAIN:
                self.pending_label = LABEL_UNCERTAIN
                self.pending_start_time = timestamp
                return
            if vote_label != self.pending_label:
                self.pending_label = vote_label
                self.pending_start_time = timestamp
            if (timestamp - self.pending_start_time) >= HYSTERESIS_SECONDS:
                self.current_label = vote_label
                self.contrary_count = 0
                self.contrary_last_time = 0.0
                self.pending_label = vote_label
                self.pending_start_time = timestamp
                self.transition_reason = (
                    f"initial_{vote_label.lower().replace(' ', '_')}"
                )
            return

        if not frame_has_new_evidence:
            return

        if prev == LABEL_MOVING:
            if vote_label == LABEL_NOT_MOVING:
                self.contrary_count += 1
                self.contrary_last_time = timestamp
                if self.contrary_count >= MOVING_TO_NOT_MOVING_FRAMES:
                    self.current_label = LABEL_NOT_MOVING
                    self.contrary_count = 0
                    self.contrary_last_time = 0.0
                    self.transition_reason = (
                        "moving_to_static_persistence"
                    )
            else:
                self.contrary_count = 0
            return

        if prev == LABEL_NOT_MOVING:
            if vote_label == LABEL_MOVING:
                self.contrary_count += 1
                self.contrary_last_time = timestamp
                if self.contrary_count >= NOT_MOVING_TO_MOVING_FRAMES:
                    self.current_label = LABEL_MOVING
                    self.contrary_count = 0
                    self.contrary_last_time = 0.0
                    self.transition_reason = (
                        "static_to_moving_persistence"
                    )
            else:
                self.contrary_count = 0
            return


# --------------------------------------------------------------------------- #
# Drawing helpers (unchanged from v5)
# --------------------------------------------------------------------------- #
def _draw_keypoints_and_skeleton(frame, kp_xy, kp_conf, color):
    for a, b in LOWER_BODY_SKELETON:
        if (a >= len(kp_xy) or b >= len(kp_xy)
                or kp_conf[a] < MIN_KEYPOINT_CONF
                or kp_conf[b] < MIN_KEYPOINT_CONF):
            continue
        pa, pb = kp_xy[a], kp_xy[b]
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        cv2.line(frame, (int(pa[0]), int(pa[1])),
                 (int(pb[0]), int(pb[1])),
                 color, 2, cv2.LINE_AA)
    for idx in (KP_LEFT_HIP, KP_RIGHT_HIP,
                KP_LEFT_KNEE, KP_RIGHT_KNEE,
                KP_LEFT_ANKLE, KP_RIGHT_ANKLE):
        if idx >= len(kp_xy) or kp_conf[idx] < MIN_KEYPOINT_CONF:
            continue
        p = kp_xy[idx]
        if not np.isfinite(p).all():
            continue
        cv2.circle(frame, (int(p[0]), int(p[1])), 3, color, -1, cv2.LINE_AA)


def _draw_bbox_label(frame, bbox, label, label_color, track_id):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), label_color, 2)
    text = f"ID {track_id} | {label}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    label_y = y1 - baseline - 4
    if label_y - th < 0:
        label_y = y1 + th + 4
    label_x = max(0, x1)
    bg_x2 = min(frame.shape[1], label_x + tw + 6)
    cv2.rectangle(frame, (label_x, label_y - th - 2),
                  (bg_x2, label_y + baseline), label_color, -1)
    cv2.putText(frame, text, (label_x + 3, label_y),
                font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def _draw_diagnostic_panel(frame, fps, tracked, moving, not_moving, uncertain):
    lines = [
        f"FPS: {fps:5.1f}",
        f"Tracked: {tracked}",
        f"MOVING: {moving}",
        f"NOT MOVING: {not_moving}",
        f"UNCERTAIN: {uncertain}",
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    pad = 8
    line_h = 18
    text_width = 0
    for line in lines:
        (w, _), _ = cv2.getTextSize(line, font, scale, thickness)
        text_width = max(text_width, w)
    panel_w = text_width + 2 * pad
    panel_h = len(lines) * line_h + 2 * pad
    x0, y0 = 10, 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h),
                  (35, 35, 35), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, dst=frame)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h),
                  (120, 120, 120), 1)
    y = y0 + pad + line_h - 4
    for line in lines:
        cv2.putText(frame, line, (x0 + pad, y),
                    font, scale, (220, 220, 220), thickness, cv2.LINE_AA)
        y += line_h


# --------------------------------------------------------------------------- #
# CSV schema — v5 columns preserved, v6 appended, v7 appended.
# --------------------------------------------------------------------------- #
CSV_FIELDS = [
    # --- v5 columns 1..46 (exact order preserved) --- #
    "frame_index",
    "timestamp",
    "track_id",
    "bbox_height",
    "left_ankle_confidence",
    "right_ankle_confidence",
    "left_ankle_x",
    "left_ankle_y",
    "right_ankle_x",
    "right_ankle_y",
    "left_ankle_velocity",
    "right_ankle_velocity",
    "left_ankle_rel_y_normalized",
    "right_ankle_rel_y_normalized",
    "ankle_displacement",
    "left_leg_motion",
    "right_leg_motion",
    "alternation_score",
    "alternation_reason",
    "vertical_motion_score",
    "vertical_reason",
    "periodicity_score",
    "periodicity_reason",
    "gait_confidence",
    "classification",
    "classification_reason",
    "walking_axis_x",
    "walking_axis_y",
    "walking_axis_quality",
    "alternation_available",
    "alternation_pairs_count",
    "velocity_samples_count",
    "vertical_deltas_count",
    "vertical_reversals_count",
    "periodicity_available",
    "movement_support_count",
    "static_window_span_s",
    "static_valid_fraction",
    "static_sample_count",
    "static_median_velocity",
    "static_p90_velocity",
    "static_low_fraction",
    "static_evaluation",
    "contrary_count",
    "previous_state",
    "transition_reason",
    # --- v6 appended diagnostics --- #
    "anchor_x",
    "anchor_y",
    "anchor_displacement",
    "anchor_median_velocity",
    "anchor_p90_velocity",
    "anchor_mad_velocity",
    "anchor_net_displacement",
    "anchor_valid_samples",
    "anchor_valid_fraction",
    "static_anchor_evaluation",
    "static_pose_evaluation",
    "static_evidence_score",
    "static_confirmation_count",
    "moving_persistence_count",
    # --- v7 appended cadence-aware diagnostics --- #
    "pose_valid",
    "left_pose_dt",
    "right_pose_dt",
    "short_usable_fraction",
]


def _fnum(value, fmt=".6f"):
    if value is None:
        return ""
    try:
        return format(float(value), fmt)
    except (TypeError, ValueError):
        return ""


def _record_to_row(rec: dict) -> list:
    la = rec.get("left_ankle_abs")
    ra = rec.get("right_ankle_abs")
    lrel = rec.get("left_rel_norm")
    rrel = rec.get("right_rel_norm")
    return [
        # v5 columns (exact order)
        rec["frame_index"],
        f"{rec['timestamp']:.6f}",
        rec["track_id"],
        _fnum(rec.get("bbox_height")),
        _fnum(rec.get("left_ankle_conf")),
        _fnum(rec.get("right_ankle_conf")),
        _fnum(la[0]) if la is not None else "",
        _fnum(la[1]) if la is not None else "",
        _fnum(ra[0]) if ra is not None else "",
        _fnum(ra[1]) if ra is not None else "",
        _fnum(rec.get("left_vel")),
        _fnum(rec.get("right_vel")),
        _fnum(lrel[1]) if lrel is not None else "",
        _fnum(rrel[1]) if rrel is not None else "",
        _fnum(rec.get("ankle_displacement")),
        _fnum(rec.get("left_leg_motion")),
        _fnum(rec.get("right_leg_motion")),
        _fnum(rec.get("alternation_score")),
        rec.get("alternation_reason", "") or "",
        _fnum(rec.get("vertical_motion_score")),
        rec.get("vertical_reason", "") or "",
        _fnum(rec.get("periodicity_score")),
        rec.get("periodicity_reason", "") or "",
        _fnum(rec.get("gait_confidence")),
        rec.get("classification", LABEL_UNCERTAIN),
        rec.get("classification_reason", "") or "",
        _fnum(rec.get("walking_axis_x")),
        _fnum(rec.get("walking_axis_y")),
        _fnum(rec.get("walking_axis_quality")),
        1 if rec.get("alternation_available") else 0,
        int(rec.get("alternation_pairs_count", 0) or 0),
        int(rec.get("velocity_samples_count", 0) or 0),
        int(rec.get("vertical_deltas_count", 0) or 0),
        int(rec.get("vertical_reversals_count", 0) or 0),
        1 if rec.get("periodicity_available") else 0,
        int(rec.get("movement_support_count", 0) or 0),
        _fnum(rec.get("static_window_span_s")),
        _fnum(rec.get("static_valid_fraction")),
        int(rec.get("static_sample_count", 0) or 0),
        _fnum(rec.get("static_median_velocity")),
        _fnum(rec.get("static_p90_velocity")),
        _fnum(rec.get("static_low_fraction")),
        rec.get("static_evaluation", "") or "",
        int(rec.get("contrary_count", 0) or 0),
        rec.get("previous_state", LABEL_UNCERTAIN),
        rec.get("transition_reason", "") or "",
        # v6 appended
        _fnum(rec.get("anchor_x")),
        _fnum(rec.get("anchor_y")),
        _fnum(rec.get("anchor_vel")),
        _fnum(rec.get("anchor_median_velocity")),
        _fnum(rec.get("anchor_p90_velocity")),
        _fnum(rec.get("anchor_mad_velocity")),
        _fnum(rec.get("anchor_net_displacement")),
        int(rec.get("anchor_valid_samples", 0) or 0),
        _fnum(rec.get("anchor_valid_fraction")),
        rec.get("static_anchor_evaluation", "") or "",
        rec.get("static_pose_evaluation", "") or "",
        _fnum(rec.get("static_evidence_score")),
        int(rec.get("static_confirmation_count", 0) or 0),
        int(rec.get("moving_persistence_count", 0) or 0),
        # v7 appended
        1 if rec.get("pose_valid") else 0,
        _fnum(rec.get("left_pose_dt")),
        _fnum(rec.get("right_pose_dt")),
        _fnum(rec.get("short_usable_fraction")),
    ]


# --------------------------------------------------------------------------- #
# Main processing
# --------------------------------------------------------------------------- #
def process_video(source: Path, model_path: str) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Video file not found: {source}")

    output_video = source.with_name(f"{source.stem}_gait.mp4")
    output_csv = source.with_name(f"{source.stem}_gait.csv")

    model = YOLO(model_path)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
        print(f"[WARN] Invalid FPS from video; defaulting to {fps}.")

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

    tracks: dict[int, GaitTrack] = {}

    frame_index = 0
    start_time = time.perf_counter()
    last_fps_print = start_time

    csv_file = open(output_csv, mode="w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(CSV_FIELDS)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp = frame_index / fps

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
                classes=[0],
            )

            counts = {
                LABEL_MOVING: 0,
                LABEL_NOT_MOVING: 0,
                LABEL_UNCERTAIN: 0,
            }
            tracked_ids_in_frame: set[int] = set()

            if results and len(results) > 0:
                r0 = results[0]
                boxes = getattr(r0, "boxes", None)
                keypoints = getattr(r0, "keypoints", None)

                if boxes is not None and keypoints is not None:
                    try:
                        xyxy = boxes.xyxy.cpu().numpy()
                        ids = (
                            boxes.id.cpu().numpy().astype(int)
                            if boxes.id is not None else None
                        )
                        kp_xy_all = keypoints.xy.cpu().numpy()
                        kp_conf_attr = getattr(keypoints, "conf", None)
                        kp_conf_all = (
                            kp_conf_attr.cpu().numpy()
                            if kp_conf_attr is not None else None
                        )
                    except Exception as exc:
                        print(
                            f"[WARN] frame {frame_index}: "
                            f"failed to read model tensors: {exc}"
                        )
                        xyxy = None
                        ids = None

                    if (xyxy is not None and ids is not None
                            and kp_xy_all is not None):
                        for i in range(len(xyxy)):
                            tid = int(ids[i])
                            tracked_ids_in_frame.add(tid)

                            x1, y1, x2, y2 = (
                                float(xyxy[i][0]), float(xyxy[i][1]),
                                float(xyxy[i][2]), float(xyxy[i][3]),
                            )
                            bbox_height = max(1.0, y2 - y1)

                            kp_xy = np.asarray(kp_xy_all[i], dtype=np.float64)
                            if kp_conf_all is not None:
                                kp_conf = np.asarray(
                                    kp_conf_all[i], dtype=np.float64
                                ).reshape(-1)
                            else:
                                kp_conf = np.ones(
                                    kp_xy.shape[0], dtype=np.float64
                                )

                            track = tracks.get(tid)
                            if track is None:
                                track = GaitTrack(tid, fps=fps)
                                tracks[tid] = track

                            if (track.prev_frame_index >= 0
                                    and frame_index
                                    - track.prev_frame_index > 1):
                                track._reset_motion_baseline()

                            rec = track.update(
                                frame_index=frame_index,
                                timestamp=timestamp,
                                bbox_height=bbox_height,
                                bbox_xyxy=(x1, y1, x2, y2),
                                kp_xy=kp_xy,
                                kp_conf=kp_conf,
                            )

                            label = rec["classification"]
                            counts[label] = counts.get(label, 0) + 1
                            color = LABEL_COLORS_BGR.get(
                                label, (255, 255, 255)
                            )

                            _draw_bbox_label(
                                frame, (x1, y1, x2, y2),
                                label, color, tid,
                            )
                            _draw_keypoints_and_skeleton(
                                frame, kp_xy, kp_conf, color,
                            )

                            csv_writer.writerow(_record_to_row(rec))

            expired = [
                tid for tid, tr in tracks.items()
                if tid not in tracked_ids_in_frame
                and (timestamp - tr.last_seen_time)
                > TRACK_MAX_IDLE_SECONDS
            ]
            for tid in expired:
                del tracks[tid]

            elapsed = time.perf_counter() - start_time
            live_fps = (
                (frame_index + 1) / elapsed if elapsed > 0 else 0.0
            )
            _draw_diagnostic_panel(
                frame,
                fps=live_fps,
                tracked=len(tracked_ids_in_frame),
                moving=counts[LABEL_MOVING],
                not_moving=counts[LABEL_NOT_MOVING],
                uncertain=counts[LABEL_UNCERTAIN],
            )

            writer.write(frame)
            frame_index += 1

            now = time.perf_counter()
            if now - last_fps_print >= 2.0:
                last_fps_print = now
                print(
                    f"[INFO] frame={frame_index} "
                    f"fps={live_fps:.1f} "
                    f"tracks={len(tracked_ids_in_frame)} "
                    f"moving={counts[LABEL_MOVING]} "
                    f"not_moving={counts[LABEL_NOT_MOVING]} "
                    f"uncertain={counts[LABEL_UNCERTAIN]} "
                    f"active_tracks={len(tracks)}"
                )

    finally:
        cap.release()
        writer.release()
        csv_file.close()

    total_elapsed = time.perf_counter() - start_time
    avg_fps = frame_index / total_elapsed if total_elapsed > 0 else 0.0
    print(
        f"[DONE] {frame_index} frames in {total_elapsed:.1f}s "
        f"({avg_fps:.1f} fps avg)"
    )
    print(f"[DONE] Video: {output_video}")
    print(f"[DONE] CSV  : {output_csv}")


# --------------------------------------------------------------------------- #
# CLI (unchanged from v5)
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone pedestrian movement classifier using "
            "YOLO26-Pose + ByteTrack."
        )
    )
    parser.add_argument(
        "--source", required=True, type=str,
        help="Path to the input test video.",
    )
    parser.add_argument(
        "--model", default="yolo26n-pose.pt", type=str,
        help=(
            "Path or name of the YOLO26 pose model "
            "(default: yolo26n-pose.pt)."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_video(Path(args.source), args.model)


if __name__ == "__main__":
    main()