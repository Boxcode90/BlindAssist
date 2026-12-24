"""
Temporal, camera-compensated pedestrian movement estimation from pose
ground-contact points.

Camera-motion convention (verified against motion/camera_motion.py and
motion/object_motion.py):
    CameraMotionResult.homography maps previous-frame -> current-frame
    points in original image pixels: p_curr ~= H @ p_prev.
    CameraMotionResult.camera_translation is the median of (curr - prev),
    same direction.

Compensation used here:
    with H :                comp = p_curr - H(p_prev)
    else with (cx, cy) :    comp = (p_curr - p_prev) - (cx, cy)

Strictness rules (v3):
    * Displacement is only measured when frame_index - last == 1. Any other
      gap resets the baseline and returns measurement_valid=False.
    * Baseline is invalidated on: missing contact, non-finite/malformed
      footpoint, non-finite dt, source transition, implausible raw jump,
      camera-compensation failure, implausible compensated jump.
    * Baseline invalidation resets current_label to "uncertain". Recovery
      requires max(2, hysteresis_frames) consecutive valid measurements
      before any definitive "moving" or "stationary" classification is
      reported. This is intentionally conservative.
    * Deadband (magnitude strictly between stop and start thresholds)
      preserves the last confirmed state and cancels any pending
      transition.
    * Non-numeric / NaN / infinite / bool frame_index or timestamp inputs
      are rejected without modifying track state. Invalid timestamps are
      reported as None, never coerced to 0.0.
    * Track IDs must be non-negative plain Python ints (not bool, not
      float, not str). Invalid IDs are skipped, never coerced.
    * No contact -> source="unavailable" (never "bbox_fallback").
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

try:
    from motion.pose_estimator import (
        PoseGroundContact,
        SOURCE_BBOX_FALLBACK,
    )
except ImportError:  # pragma: no cover
    PoseGroundContact = object  # type: ignore
    SOURCE_BBOX_FALLBACK = "bbox_fallback"


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
MOVEMENT_STATE_MOVING = "moving"
MOVEMENT_STATE_STATIONARY = "stationary"
MOVEMENT_STATE_UNCERTAIN = "uncertain"

SOURCE_OUTPUT_POSE = "pose"
SOURCE_OUTPUT_BBOX_FALLBACK = "bbox_fallback"
SOURCE_OUTPUT_UNAVAILABLE = "unavailable"


@dataclass
class PedestrianMotionResult:
    """
    One pedestrian's motion estimate for one frame.

    All pixel quantities are in the ORIGINAL image coordinate system.
    Missing / invalid values are None, never zero.

    `source` is one of:
        "pose"          — pose-derived ankle ground-contact
        "bbox_fallback" — bbox bottom-centre (from PoseGroundContact)
        "unavailable"   — no contact was supplied for this track

    `timestamp` is None when the caller-supplied timestamp was non-numeric,
    NaN, or infinite. It is never coerced to 0.0.

    `measurement_valid` is True only when a compensated delta was actually
    computed against a previous consecutive-frame baseline.

    `movement_state` is always "uncertain" whenever `measurement_valid`
    is False, or whenever hysteresis has not yet accumulated enough
    matching frames.

    `frame_index` is -1 only when the caller passed an invalid frame index;
    in that case all fields except `track_id`, `frame_index`, `timestamp`,
    `source`, `movement_state`, `measurement_valid`, `camera_compensation_valid`,
    `confidence`, and `reason` are None / defaults.
    """
    track_id: int
    frame_index: int
    timestamp: Optional[float]
    footpoint_x: Optional[float]
    footpoint_y: Optional[float]
    source: str
    raw_dx: Optional[float]
    raw_dy: Optional[float]
    compensated_dx: Optional[float]
    compensated_dy: Optional[float]
    displacement_magnitude: Optional[float]
    velocity_px_per_second: Optional[float]
    movement_state: str
    measurement_valid: bool
    camera_compensation_valid: bool
    confidence: float
    reason: str


# --------------------------------------------------------------------------- #
# Internal state
# --------------------------------------------------------------------------- #
@dataclass
class _TrackState:
    last_frame_index: int
    last_timestamp: float
    last_footpoint_x: float
    last_footpoint_y: float
    last_source: str
    current_label: str
    pending_label: str
    pending_count: int
    ema_magnitude: Optional[float]
    consecutive_invalid: int
    last_valid_frame_index: int
    baseline_valid: bool = True


# --------------------------------------------------------------------------- #
# Estimator
# --------------------------------------------------------------------------- #
class PedestrianMotionEstimator:
    """
    Per-track temporal pedestrian movement estimation.

    Thresholds are image-space defaults, NOT calibrated for any specific
    video, and must be tuned by the caller.

    Pixel velocities are NOT metres per second.
    """

    def __init__(
        self,
        ema_alpha: float = 0.4,
        moving_start_px_per_frame: float = 3.0,
        moving_stop_px_per_frame: float = 1.0,
        hysteresis_frames: int = 3,
        max_frame_gap: int = 5,
        stale_after_invalid_frames: int = 30,
        max_raw_footpoint_jump_px: float = 200.0,
        max_compensated_jump_px: float = 100.0,
        person_class_names: Sequence[str] = ("person",),
    ):
        # ---- ema_alpha ------------------------------------------------- #
        if not self._is_finite_number(ema_alpha):
            raise ValueError(
                f"ema_alpha must be a finite number; got {ema_alpha!r}"
            )
        ema_alpha = float(ema_alpha)
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(
                f"ema_alpha must be in (0, 1]; got {ema_alpha}"
            )

        # ---- thresholds ------------------------------------------------- #
        if not self._is_finite_number(moving_start_px_per_frame):
            raise ValueError(
                "moving_start_px_per_frame must be a finite number; "
                f"got {moving_start_px_per_frame!r}"
            )
        if not self._is_finite_number(moving_stop_px_per_frame):
            raise ValueError(
                "moving_stop_px_per_frame must be a finite number; "
                f"got {moving_stop_px_per_frame!r}"
            )
        start = float(moving_start_px_per_frame)
        stop = float(moving_stop_px_per_frame)
        if stop < 0.0:
            raise ValueError(
                f"moving_stop_px_per_frame must be >= 0; got {stop}"
            )
        if start <= stop:
            raise ValueError(
                "moving_start_px_per_frame must be strictly greater than "
                f"moving_stop_px_per_frame; got start={start}, stop={stop}"
            )

        # ---- integer counts -------------------------------------------- #
        if isinstance(hysteresis_frames, bool) or not isinstance(hysteresis_frames, int):
            raise ValueError(
                f"hysteresis_frames must be int; got {hysteresis_frames!r}"
            )
        if hysteresis_frames < 1:
            raise ValueError(
                f"hysteresis_frames must be >= 1; got {hysteresis_frames}"
            )

        if isinstance(max_frame_gap, bool) or not isinstance(max_frame_gap, int):
            raise ValueError(
                f"max_frame_gap must be int; got {max_frame_gap!r}"
            )
        if max_frame_gap < 1:
            raise ValueError(
                f"max_frame_gap must be >= 1; got {max_frame_gap}"
            )

        if (isinstance(stale_after_invalid_frames, bool)
                or not isinstance(stale_after_invalid_frames, int)):
            raise ValueError(
                "stale_after_invalid_frames must be int; "
                f"got {stale_after_invalid_frames!r}"
            )
        if stale_after_invalid_frames < 1:
            raise ValueError(
                "stale_after_invalid_frames must be >= 1; "
                f"got {stale_after_invalid_frames}"
            )

        # ---- jump thresholds ------------------------------------------- #
        if not self._is_finite_number(max_raw_footpoint_jump_px):
            raise ValueError(
                "max_raw_footpoint_jump_px must be a finite number; "
                f"got {max_raw_footpoint_jump_px!r}"
            )
        if not self._is_finite_number(max_compensated_jump_px):
            raise ValueError(
                "max_compensated_jump_px must be a finite number; "
                f"got {max_compensated_jump_px!r}"
            )
        raw_jump = float(max_raw_footpoint_jump_px)
        comp_jump = float(max_compensated_jump_px)
        if raw_jump <= 0.0:
            raise ValueError(
                f"max_raw_footpoint_jump_px must be > 0; got {raw_jump}"
            )
        if comp_jump <= 0.0:
            raise ValueError(
                f"max_compensated_jump_px must be > 0; got {comp_jump}"
            )

        # ---- person_class_names ---------------------------------------- #
        # A plain string is iterable, so iterating it would silently
        # produce one entry per character. Reject it explicitly.
        if isinstance(person_class_names, str):
            raise ValueError(
                "person_class_names must be an iterable of class-name "
                "strings (e.g. ('person',)), not a single string; "
                f"got {person_class_names!r}"
            )
        try:
            person_names = frozenset(
                str(n).strip().lower() for n in person_class_names
            )
        except TypeError as exc:
            raise ValueError(
                "person_class_names must be an iterable of strings; "
                f"got {person_class_names!r}"
            ) from exc

        # ---- commit ---------------------------------------------------- #
        self.ema_alpha = ema_alpha
        self.moving_start_px_per_frame = start
        self.moving_stop_px_per_frame = stop
        self.hysteresis_frames = int(hysteresis_frames)
        self.max_frame_gap = int(max_frame_gap)
        self.stale_after_invalid_frames = int(stale_after_invalid_frames)
        self.max_raw_footpoint_jump_px = raw_jump
        self.max_compensated_jump_px = comp_jump
        self.person_class_names = person_names

        self._state: Dict[int, _TrackState] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def update(
        self,
        frame_index: int,
        timestamp,
        tracked_objects: Optional[Sequence] = None,
        pose_contacts: Optional[Dict[int, PoseGroundContact]] = None,
        camera_motion_result=None,
    ) -> Dict[int, PedestrianMotionResult]:
        """
        Process one frame.

        ``frame_index`` must be a plain Python ``int`` (not bool, not
        float, not negative). If it is not, uncertain results are returned
        for every current person track and *no* state is modified.

        ``timestamp`` may be any value; non-numeric / NaN / inf are treated
        as invalid and reported as ``None`` in results. Invalid timestamps
        never update track state.
        """
        if not self._valid_frame_index(frame_index):
            return self._uncertain_results_for_invalid_frame(
                timestamp, tracked_objects
            )

        if tracked_objects is None:
            tracked_objects = []
        if pose_contacts is None:
            pose_contacts = {}

        results: Dict[int, PedestrianMotionResult] = {}

        person_tracks = [
            obj for obj in tracked_objects if self._is_person_obj(obj)
        ]
        current_tids = set()
        for obj in person_tracks:
            tid = self._valid_track_id(obj)
            if tid is not None:
                current_tids.add(tid)

        # Purge state for tracks absent beyond max_frame_gap.
        stale_tids = [
            tid for tid, s in self._state.items()
            if tid not in current_tids
            and (frame_index - s.last_valid_frame_index) > self.max_frame_gap
        ]
        for tid in stale_tids:
            del self._state[tid]

        for obj in person_tracks:
            tid = self._valid_track_id(obj)
            if tid is None:
                continue
            contact = pose_contacts.get(tid)
            results[tid] = self._process_track(
                tid=tid,
                frame_index=frame_index,
                timestamp=timestamp,
                contact=contact,
                cam=camera_motion_result,
            )
        return results

    # ------------------------------------------------------------------ #
    def get_state_label(self, track_id: int) -> Optional[str]:
        """
        Return the confirmed movement label for ``track_id`` if it exists,
        else ``None``.

        ``track_id`` must be a non-negative plain Python ``int``; any other
        input (bool, float, string, negative, or unknown ID) yields ``None``.
        No implicit ``int(...)`` coercion is performed.
        """
        if isinstance(track_id, bool):
            return None
        if not isinstance(track_id, int):
            return None
        if track_id < 0:
            return None
        s = self._state.get(track_id)
        return s.current_label if s is not None else None

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Clear all per-track pedestrian motion history."""
        self._state.clear()

    # ================================================================== #
    # Validation helpers
    # ================================================================== #
    @staticmethod
    def _is_finite_number(x) -> bool:
        if isinstance(x, bool):
            return False
        if not isinstance(x, (int, float)):
            return False
        return math.isfinite(x)

    @staticmethod
    def _valid_frame_index(fi) -> bool:
        """Accept only non-negative plain Python ints (not bool)."""
        if isinstance(fi, bool):
            return False
        if not isinstance(fi, int):
            return False
        return fi >= 0

    @staticmethod
    def _valid_track_id(obj) -> Optional[int]:
        """
        Return the object's track_id if it is a valid non-negative plain
        Python ``int``. Reject bools, floats, strings, numpy integer
        types, and negative values rather than silently coercing with
        ``int()``.
        """
        tid = getattr(obj, "track_id", None)
        if isinstance(tid, bool):
            return None
        if not isinstance(tid, int):
            return None
        if tid < 0:
            return None
        return tid

    @staticmethod
    def _safe_timestamp(ts) -> Optional[float]:
        """Return a finite float, or None for anything invalid."""
        if isinstance(ts, bool):
            return None
        if not isinstance(ts, (int, float)):
            return None
        if not math.isfinite(ts):
            return None
        return float(ts)

    @classmethod
    def _valid_timestamp(cls, ts) -> bool:
        return cls._safe_timestamp(ts) is not None

    @staticmethod
    def _finite_or_none(x) -> Optional[float]:
        if x is None:
            return None
        try:
            v = float(x)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(v):
            return None
        return v

    @staticmethod
    def _safe_footpoint(contact):
        if contact is None:
            return None, None
        try:
            fx = float(contact.footpoint_x)
            fy = float(contact.footpoint_y)
        except (TypeError, ValueError, AttributeError):
            return None, None
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return None, None
        return fx, fy

    @staticmethod
    def _classify_source(contact) -> str:
        if contact is None:
            return SOURCE_OUTPUT_UNAVAILABLE
        if bool(getattr(contact, "pose_valid", False)):
            return SOURCE_OUTPUT_POSE
        return SOURCE_OUTPUT_BBOX_FALLBACK

    def _output_confidence(self, contact, source_class: str) -> float:
        if contact is None:
            return 0.0
        try:
            base = float(contact.confidence)
        except (TypeError, ValueError, AttributeError):
            base = 0.0
        if not math.isfinite(base):
            base = 0.0
        if source_class == SOURCE_OUTPUT_BBOX_FALLBACK:
            base *= 0.5
        if source_class == SOURCE_OUTPUT_UNAVAILABLE:
            base = 0.0
        return max(0.0, min(1.0, base))

    def _is_person_obj(self, obj) -> bool:
        """Single source of truth for person filtering (instance-level)."""
        name = str(getattr(obj, "class_name", "")).strip().lower()
        return name in self.person_class_names

    # ================================================================== #
    # Per-track state helpers
    # ================================================================== #
    def _invalidate_baseline_if_present(self, tid: int) -> None:
        state = self._state.get(tid)
        if state is None:
            return
        state.baseline_valid = False
        state.ema_magnitude = None
        state.current_label = MOVEMENT_STATE_UNCERTAIN
        state.pending_label = ""
        state.pending_count = 0
        state.consecutive_invalid += 1
        if state.consecutive_invalid >= self.stale_after_invalid_frames:
            del self._state[tid]

    def _invalidate_and_reset(
        self,
        tid: int,
        frame_index: int,
        timestamp: float,
        fx: float,
        fy: float,
        source_class: str,
    ) -> None:
        self._invalidate_baseline_if_present(tid)
        self._state[tid] = self._fresh_state(
            frame_index, timestamp, fx, fy, source_class
        )

    def _fresh_state(
        self,
        frame_index: int,
        timestamp: float,
        fx: float,
        fy: float,
        source_class: str,
    ) -> _TrackState:
        return _TrackState(
            last_frame_index=frame_index,
            last_timestamp=timestamp,
            last_footpoint_x=fx,
            last_footpoint_y=fy,
            last_source=source_class,
            current_label=MOVEMENT_STATE_UNCERTAIN,
            pending_label="",
            pending_count=0,
            ema_magnitude=None,
            consecutive_invalid=0,
            last_valid_frame_index=frame_index,
            baseline_valid=True,
        )

    # ================================================================== #
    # Threshold / camera helpers
    # ================================================================== #
    def _threshold_label(self, magnitude: float) -> str:
        if magnitude >= self.moving_start_px_per_frame:
            return MOVEMENT_STATE_MOVING
        if magnitude <= self.moving_stop_px_per_frame:
            return MOVEMENT_STATE_STATIONARY
        return MOVEMENT_STATE_UNCERTAIN

    def _compensate(
        self,
        prev_x: float,
        prev_y: float,
        curr_x: float,
        curr_y: float,
        cam,
    ):
        if cam is None or not bool(getattr(cam, "valid", False)):
            return None, None, "camera_motion_invalid"

        H = getattr(cam, "homography", None)
        if H is not None:
            projected = self._project_point(H, prev_x, prev_y)
            if projected is not None:
                dx = curr_x - projected[0]
                dy = curr_y - projected[1]
                if not (math.isfinite(dx) and math.isfinite(dy)):
                    return None, None, "non_finite_compensated_homography"
                return dx, dy, "homography"

        trans = getattr(cam, "camera_translation", None)
        if trans is not None:
            try:
                cam_dx = float(trans[0])
                cam_dy = float(trans[1])
            except (TypeError, ValueError, IndexError):
                return None, None, "invalid_camera_translation"
            if not (math.isfinite(cam_dx) and math.isfinite(cam_dy)):
                return None, None, "non_finite_camera_translation"
            dx = (curr_x - prev_x) - cam_dx
            dy = (curr_y - prev_y) - cam_dy
            if not (math.isfinite(dx) and math.isfinite(dy)):
                return None, None, "non_finite_compensated_translation"
            return dx, dy, "translation"

        if H is not None:
            return None, None, "invalid_homography_projection"
        return None, None, "no_camera_compensation_available"

    @staticmethod
    def _project_point(H, x: float, y: float):
        try:
            H_np = np.asarray(H, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if H_np.shape != (3, 3) or not np.isfinite(H_np).all():
            return None
        try:
            p = H_np @ np.array([x, y, 1.0], dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(p).all() or abs(float(p[2])) < 1e-9:
            return None
        px = float(p[0] / p[2])
        py = float(p[1] / p[2])
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        return px, py

    # ================================================================== #
    # Invalid-frame recovery
    # ================================================================== #
    def _uncertain_results_for_invalid_frame(
        self, timestamp, tracked_objects
    ) -> Dict[int, PedestrianMotionResult]:
        results: Dict[int, PedestrianMotionResult] = {}
        ts_safe = self._safe_timestamp(timestamp)
        for obj in (tracked_objects or []):
            if not self._is_person_obj(obj):
                continue
            tid = self._valid_track_id(obj)
            if tid is None:
                continue
            results[tid] = self._make_result(
                tid=tid,
                frame_index=-1,
                timestamp=ts_safe,
                contact=None,
                raw_dx=None,
                raw_dy=None,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason="invalid_frame_index",
            )
        return results

    # ================================================================== #
    # Per-track logic
    # ================================================================== #
    def _process_track(
        self,
        tid: int,
        frame_index: int,
        timestamp,
        contact: Optional["PoseGroundContact"],
        cam,
    ) -> PedestrianMotionResult:
        state = self._state.get(tid)

        # ---- 0. Timestamp validity (reject without touching state) ---- #
        ts_safe = self._safe_timestamp(timestamp)
        if ts_safe is None:
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=None,
                contact=contact,
                raw_dx=None,
                raw_dy=None,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason="invalid_timestamp",
            )

        # ---- 1. Footpoint extraction --------------------------------- #
        fx, fy = self._safe_footpoint(contact)

        # ---- 2. No contact -------------------------------------------- #
        if contact is None:
            self._invalidate_baseline_if_present(tid)
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=None,
                raw_dx=None,
                raw_dy=None,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason="no_contact",
            )

        # ---- 3. Malformed / non-finite footpoint ---------------------- #
        if fx is None or fy is None:
            self._invalidate_baseline_if_present(tid)
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=None,
                raw_dy=None,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason="invalid_footpoint",
            )

        source_class = self._classify_source(contact)

        # ---- 4. First observation or invalidated baseline ------------- #
        if state is None or not state.baseline_valid:
            self._state[tid] = self._fresh_state(
                frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=None,
                raw_dy=None,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason="baseline_established",
            )

        # ---- 5. Frame gap must be exactly 1 --------------------------- #
        gap = frame_index - state.last_frame_index
        if gap != 1:
            self._invalidate_and_reset(
                tid, frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=None,
                raw_dy=None,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason=f"frame_gap_{gap}",
            )

        # ---- 6. Timestamp monotonicity (finite, > 0) ------------------ #
        dt = ts_safe - state.last_timestamp
        if not (math.isfinite(dt) and dt > 0.0):
            self._invalidate_and_reset(
                tid, frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=None,
                raw_dy=None,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason="non_positive_dt",
            )

        # ---- 7. Source transition ------------------------------------- #
        if state.last_source != source_class:
            self._invalidate_and_reset(
                tid, frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=None,
                raw_dy=None,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason="source_transition",
            )

        # ---- 8. Raw displacement -------------------------------------- #
        raw_dx = fx - state.last_footpoint_x
        raw_dy = fy - state.last_footpoint_y
        raw_mag = math.hypot(raw_dx, raw_dy)
        if not math.isfinite(raw_mag):
            self._invalidate_and_reset(
                tid, frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=None,
                raw_dy=None,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason="non_finite_raw_magnitude",
            )

        # ---- 9. Implausible raw jump ---------------------------------- #
        if raw_mag > self.max_raw_footpoint_jump_px:
            self._invalidate_and_reset(
                tid, frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=raw_dx,
                raw_dy=raw_dy,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason="implausible_raw_jump",
            )

        # ---- 10. Camera compensation ---------------------------------- #
        comp_dx, comp_dy, cam_reason = self._compensate(
            state.last_footpoint_x,
            state.last_footpoint_y,
            fx,
            fy,
            cam,
        )
        if comp_dx is None or comp_dy is None:
            self._invalidate_and_reset(
                tid, frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=raw_dx,
                raw_dy=raw_dy,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=False,
                reason=cam_reason,
            )

        comp_mag = math.hypot(comp_dx, comp_dy)

        # ---- 11. Compensated magnitude / jump checks ------------------ #
        if not math.isfinite(comp_mag):
            self._invalidate_and_reset(
                tid, frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=raw_dx,
                raw_dy=raw_dy,
                comp_dx=None,
                comp_dy=None,
                magnitude=None,
                velocity=None,
                measurement_valid=False,
                cam_valid=True,
                reason="non_finite_compensated_magnitude",
            )

        if comp_mag > self.max_compensated_jump_px:
            self._invalidate_and_reset(
                tid, frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=raw_dx,
                raw_dy=raw_dy,
                comp_dx=comp_dx,
                comp_dy=comp_dy,
                magnitude=comp_mag,
                velocity=None,
                measurement_valid=False,
                cam_valid=True,
                reason="implausible_compensated_jump",
            )

        # ---- 12. Velocity --------------------------------------------- #
        velocity = comp_mag / dt
        if not math.isfinite(velocity):
            self._invalidate_and_reset(
                tid, frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=raw_dx,
                raw_dy=raw_dy,
                comp_dx=comp_dx,
                comp_dy=comp_dy,
                magnitude=comp_mag,
                velocity=None,
                measurement_valid=False,
                cam_valid=True,
                reason="non_finite_velocity",
            )

        # ---- 13. EMA -------------------------------------------------- #
        if state.ema_magnitude is None:
            ema = comp_mag
        else:
            ema = (
                self.ema_alpha * comp_mag
                + (1.0 - self.ema_alpha) * state.ema_magnitude
            )
        if not math.isfinite(ema):
            self._invalidate_and_reset(
                tid, frame_index, ts_safe, fx, fy, source_class
            )
            return self._make_result(
                tid=tid,
                frame_index=frame_index,
                timestamp=ts_safe,
                contact=contact,
                raw_dx=raw_dx,
                raw_dy=raw_dy,
                comp_dx=comp_dx,
                comp_dy=comp_dy,
                magnitude=comp_mag,
                velocity=velocity,
                measurement_valid=False,
                cam_valid=True,
                reason="non_finite_ema",
            )

        # ---- 14. Hysteresis (deadband preserves state) ---------------- #
        target_label = self._threshold_label(ema)
        transition_required = max(2, self.hysteresis_frames)

        if target_label == MOVEMENT_STATE_UNCERTAIN:
            # Deadband: preserve current confirmed label, cancel pending.
            state.pending_label = ""
            state.pending_count = 0
        elif target_label == state.current_label:
            # Already at target: cancel any pending transition.
            state.pending_label = ""
            state.pending_count = 0
        else:
            if target_label == state.pending_label:
                state.pending_count += 1
            else:
                state.pending_label = target_label
                state.pending_count = 1
            if state.pending_count >= transition_required:
                state.current_label = target_label
                state.pending_label = ""
                state.pending_count = 0

        # ---- 15. Commit state ----------------------------------------- #
        state.last_frame_index = frame_index
        state.last_timestamp = ts_safe
        state.last_footpoint_x = fx
        state.last_footpoint_y = fy
        state.last_source = source_class
        state.ema_magnitude = ema
        state.consecutive_invalid = 0
        state.last_valid_frame_index = frame_index
        state.baseline_valid = True

        # ---- 16. Result ----------------------------------------------- #
        return self._make_result(
            tid=tid,
            frame_index=frame_index,
            timestamp=ts_safe,
            contact=contact,
            raw_dx=raw_dx,
            raw_dy=raw_dy,
            comp_dx=comp_dx,
            comp_dy=comp_dy,
            magnitude=comp_mag,
            velocity=velocity,
            measurement_valid=True,
            cam_valid=True,
            reason=cam_reason,
        )

    # ================================================================== #
    # Result construction
    # ================================================================== #
    def _make_result(
        self,
        tid: int,
        frame_index: int,
        timestamp,
        contact,
        raw_dx: Optional[float],
        raw_dy: Optional[float],
        comp_dx: Optional[float],
        comp_dy: Optional[float],
        magnitude: Optional[float],
        velocity: Optional[float],
        measurement_valid: bool,
        cam_valid: bool,
        reason: str,
    ) -> PedestrianMotionResult:
        fx, fy = self._safe_footpoint(contact)
        source_class = self._classify_source(contact)
        confidence = self._output_confidence(contact, source_class)

        if measurement_valid and tid in self._state:
            movement_state = self._state[tid].current_label
        else:
            movement_state = MOVEMENT_STATE_UNCERTAIN

        return PedestrianMotionResult(
            track_id=int(tid),
            frame_index=int(frame_index),
            timestamp=self._safe_timestamp(timestamp),
            footpoint_x=fx,
            footpoint_y=fy,
            source=source_class,
            raw_dx=self._finite_or_none(raw_dx),
            raw_dy=self._finite_or_none(raw_dy),
            compensated_dx=self._finite_or_none(comp_dx),
            compensated_dy=self._finite_or_none(comp_dy),
            displacement_magnitude=self._finite_or_none(magnitude),
            velocity_px_per_second=self._finite_or_none(velocity),
            movement_state=movement_state,
            measurement_valid=bool(measurement_valid),
            camera_compensation_valid=bool(cam_valid),
            confidence=confidence,
            reason=reason,
        )