# motion/motion_classifier.py
"""
Per-track camera-compensated motion classifier.

Per-frame camera-compensated optical-flow magnitude is mapped to one of
three regimes:

    STRONG MOVING   mag >= moving_threshold   (dynamic)
    STRONG STATIC   mag <= static_threshold   (dynamic)
    DEADBAND        between the two — the current frame is genuinely
                    ambiguous
    INVALID         flow result missing / non-finite / malformed bbox /
                    camera compensation failed / negative magnitude /
                    duplicate flow record for this track

Public label semantics:
    * Strong evidence matching the confirmed label  -> report it.
    * Strong evidence contradicting it, before
      `hysteresis_frames` consecutive frames        -> report the
                                                        confirmed label
                                                        (held).
    * Strong evidence contradicting it, reaching
      `hysteresis_frames`                            -> flip and report
                                                        the new label.
    * Deadband                                       -> report **UNCERTAIN**.
                                                        Preserve confirmed
                                                        internally until
                                                        `max_deadband_hold_frames`
                                                        cumulative deadband
                                                        frames accrue
                                                        since the last strong
                                                        valid observation.
    * Invalid                                        -> report **UNCERTAIN**.
                                                        Clear pending.
                                                        Preserve confirmed
                                                        internally until
                                                        `max_invalid_hold_frames`
                                                        cumulative invalid
                                                        frames accrue
                                                        since the last strong
                                                        valid observation.
    * First strong valid measurement on a track
      with confirmed==UNCERTAIN                      -> report raw
                                                        immediately
                                                        (initial).
    * Track absent > `max_missing_frames`            -> state purged.

Counter semantics (requirement 1):
    `deadband_count` and `invalid_count` are *separate cumulative* counters.
    Each is reset to zero by a strong valid measurement. `deadband_count`
    increments only on deadband frames; `invalid_count` increments only on
    invalid frames. The two never consume each other's expiry allowance.
    Either counter exceeding its own limit independently expires
    `confirmed_label` to UNCERTAIN.

Duplicate handling (requirements 2 and 3):
    * If `optical_flow_results` contains more than one record for the same
      track_id, that track's flow is treated as INVALID for this frame —
      not first-wins, not last-wins. Reason: "duplicate_flow_result".
    * If `tracked_objects` contains more than one entry with the same
      track_id, only the first occurrence is processed. The rest are
      silently ignored so hysteresis cannot advance twice in one frame.

Config validation (requirement 4):
    Integer constructor arguments are strictly validated. Fractional floats,
    booleans, non-numeric values and out-of-range values raise ValueError.
    Whole-number floats (e.g. 3.0) are accepted to preserve loose callers;
    their values are used exactly (no truncation). `hysteresis_frames >= 1`;
    the two hold limits and `max_missing_frames` are >= 0 and >= 1
    respectively.

Negative magnitudes (requirement 5):
    A negative `compensated_median_flow_magnitude` is rejected as INVALID
    with reason "flow_magnitude_negative". It is never coerced to zero.

Backward compatibility:
    MotionClassification, MotionClassifier, update(tracked_objects,
    optical_flow_results), and all constructor keyword names are unchanged.
    `moving_threshold` still overrides `base_moving_threshold`.
    `static_threshold` is still accepted and ignored.
    The dynamic threshold calculation is unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Set, Tuple


MOTION_LABEL_MOVING = "MOVING"
MOTION_LABEL_STATIC = "STATIC"
MOTION_LABEL_UNCERTAIN = "UNCERTAIN"


@dataclass
class MotionClassification:
    label: str
    reason: str


@dataclass
class _TrackState:
    confirmed_label: str
    pending_target: Optional[str]
    pending_count: int
    # Cumulative counts since the last strong valid measurement.
    deadband_count: int
    invalid_count: int
    missing_frames: int


def _strict_int(value, name: str, min_value: int) -> int:
    """
    Strict integer validation for constructor arguments.

    Rejects bools (subclass of int in Python) and non-numeric types.
    Fractional floats are rejected. Whole-number floats are accepted as-is,
    since e.g. 3.0 is unambiguous and not a silent conversion. Range is
    enforced after type coercion.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not bool")
    if isinstance(value, int):
        iv = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(
                f"{name} must be an integer, got {value!r}"
            )
        iv = int(value)
    else:
        raise ValueError(
            f"{name} must be an integer, got {type(value).__name__}"
        )
    if iv < min_value:
        raise ValueError(
            f"{name} must be >= {min_value}, got {iv}"
        )
    return iv


class MotionClassifier:
    def __init__(
        self,
        base_moving_threshold: float = 2.0,
        moving_threshold: Optional[float] = None,
        static_threshold: Optional[float] = None,   # accepted but ignored
        hysteresis_frames: int = 3,
        max_invalid_hold_frames: int = 10,
        max_deadband_hold_frames: int = 10,
        max_missing_frames: int = 30,
    ):
        if moving_threshold is not None:
            base_moving_threshold = moving_threshold

        try:
            base_moving_threshold = float(base_moving_threshold)
        except (TypeError, ValueError):
            raise ValueError(
                "base_moving_threshold must be numeric"
            ) from None
        if not (
            math.isfinite(base_moving_threshold)
            and base_moving_threshold > 0
        ):
            raise ValueError(
                "base_moving_threshold must be finite and positive"
            )

        self.hysteresis_frames = _strict_int(
            hysteresis_frames, "hysteresis_frames", 1
        )
        self.max_invalid_hold_frames = _strict_int(
            max_invalid_hold_frames, "max_invalid_hold_frames", 0
        )
        self.max_deadband_hold_frames = _strict_int(
            max_deadband_hold_frames, "max_deadband_hold_frames", 0
        )
        self.max_missing_frames = _strict_int(
            max_missing_frames, "max_missing_frames", 1
        )

        self.base_moving_threshold = base_moving_threshold
        self._states: Dict[int, _TrackState] = {}

    # ------------------------------------------------------------------ #
    def _get_dynamic_threshold(
        self, bbox: Tuple[float, float, float, float]
    ) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        size = max(w, h)
        size_factor = max(0.5, min(1.5, size / 100.0))
        moving_threshold = self.base_moving_threshold * size_factor
        static_threshold = moving_threshold * 0.4
        return moving_threshold, static_threshold

    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_of(
        of_match,
    ) -> Tuple[
        bool,
        Optional[float],
        Optional[Tuple[float, float, float, float]],
        str,
    ]:
        mag_raw = getattr(
            of_match, "compensated_median_flow_magnitude", None
        )
        if mag_raw is None:
            return False, None, None, "flow_magnitude_missing"
        try:
            mag = float(mag_raw)
        except (TypeError, ValueError):
            return False, None, None, "flow_magnitude_non_numeric"
        if not math.isfinite(mag):
            return False, None, None, "flow_magnitude_non_finite"
        if mag < 0.0:
            return False, None, None, "flow_magnitude_negative"

        bbox_raw = getattr(of_match, "bbox", None)
        if bbox_raw is None:
            return False, None, None, "bbox_missing"
        try:
            if len(bbox_raw) != 4:
                return False, None, None, "bbox_malformed"
            x1, y1, x2, y2 = (float(v) for v in bbox_raw)
        except (TypeError, ValueError):
            return False, None, None, "bbox_malformed"
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return False, None, None, "bbox_non_finite"
        if x2 <= x1 or y2 <= y1:
            return False, None, None, "bbox_non_positive_size"

        return True, mag, (x1, y1, x2, y2), "ok"

    # ------------------------------------------------------------------ #
    def update(
        self,
        tracked_objects,
        optical_flow_results,
    ) -> Dict[int, MotionClassification]:
        results: Dict[int, MotionClassification] = {}

        for st in self._states.values():
            st.missing_frames += 1

        # ---- Build tid -> flow lookup; record duplicate tids ---------- #
        of_by_tid: Dict[int, object] = {}
        duplicate_tids: Set[int] = set()
        for of in (optical_flow_results or []):
            tid_raw = getattr(of, "track_id", None)
            try:
                tid = int(tid_raw)
            except (TypeError, ValueError):
                continue
            if tid in of_by_tid:
                duplicate_tids.add(tid)
            of_by_tid[tid] = of

        # ---- Dedupe tracked_objects by track_id (first wins) ---------- #
        seen_tids: Set[int] = set()
        unique_tracked = []
        for obj in (tracked_objects or []):
            try:
                tid = int(obj.track_id)
            except (TypeError, ValueError, AttributeError):
                continue
            if tid in seen_tids:
                # Requirement 3: process each unique track_id at most once.
                continue
            seen_tids.add(tid)
            unique_tracked.append((tid, obj))

        # ---- Per-track processing ------------------------------------- #
        for tid, _obj in unique_tracked:
            st = self._states.get(tid)
            if st is None:
                st = _TrackState(
                    confirmed_label=MOTION_LABEL_UNCERTAIN,
                    pending_target=None,
                    pending_count=0,
                    deadband_count=0,
                    invalid_count=0,
                    missing_frames=0,
                )
                self._states[tid] = st
            else:
                st.missing_frames = 0

            # ---- Case 1: invalid / missing / duplicate flow ----------- #
            of_match = of_by_tid.get(tid)
            is_duplicate = tid in duplicate_tids

            if is_duplicate:
                valid = False
                _mag = None
                _bbox = None
                reason = "duplicate_flow_result"
            elif of_match is None:
                valid = False
                _mag = None
                _bbox = None
                reason = "flow_result_missing"
            elif not bool(
                getattr(of_match, "compensation_valid", False)
            ):
                valid = False
                _mag = None
                _bbox = None
                reason = "flow_compensation_invalid"
            else:
                valid, _mag, _bbox, reason = self._validate_of(of_match)

            if not valid:
                # Deadband counter is untouched; only invalid is incremented.
                st.invalid_count += 1
                st.pending_target = None
                st.pending_count = 0

                expired = (
                    st.invalid_count > self.max_invalid_hold_frames
                )
                if expired:
                    st.confirmed_label = MOTION_LABEL_UNCERTAIN
                    reason = f"{reason}_state_expired"

                results[tid] = MotionClassification(
                    label=MOTION_LABEL_UNCERTAIN, reason=reason,
                )
                continue

            mag = _mag
            bbox = _bbox
            moving_thresh, static_thresh = self._get_dynamic_threshold(
                bbox
            )

            if mag >= moving_thresh:
                raw: Optional[str] = MOTION_LABEL_MOVING
            elif mag <= static_thresh:
                raw = MOTION_LABEL_STATIC
            else:
                raw = None  # deadband

            # ---- Case 2: deadband ------------------------------------ #
            if raw is None:
                # Invalid counter is untouched; only deadband is incremented.
                st.deadband_count += 1
                st.pending_target = None
                st.pending_count = 0

                prior_label = st.confirmed_label
                expired = (
                    st.deadband_count > self.max_deadband_hold_frames
                )
                if expired:
                    st.confirmed_label = MOTION_LABEL_UNCERTAIN

                reason = f"deadband_flow_{mag:.2f}"
                if prior_label != MOTION_LABEL_UNCERTAIN:
                    reason += f"_held_{prior_label}"
                else:
                    reason += "_no_confirmed"
                if expired:
                    reason += "_state_expired"

                results[tid] = MotionClassification(
                    label=MOTION_LABEL_UNCERTAIN, reason=reason,
                )
                continue

            # ---- Case 3: strong evidence ----------------------------- #
            # A strong valid measurement resets BOTH counters.
            st.deadband_count = 0
            st.invalid_count = 0

            if st.confirmed_label == MOTION_LABEL_UNCERTAIN:
                st.confirmed_label = raw
                st.pending_target = None
                st.pending_count = 0
                results[tid] = MotionClassification(
                    label=raw, reason=f"flow_{mag:.2f}_initial",
                )
                continue

            if st.confirmed_label == raw:
                st.pending_target = None
                st.pending_count = 0
                results[tid] = MotionClassification(
                    label=raw, reason=f"flow_{mag:.2f}",
                )
                continue

            if st.pending_target == raw:
                st.pending_count += 1
            else:
                st.pending_target = raw
                st.pending_count = 1

            if st.pending_count >= self.hysteresis_frames:
                st.confirmed_label = raw
                st.pending_target = None
                st.pending_count = 0
                results[tid] = MotionClassification(
                    label=raw, reason=f"flow_{mag:.2f}_confirmed",
                )
            else:
                results[tid] = MotionClassification(
                    label=st.confirmed_label,
                    reason=(
                        f"flow_{mag:.2f}_pending_"
                        f"{st.pending_count}/{self.hysteresis_frames}"
                    ),
                )

        # ---- Cleanup: expire states absent for too many frames -------- #
        stale_tids = [
            tid for tid, st in self._states.items()
            if st.missing_frames > self.max_missing_frames
        ]
        for tid in stale_tids:
            del self._states[tid]

        return results