"""
Image-space pedestrian collision-risk heuristic for BlindAssist.

IMPORTANT LIMITATIONS
---------------------
This module produces an IMAGE-SPACE PROXY risk score. It is NOT a
physically accurate probability of collision, and there is NO time-to-
collision in seconds here.

Every input consumed by this module is pixel-space or unitless:

    * bbox geometry (pixels)
    * bbox diagonal growth per frame (unitless ratio)
    * footpoint vertical position (normalized image coordinate)
    * camera-compensated pedestrian displacement (pixels / frame)
    * ground-reference normalized residual (unitless, bbox-relative)

Therefore:
    * No distance is claimed in metres.
    * No TTC is claimed in seconds.
    * Pixel velocity is never converted to m/s.
    * Missing or invalid measurements are treated as MISSING, never as
      zero.
    * When evidence is insufficient the result is UNCERTAIN, not LOW.

SIGNAL PHILOSOPHY
-----------------
Two signals are *primary* — they are the only signals that can, on their
own, indicate the pedestrian may be approaching the wearer:

    approach  : bbox diagonal growth per frame (image-space looming).
                This is the only genuine "getting closer" evidence we
                have. It is an IMAGE-SPACE HEURISTIC, not a distance.
    proximity : bbox size relative to image diagonal, and footpoint
                vertical position (low in image = closer, under a
                roughly-constant camera pitch). Also an IMAGE-SPACE
                HEURISTIC.

Two signals are *supporting* — they corroborate the primary signals
but cannot, on their own, indicate approaching collision:

    pedestrian_motion : camera-compensated image-space displacement of
                        the pedestrian's footpoint, size-normalized.
                        A pedestrian walking laterally across the frame
                        produces a high score here but is not, on its
                        own, a collision hazard.
    ground_motion     : bottom-centre residual against a ground-plane
                        homography. High values mean the pedestrian is
                        moving relative to the ground, not necessarily
                        that they are approaching the wearer.

As a consequence:
    * HIGH requires approach evidence. No amount of pedestrian motion
      or ground residual alone promotes a track to HIGH.
    * Strong approach must be corroborated by at least one of:
      non-trivial proximity, or motion evidence. Strong-but-uncorrobo-
      rated approach is capped at MEDIUM.
    * Proximity alone (e.g. a large stationary object nearby) is MEDIUM
      at most, and only when corroborated by motion.
    * A large bbox or a MOVING label alone never triggers HIGH.

HYSTERESIS
----------
Per-track state promotes and demotes through configurable counters.
    * A NEW track starts at UNCERTAIN, never at HIGH, and CANNOT be
      promoted on its first observation regardless of the configured
      threshold — even `promote_to_high_frames = 1` cannot promote a
      brand-new track on frame 1. The track must be observed at least
      twice before any non-UNCERTAIN level is reported.
    * An UNCERTAIN observation resets any pending promotion counter,
      and an unexpected intermediate observation also resets it.
    * Promotion to a target severity requires N consecutive raw
      observations of that target (N differs per target severity).
    * Demotion from a current severity requires M consecutive raw
      observations at or below the new target.
    * CONSECUTIVE-OBSERVATION CONTINUITY: a track that disappears and
      later reappears resets any pending promotion / demotion counters
      on the reappearing frame. A HIGH streak cannot carry across
      missing frames.
    * INVALID BBOX: an invalid bbox resets the pending promotion /
      demotion counters and the growth history. The result for that
      frame is UNCERTAIN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---- Public risk levels --------------------------------------------------
RISK_LOW = "LOW"
RISK_MEDIUM = "MEDIUM"
RISK_HIGH = "HIGH"
RISK_UNCERTAIN = "UNCERTAIN"

# Severity ordering used by the hysteresis logic. UNCERTAIN is deliberately
# not in the table; callers use _level_severity() which returns the
# internal _UNCERTAIN_SEV for it.
_RISK_SEVERITY = {RISK_LOW: 0, RISK_MEDIUM: 1, RISK_HIGH: 2}
_UNCERTAIN_SEV = -1


def _level_severity(level: str) -> int:
    """Map a level (including UNCERTAIN) to a comparable severity int."""
    if level == RISK_UNCERTAIN:
        return _UNCERTAIN_SEV
    return _RISK_SEVERITY[level]


# Labels accepted on MotionClassification.label. Used only as a confidence
# modifier — never as a primary risk signal.
_LABEL_MOVING = "MOVING"
_LABEL_STATIC = "STATIC"
_LABEL_UNCERTAIN = "UNCERTAIN"


# ---------------------------------------------------------------------- #
# Public result dataclass
# ---------------------------------------------------------------------- #
@dataclass
class RiskAssessment:
    """
    Per-track, per-frame risk decision.

    NOTE ON ``risk_score``: the value is populated for diagnostics even
    when ``risk_level`` is UNCERTAIN, but it is NOT meaningful unless
    ``risk_level`` is LOW, MEDIUM or HIGH. Downstream consumers must
    gate on ``risk_level`` and never derive alerts from a raw score.
    """

    track_id: int
    frame_index: int
    timestamp: float
    risk_level: str
    risk_score: float              # diagnostics only when UNCERTAIN
    risk_reason: str
    confidence: float              # feature-coverage proxy, not a probability

    # --- input validity flags ---
    bbox_valid: bool
    ground_motion_valid: bool
    pedestrian_motion_valid: bool
    motion_classification_valid: bool

    # --- diagnostics ---
    bbox_diag_px: Optional[float]
    bbox_diag_norm: Optional[float]
    bbox_growth_w: Optional[float]
    bbox_growth_h: Optional[float]
    footpoint_x_norm: Optional[float]
    footpoint_y_norm: Optional[float]

    # --- sub-scores (None = feature not available this frame) ---
    approach_score: Optional[float]
    proximity_score: Optional[float]
    pedestrian_motion_score: Optional[float]
    ground_motion_score: Optional[float]

    active_feature_count: int
    time_in_level_frames: int
    reason_codes: Tuple[str, ...] = ()

    # --- auxiliary metadata for CSV / display ---
    class_name: str = ""
    source_motion_label: str = ""


# ---------------------------------------------------------------------- #
# Internal per-track state
# ---------------------------------------------------------------------- #
@dataclass
class _TrackState:
    frames_since_seen: int = 0
    last_seen_frame: int = -1
    prev_bbox_diag_px: Optional[float] = None
    growth_ema: Optional[float] = None

    # Confirmed (post-hysteresis) level.
    risk_level: Optional[str] = None

    # Pending promotion toward up_target (severity int).
    up_counter: int = 0
    up_target: Optional[int] = None

    # Pending demotion toward down_target (severity int; -1 for UNCERTAIN).
    down_counter: int = 0
    down_target: Optional[int] = None

    # How many consecutive frames we have stayed at the confirmed level.
    frames_in_level: int = 0


# ---------------------------------------------------------------------- #
# Risk assessor
# ---------------------------------------------------------------------- #
class RiskAssessor:
    """
    Stateful, per-video pedestrian risk heuristic.

    Call ``update()`` exactly once per frame, after ``person_objects``,
    ``ground_motion.update()`` and ``pedestrian_motion.update()`` have
    all produced their current-frame results.
    """

    def __init__(
        self,
        # ---- score thresholds ----
        low_threshold: float = 25.0,
        high_threshold: float = 60.0,
        # ---- hysteresis ----
        promote_to_medium_frames: int = 2,
        promote_to_high_frames: int = 3,
        demote_from_medium_frames: int = 1,
        demote_from_high_frames: int = 2,
        # ---- gating ----
        min_features_for_level: int = 2,
        high_approach_gate: float = 0.40,
        high_proximity_gate: float = 0.65,
        motion_evidence_gate: float = 0.40,
        # ---- feature weights ----
        weight_approach: float = 0.35,
        weight_proximity: float = 0.30,
        weight_pedestrian_motion: float = 0.20,
        weight_ground_motion: float = 0.15,
        # ---- feature normalizers (heuristic, NOT calibrated) ----
        growth_per_frame_full: float = 0.03,
        proximity_diag_full: float = 0.40,
        footpoint_y_far: float = 0.40,
        footpoint_y_full: float = 0.95,
        relative_motion_full: float = 0.04,
        ground_norm_full: float = 0.10,
        # ---- temporal ----
        growth_ema_alpha: float = 0.40,
        stale_after_frames: int = 30,
        max_frame_gap_for_growth: int = 3,
    ):
        # --- thresholds ---
        if low_threshold <= 0.0 or high_threshold <= low_threshold:
            raise ValueError(
                "require 0 < low_threshold < high_threshold. "
                f"Got low={low_threshold}, high={high_threshold}"
            )

        # --- integer counters ---
        for name, val in (
            ("promote_to_medium_frames", promote_to_medium_frames),
            ("promote_to_high_frames", promote_to_high_frames),
            ("demote_from_medium_frames", demote_from_medium_frames),
            ("demote_from_high_frames", demote_from_high_frames),
            ("min_features_for_level", min_features_for_level),
            ("stale_after_frames", stale_after_frames),
            ("max_frame_gap_for_growth", max_frame_gap_for_growth),
        ):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{name} must be an int, got {val!r}")
            if val < 1:
                raise ValueError(f"{name} must be >= 1, got {val}")

        # --- float parameters ---
        for name, val in (
            ("high_approach_gate", high_approach_gate),
            ("high_proximity_gate", high_proximity_gate),
            ("motion_evidence_gate", motion_evidence_gate),
            ("weight_approach", weight_approach),
            ("weight_proximity", weight_proximity),
            ("weight_pedestrian_motion", weight_pedestrian_motion),
            ("weight_ground_motion", weight_ground_motion),
            ("growth_per_frame_full", growth_per_frame_full),
            ("proximity_diag_full", proximity_diag_full),
            ("relative_motion_full", relative_motion_full),
            ("ground_norm_full", ground_norm_full),
            ("growth_ema_alpha", growth_ema_alpha),
        ):
            f = float(val)
            if not math.isfinite(f) or f <= 0.0:
                raise ValueError(
                    f"{name} must be a positive finite number, got {val!r}"
                )
        if growth_ema_alpha > 1.0:
            raise ValueError("growth_ema_alpha must be in (0, 1]")
        if not (0.0 <= footpoint_y_far < footpoint_y_full <= 1.0):
            raise ValueError(
                "require 0 <= footpoint_y_far < footpoint_y_full <= 1"
            )

        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.promote_to_medium_frames = int(promote_to_medium_frames)
        self.promote_to_high_frames = int(promote_to_high_frames)
        self.demote_from_medium_frames = int(demote_from_medium_frames)
        self.demote_from_high_frames = int(demote_from_high_frames)
        self.min_features_for_level = int(min_features_for_level)
        self.high_approach_gate = float(high_approach_gate)
        self.high_proximity_gate = float(high_proximity_gate)
        self.motion_evidence_gate = float(motion_evidence_gate)

        self.weight_approach = float(weight_approach)
        self.weight_proximity = float(weight_proximity)
        self.weight_pedestrian_motion = float(weight_pedestrian_motion)
        self.weight_ground_motion = float(weight_ground_motion)

        self.growth_per_frame_full = float(growth_per_frame_full)
        self.proximity_diag_full = float(proximity_diag_full)
        self.footpoint_y_far = float(footpoint_y_far)
        self.footpoint_y_full = float(footpoint_y_full)
        self.relative_motion_full = float(relative_motion_full)
        self.ground_norm_full = float(ground_norm_full)

        self.growth_ema_alpha = float(growth_ema_alpha)
        self.stale_after_frames = int(stale_after_frames)
        self.max_frame_gap_for_growth = int(max_frame_gap_for_growth)

        self._track_state: Dict[int, _TrackState] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def update(
        self,
        tracked_objects: Sequence,
        frame_index: int,
        timestamp: float,
        image_width: int,
        image_height: int,
        motion_classifications: Optional[Dict[int, Any]] = None,
        ground_motion_result: Optional[Any] = None,
        pedestrian_motion_results: Optional[Dict[Any, Any]] = None,
    ) -> Dict[int, RiskAssessment]:
        """
        Evaluate risk for every track in ``tracked_objects``.

        Parameters
        ----------
        tracked_objects : sequence
            Objects exposing at least ``track_id`` and ``bbox``. Usually
            ``person_objects`` from ``main.py``.
        frame_index : int
            0-based frame index (diagnostics only).
        timestamp : float
            Frame timestamp (diagnostics only).
        image_width, image_height : int
            Current frame size, required for normalized proximity.
        motion_classifications : dict[int, MotionClassification], optional
            Per-track labels from ``MotionClassifier`` / GaitTrack. Used
            only as a small confidence modifier, never as a primary
            signal.
        ground_motion_result : GroundMotionResult, optional
            Result of ``ground_motion.update()`` this frame. Its
            ``.tracks`` dict is read per-track.
        pedestrian_motion_results : dict, optional
            Dict returned by ``pedestrian_motion.update()``. Keys are not
            assumed; a ``ped.track_id`` fallback lookup is used.
        """
        # 1) Age every tracked state by one frame.
        for st in self._track_state.values():
            st.frames_since_seen += 1

        # 2) Build per-tid lookup tables once.
        ground_by_tid: Dict[int, Any] = {}
        if ground_motion_result is not None:
            gt = getattr(ground_motion_result, "tracks", None)
            if isinstance(gt, dict):
                for tid, g in gt.items():
                    try:
                        ground_by_tid[int(tid)] = g
                    except (TypeError, ValueError):
                        continue

        ped_by_tid: Dict[int, Any] = {}
        if pedestrian_motion_results:
            for tid, ped in pedestrian_motion_results.items():
                try:
                    ped_by_tid[int(tid)] = ped
                except (TypeError, ValueError):
                    continue
            for ped in pedestrian_motion_results.values():
                try:
                    ptid = int(getattr(ped, "track_id"))
                except (TypeError, ValueError, AttributeError):
                    continue
                ped_by_tid.setdefault(ptid, ped)

        results: Dict[int, RiskAssessment] = {}

        for obj in (tracked_objects or []):
            try:
                tid = int(getattr(obj, "track_id"))
            except (TypeError, ValueError, AttributeError):
                continue

            state = self._track_state.get(tid)
            if state is None:
                state = _TrackState()
                self._track_state[tid] = state

            # Fix #1: capture the PREVIOUS last_seen and detect a
            # missing-frame gap BEFORE resetting state. Any gap breaks
            # consecutive-observation continuity, so pending promotion
            # and demotion counters must reset (a HIGH streak must not
            # carry across missing frames). Brand-new tracks have
            # frames_since_seen == 0 (they are not in the map at the
            # top-of-loop increment), so had_gap is False for them.
            had_gap = state.frames_since_seen > 1
            prev_last_seen = state.last_seen_frame
            state.frames_since_seen = 0
            state.last_seen_frame = int(frame_index)

            if had_gap:
                state.up_counter = 0
                state.up_target = None
                state.down_counter = 0
                state.down_target = None

            results[tid] = self._assess_one(
                obj=obj,
                tid=tid,
                frame_index=int(frame_index),
                timestamp=float(timestamp),
                image_width=int(image_width),
                image_height=int(image_height),
                state=state,
                prev_last_seen_frame=prev_last_seen,
                ground=ground_by_tid.get(tid),
                ped=ped_by_tid.get(tid),
                mc=(motion_classifications or {}).get(tid),
            )

        # 3) Stale cleanup.
        stale = [
            tid for tid, st in self._track_state.items()
            if st.frames_since_seen > self.stale_after_frames
        ]
        for tid in stale:
            del self._track_state[tid]

        return results

    def reset(self) -> None:
        """Drop all per-track state (e.g. between videos)."""
        self._track_state.clear()

    # ------------------------------------------------------------------ #
    # Per-track assessment
    # ------------------------------------------------------------------ #
    def _assess_one(
        self,
        obj: Any,
        tid: int,
        frame_index: int,
        timestamp: float,
        image_width: int,
        image_height: int,
        state: _TrackState,
        prev_last_seen_frame: int,
        ground: Optional[Any],
        ped: Optional[Any],
        mc: Optional[Any],
    ) -> RiskAssessment:
        class_name = str(getattr(obj, "class_name", "") or "")
        src_label = (
            str(getattr(mc, "label", "") or "") if mc is not None else ""
        )
        mc_valid = bool(
            mc is not None and src_label in
            (_LABEL_MOVING, _LABEL_STATIC, _LABEL_UNCERTAIN)
        )

        # --- bbox ---
        bbox = self._safe_bbox(getattr(obj, "bbox", None))
        if bbox is None:
            # Fix #2: invalid bbox resets the pending promotion /
            # demotion counters in addition to the growth history.
            # The result for this frame remains UNCERTAIN.
            state.prev_bbox_diag_px = None
            state.growth_ema = None
            state.up_counter = 0
            state.up_target = None
            state.down_counter = 0
            state.down_target = None
            return self._make_result(
                tid=tid, frame_index=frame_index, timestamp=timestamp,
                class_name=class_name, src_label=src_label,
                level=RISK_UNCERTAIN, score=0.0,
                reason="invalid_bbox",
                confidence=0.0,
                bbox_valid=False, ground_valid=False, ped_valid=False,
                mc_valid=mc_valid,
                bbox_diag_px=None, bbox_diag_norm=None,
                bbox_growth_w=None, bbox_growth_h=None,
                foot_x=None, foot_y=None,
                approach=None, proximity=None, ped_score=None,
                ground_score=None,
                active_features=0,
                state=state,
                reason_codes=("invalid_bbox",),
            )

        bx1, by1, bx2, by2 = bbox
        bw = bx2 - bx1
        bh = by2 - by1
        diag_px = float(math.hypot(bw, bh))
        image_diag = float(math.hypot(float(image_width), float(image_height)))
        diag_norm = (diag_px / image_diag) if image_diag > 0 else None

        # ------------------------------------------------------------------
        # bbox growth (image-space looming) — PRIMARY signal.
        #
        # Preferred source: TrackGroundMotion.bbox_width_change and
        # .bbox_height_change (raw bbox size change on the current frame).
        # Fallback: our own per-frame diagonal growth computed from the
        # PREVIOUS bbox diag we stored last time, but only when
        #   1 <= frame_index - prev_last_seen_frame <= max_gap_for_growth.
        # Uses the geometric-mean per-frame growth rate so gaps > 1 frame
        # are not miscounted as extreme single-frame growth.
        #
        # Fix #3: when the gap since the last observation exceeds
        # max_frame_gap_for_growth, the growth EMA is CLEARED *before*
        # current-frame growth is processed. This happens even when
        # GroundMotion supplies a valid bbox growth measurement, so
        # stale EMA is never blended with new evidence.
        # ------------------------------------------------------------------
        gap = frame_index - prev_last_seen_frame
        if gap > self.max_frame_gap_for_growth:
            state.growth_ema = None

        growth_w: Optional[float] = None
        growth_h: Optional[float] = None
        raw_growth: Optional[float] = None

        g = ground
        if g is not None and bool(getattr(g, "reference_valid", False)):
            gw = getattr(g, "bbox_width_change", None)
            gh = getattr(g, "bbox_height_change", None)
            if self._is_finite(gw) and self._is_finite(gh):
                growth_w = float(gw)
                growth_h = float(gh)
                candidate = 0.5 * (growth_w + growth_h)
                # Reject nonsense (detector glitch / scene cut).
                if abs(candidate) <= 2.0:
                    raw_growth = candidate

        if raw_growth is None and state.prev_bbox_diag_px is not None:
            prev_diag = state.prev_bbox_diag_px
            if prev_diag > 0.0:
                if 1 <= gap <= self.max_frame_gap_for_growth:
                    ratio = diag_px / prev_diag
                    if ratio > 0.0 and math.isfinite(ratio):
                        per_frame = ratio ** (1.0 / gap) - 1.0
                        if math.isfinite(per_frame) and abs(per_frame) <= 2.0:
                            raw_growth = per_frame

        if raw_growth is not None:
            if state.growth_ema is None:
                state.growth_ema = raw_growth
            else:
                a = self.growth_ema_alpha
                state.growth_ema = (
                    (1.0 - a) * state.growth_ema + a * raw_growth
                )

        state.prev_bbox_diag_px = diag_px

        # ------------------------------------------------------------------
        # pedestrian motion
        # ------------------------------------------------------------------
        ped_valid = False
        foot_x: Optional[float] = None
        foot_y: Optional[float] = None
        ped_disp: Optional[float] = None
        if ped is not None:
            if bool(getattr(ped, "measurement_valid", False)):
                ped_valid = True
            fx = getattr(ped, "footpoint_x", None)
            fy = getattr(ped, "footpoint_y", None)
            if self._is_finite(fx) and image_width > 0:
                foot_x = float(fx) / float(image_width)
            if self._is_finite(fy) and image_height > 0:
                foot_y = float(fy) / float(image_height)
            d = getattr(ped, "displacement_magnitude", None)
            if ped_valid and self._is_finite(d):
                ped_disp = float(d)

        # ------------------------------------------------------------------
        # ground motion
        # ------------------------------------------------------------------
        ground_valid = bool(
            g is not None and bool(getattr(g, "reference_valid", False))
        )
        ground_norm: Optional[float] = None
        if ground_valid:
            nr = getattr(g, "normalized_residual", None)
            if self._is_finite(nr):
                ground_norm = abs(float(nr))

        # ------------------------------------------------------------------
        # sub-scores
        # ------------------------------------------------------------------
        approach_score = self._score_approach(state.growth_ema)
        proximity_score = self._score_proximity(diag_norm, foot_y)
        ped_motion_score = self._score_pedestrian_motion(ped_disp, diag_px)
        ground_score = self._score_ground_motion(ground_norm)

        # ------------------------------------------------------------------
        # combined score
        # ------------------------------------------------------------------
        score, active_count = self._combine_score(
            approach=approach_score,
            proximity=proximity_score,
            ped_motion=ped_motion_score,
            ground=ground_score,
        )

        # ------------------------------------------------------------------
        # raw level (pre-hysteresis)
        # ------------------------------------------------------------------
        raw_level = self._map_level(
            score=score,
            approach=approach_score,
            proximity=proximity_score,
            ped_motion=ped_motion_score,
            ground=ground_score,
            active_count=active_count,
        )

        # ------------------------------------------------------------------
        # confidence
        # ------------------------------------------------------------------
        confidence = self._confidence(
            active_count=active_count,
            ground=ground_score,
            ped=ped_motion_score,
            mc=mc,
        )

        # ------------------------------------------------------------------
        # hysteresis
        # ------------------------------------------------------------------
        level, _, _, frames_in_level = self._apply_hysteresis(
            state=state, raw_level=raw_level,
        )

        # ------------------------------------------------------------------
        # reason codes
        # ------------------------------------------------------------------
        codes = self._reason_codes(
            approach=approach_score,
            proximity=proximity_score,
            ped_motion=ped_motion_score,
            ground=ground_score,
            active_count=active_count,
        )
        reason = "; ".join(codes) if codes else "no_signal"

        return self._make_result(
            tid=tid, frame_index=frame_index, timestamp=timestamp,
            class_name=class_name, src_label=src_label,
            level=level,
            score=score if score is not None else 0.0,
            reason=reason,
            confidence=confidence,
            bbox_valid=True, ground_valid=ground_valid,
            ped_valid=ped_valid, mc_valid=mc_valid,
            bbox_diag_px=diag_px, bbox_diag_norm=diag_norm,
            bbox_growth_w=growth_w, bbox_growth_h=growth_h,
            foot_x=foot_x, foot_y=foot_y,
            approach=approach_score, proximity=proximity_score,
            ped_score=ped_motion_score, ground_score=ground_score,
            active_features=active_count,
            state=state,
            reason_codes=tuple(codes),
        )

    # ------------------------------------------------------------------ #
    # Sub-scores
    # ------------------------------------------------------------------ #
    def _score_approach(self, growth_ema: Optional[float]) -> Optional[float]:
        """
        Image-space looming — the ONLY genuine "getting closer" evidence.

        Returns None when growth is unavailable; returns 0.0 for
        receding objects (negative growth). Clamped to [0, 1].
        """
        if growth_ema is None or not math.isfinite(growth_ema):
            return None
        if growth_ema <= 0.0:
            return 0.0
        return min(1.0, growth_ema / self.growth_per_frame_full)

    def _score_proximity(
        self,
        diag_norm: Optional[float],
        foot_y_norm: Optional[float],
    ) -> Optional[float]:
        """
        Image-space proximity — bbox size relative to image diagonal, and
        footpoint vertical position under a roughly-constant camera pitch.

        Proximity alone is capped at MEDIUM in the level mapping.
        """
        signals: List[float] = []
        if (diag_norm is not None and math.isfinite(diag_norm)
                and diag_norm > 0.0):
            signals.append(min(1.0, diag_norm / self.proximity_diag_full))
        if foot_y_norm is not None and math.isfinite(foot_y_norm):
            y = max(0.0, min(1.0, foot_y_norm))
            if y <= self.footpoint_y_far:
                signals.append(0.0)
            else:
                denom = self.footpoint_y_full - self.footpoint_y_far
                if denom <= 0.0:
                    signals.append(1.0 if y > self.footpoint_y_far else 0.0)
                else:
                    signals.append(min(1.0, (y - self.footpoint_y_far) / denom))
        if not signals:
            return None
        return float(sum(signals) / len(signals))

    def _score_pedestrian_motion(
        self,
        disp_px: Optional[float],
        bbox_diag_px: float,
    ) -> Optional[float]:
        """
        Size-normalized image-space pedestrian displacement.

        SUPPORTING signal. A pedestrian moving laterally across the
        frame produces a high score here without approaching the
        wearer, which is why this signal is never sufficient on its own
        for HIGH.
        """
        if disp_px is None or not math.isfinite(disp_px):
            return None
        if bbox_diag_px <= 0:
            return None
        rel = abs(float(disp_px)) / float(bbox_diag_px)
        if not math.isfinite(rel):
            return None
        if rel <= 0.0:
            return 0.0
        return min(1.0, rel / self.relative_motion_full)

    def _score_ground_motion(self, norm_res: Optional[float]) -> Optional[float]:
        """
        Absolute ground-plane residual.

        SUPPORTING signal. High values mean the pedestrian is moving
        relative to the ground plane; they do not by themselves mean
        the pedestrian is approaching the wearer.
        """
        if norm_res is None or not math.isfinite(norm_res):
            return None
        if norm_res <= 0.0:
            return 0.0
        return min(1.0, norm_res / self.ground_norm_full)

    # ------------------------------------------------------------------ #
    # Combined score
    # ------------------------------------------------------------------ #
    def _combine_score(
        self,
        approach: Optional[float],
        proximity: Optional[float],
        ped_motion: Optional[float],
        ground: Optional[float],
    ) -> Tuple[Optional[float], int]:
        """
        Combine sub-scores into a 0-100 score.

        Primary signals (approach, proximity) provide up to 75 % of the
        score; supporting signals (pedestrian motion, ground motion)
        provide up to 25 %. If NO primary signal is available the score
        is None regardless of how strong the supporting signals are.

        ``active_count`` reports the total number of features that
        contributed (primary + supporting).
        """
        primary: List[Tuple[float, float]] = []
        if approach is not None:
            primary.append((self.weight_approach, approach))
        if proximity is not None:
            primary.append((self.weight_proximity, proximity))

        supporting: List[Tuple[float, float]] = []
        if ped_motion is not None:
            supporting.append((self.weight_pedestrian_motion, ped_motion))
        if ground is not None:
            supporting.append((self.weight_ground_motion, ground))

        active_count = len(primary) + len(supporting)

        if not primary:
            # Supporting signals alone cannot produce a numeric score.
            return None, active_count

        primary_weight = sum(w for w, _ in primary)
        primary_score = sum(w * s for w, s in primary) / primary_weight

        if supporting:
            supporting_weight = sum(w for w, _ in supporting)
            supporting_score = (
                sum(w * s for w, s in supporting) / supporting_weight
            )
            combined = primary_score * 0.75 + supporting_score * 0.25
        else:
            combined = primary_score

        return float(combined * 100.0), active_count

    # ------------------------------------------------------------------ #
    # Level mapping
    # ------------------------------------------------------------------ #
    def _map_level(
        self,
        score: Optional[float],
        approach: Optional[float],
        proximity: Optional[float],
        ped_motion: Optional[float],
        ground: Optional[float],
        active_count: int,
    ) -> str:
        """
        Map combined score + individual sub-scores to a raw (pre-hysteresis)
        risk level.

        HIGH is gated on approach evidence. No amount of supporting
        signals alone is sufficient.
        """
        if score is None or active_count < self.min_features_for_level:
            return RISK_UNCERTAIN

        has_motion = (
            (ped_motion is not None
                and ped_motion >= self.motion_evidence_gate)
            or (ground is not None
                and ground >= self.motion_evidence_gate)
        )
        has_strong_proximity = (
            proximity is not None
            and proximity >= self.high_proximity_gate
        )

        # --- HIGH (requires approach evidence + corroboration) ---
        if approach is not None and approach >= self.high_approach_gate:
            if has_motion or has_strong_proximity:
                return RISK_HIGH
            # Strong approach without corroboration → MEDIUM.
            return RISK_MEDIUM

        # --- MEDIUM ---
        # Strong proximity + some approach signal.
        if (has_strong_proximity
                and approach is not None
                and approach >= 0.10):
            return RISK_MEDIUM
        # Strong proximity + motion evidence (close and moving).
        if has_strong_proximity and has_motion:
            return RISK_MEDIUM
        # Score-based fallback.
        if score >= self.high_threshold * 0.7:
            return RISK_MEDIUM
        if score >= self.low_threshold:
            return RISK_MEDIUM

        return RISK_LOW

    def _confidence(
        self,
        active_count: int,
        ground: Optional[float],
        ped: Optional[float],
        mc: Optional[Any],
    ) -> float:
        """
        Feature-coverage proxy in [0, 1]. NOT a probability.

        Tracks how much agreeing evidence is present; never inflates a
        level (level is decided in _map_level).
        """
        base = min(1.0, active_count / 4.0)
        boost = 0.0
        if mc is not None and str(getattr(mc, "label", "")) == _LABEL_MOVING:
            if (ground is not None and ground >= 0.4) or (
                    ped is not None and ped >= 0.4):
                boost = 0.10
        return max(0.0, min(1.0, base + boost))

    # ------------------------------------------------------------------ #
    # Hysteresis
    # ------------------------------------------------------------------ #
    def _apply_hysteresis(
        self, state: _TrackState, raw_level: str,
    ) -> Tuple[str, int, int, int]:
        """
        Apply per-track hysteresis. Returns
        (confirmed_level, up_counter, down_counter, frames_in_level).

        New tracks start at UNCERTAIN and go through the standard
        counters. A brand-new track cannot be promoted on its FIRST
        observation — even with ``promote_*_frames == 1`` — because
        ``is_first_observation`` gates the promotion branch. This
        enforces the documented invariant regardless of configuration.
        An UNCERTAIN observation resets any pending promotion.
        """
        # First observation of this track: start at UNCERTAIN.
        # `is_first_observation` is a hard gate: it prevents promotion
        # on THIS frame even if the configured threshold would otherwise
        # allow it. The track must be observed at least twice before
        # any non-UNCERTAIN level is reported.
        is_first_observation = state.risk_level is None
        if is_first_observation:
            state.risk_level = RISK_UNCERTAIN
            state.up_counter = 0
            state.down_counter = 0
            state.up_target = None
            state.down_target = None
            state.frames_in_level = 0
            # Fall through to the standard logic so the promotion counter
            # can begin accumulating from this frame. It cannot promote
            # on the same frame because `is_first_observation` gates the
            # promotion branch below.

        current_sev = _level_severity(state.risk_level)
        raw_sev = _level_severity(raw_level)

        # ---- Same target: stable ----
        if raw_sev == current_sev:
            state.up_counter = 0
            state.up_target = None
            state.down_counter = 0
            state.down_target = None
            state.frames_in_level += 1
            return state.risk_level, 0, 0, state.frames_in_level

        # ---- Potential promotion ----
        if raw_sev > current_sev:
            state.down_counter = 0
            state.down_target = None

            if state.up_target == raw_sev:
                state.up_counter += 1
            else:
                state.up_target = raw_sev
                state.up_counter = 1

            threshold = self._promote_threshold(raw_sev)
            # HARD GATE: never promote a brand-new track on its first
            # observation, regardless of how small `threshold` is.
            # `promote_to_high_frames = 1` (or any other configured
            # value of 1) cannot bypass this — the track must be
            # observed at least twice.
            if (not is_first_observation) and state.up_counter >= threshold:
                state.risk_level = raw_level
                state.up_counter = 0
                state.up_target = None
                state.frames_in_level = 1
            else:
                state.frames_in_level += 1
            return (
                state.risk_level,
                state.up_counter,
                state.down_counter,
                state.frames_in_level,
            )

        # ---- Potential demotion ----
        # Note: on first observation current_sev == raw_sev == -1, so
        # this branch is unreachable in that case. No first-observation
        # guard is needed here.
        state.up_counter = 0
        state.up_target = None

        if state.down_target == raw_sev:
            state.down_counter += 1
        else:
            state.down_target = raw_sev
            state.down_counter = 1

        threshold = self._demote_threshold(current_sev)
        if state.down_counter >= threshold:
            state.risk_level = raw_level
            state.down_counter = 0
            state.down_target = None
            state.frames_in_level = 1
        else:
            state.frames_in_level += 1
        return (
            state.risk_level,
            state.up_counter,
            state.down_counter,
            state.frames_in_level,
        )

    def _promote_threshold(self, target_severity: int) -> int:
        if target_severity >= _RISK_SEVERITY[RISK_HIGH]:
            return self.promote_to_high_frames
        return self.promote_to_medium_frames

    def _demote_threshold(self, source_severity: int) -> int:
        if source_severity >= _RISK_SEVERITY[RISK_HIGH]:
            return self.demote_from_high_frames
        return self.demote_from_medium_frames

    # ------------------------------------------------------------------ #
    # Reason codes
    # ------------------------------------------------------------------ #
    def _reason_codes(
        self,
        approach: Optional[float],
        proximity: Optional[float],
        ped_motion: Optional[float],
        ground: Optional[float],
        active_count: int,
    ) -> List[str]:
        codes: List[str] = []
        if active_count < self.min_features_for_level:
            codes.append("insufficient_measurements")
        if approach is None:
            codes.append("no_bbox_growth")
        elif approach >= self.high_approach_gate:
            codes.append("approaching")
        elif approach > 0.0:
            codes.append("slow_approach")
        if proximity is None:
            codes.append("no_proximity")
        elif proximity >= self.high_proximity_gate:
            codes.append("close_or_low_footpoint")
        if ped_motion is None:
            codes.append("no_pedestrian_motion")
        elif ped_motion >= self.motion_evidence_gate:
            codes.append("pedestrian_moving_in_image")
        if ground is None:
            codes.append("no_ground_reference")
        elif ground >= self.motion_evidence_gate:
            codes.append("moving_relative_to_ground")
        return codes

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_finite(v: Any) -> bool:
        if v is None:
            return False
        try:
            f = float(v)
        except (TypeError, ValueError):
            return False
        return math.isfinite(f)

    @staticmethod
    def _safe_bbox(
        bbox: Any,
    ) -> Optional[Tuple[float, float, float, float]]:
        if bbox is None:
            return None
        try:
            if len(bbox) != 4:
                return None
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    def _make_result(
        self,
        *,
        tid: int,
        frame_index: int,
        timestamp: float,
        class_name: str,
        src_label: str,
        level: str,
        score: float,
        reason: str,
        confidence: float,
        bbox_valid: bool,
        ground_valid: bool,
        ped_valid: bool,
        mc_valid: bool,
        bbox_diag_px: Optional[float],
        bbox_diag_norm: Optional[float],
        bbox_growth_w: Optional[float],
        bbox_growth_h: Optional[float],
        foot_x: Optional[float],
        foot_y: Optional[float],
        approach: Optional[float],
        proximity: Optional[float],
        ped_score: Optional[float],
        ground_score: Optional[float],
        active_features: int,
        state: _TrackState,
        reason_codes: Tuple[str, ...],
    ) -> RiskAssessment:
        return RiskAssessment(
            track_id=tid,
            frame_index=frame_index,
            timestamp=timestamp,
            risk_level=level,
            risk_score=float(score) if score is not None else 0.0,
            risk_reason=reason,
            confidence=float(confidence),
            bbox_valid=bool(bbox_valid),
            ground_motion_valid=bool(ground_valid),
            pedestrian_motion_valid=bool(ped_valid),
            motion_classification_valid=bool(mc_valid),
            bbox_diag_px=bbox_diag_px,
            bbox_diag_norm=bbox_diag_norm,
            bbox_growth_w=bbox_growth_w,
            bbox_growth_h=bbox_growth_h,
            footpoint_x_norm=foot_x,
            footpoint_y_norm=foot_y,
            approach_score=approach,
            proximity_score=proximity,
            pedestrian_motion_score=ped_score,
            ground_motion_score=ground_score,
            active_feature_count=int(active_features),
            time_in_level_frames=int(state.frames_in_level),
            reason_codes=reason_codes,
            class_name=class_name,
            source_motion_label=src_label,
        )