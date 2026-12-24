"""Conservative real-time motion classification for BlindAssistv2.

A high camera-compensated centroid speed can support MOVING, but high
speed alone is not sufficient: residual motion after background-plane
homography compensation contains depth parallax for stationary objects on
a different depth plane than the background. Bounding-box growth is the
natural counter-evidence for that case: under camera forward motion
approaching a stationary foreground object, both residual speed and bbox
growth rise together.

Rules:
  - MOVING requires high compensated centroid speed AND non-growing bbox
    (or bbox cue unavailable).
  - STATIC requires low compensated centroid speed AND non-growing bbox
    (or bbox cue unavailable), with an adequate filtered history.
  - UNCERTAIN when the speed is missing, the filtered history is not yet
    ready, the bbox cue is available and growing (contradicts the speed
    label in either direction), or the camera compensation is invalid.

Bounding-box growth alone never triggers MOVING. Track gaps reset per-track
state so a stale bbox history cannot influence the classification of a
reappearing track.

This is an engineering baseline, not a reproduction of the paper's
adaptive multi-cue fusion, depth estimation, or validated collision
prediction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


MOTION_LABEL_MOVING = "MOVING"
MOTION_LABEL_STATIC = "STATIC"
MOTION_LABEL_UNCERTAIN = "UNCERTAIN"

REASON_SPEED_HIGH = "speed_high"
REASON_SPEED_HIGH_AMBIGUOUS = "speed_high_ambiguous"
REASON_BBOX_GROWTH_AMBIGUOUS = "bbox_growth_ambiguous"
REASON_SPEED_LOW = "speed_low"
REASON_NO_MEASUREMENT = "no_measurement"
REASON_INSUFFICIENT_HISTORY = "insufficient_history"


@dataclass
class MotionAnalysisConfig:
    """Configurable thresholds for motion classification.

    None of these values is derived from the reference paper or validated
    experimentally. They are provisional engineering defaults.

    Attributes
    ----------
    speed_threshold_px_per_frame:
        Filtered, camera-compensated centroid speed above which MOVING is
        considered (subject to bbox counter-evidence). Existing pipeline
        baseline: 3.0 px/frame.

    bbox_window_size, bbox_min_samples, bbox_older_count, bbox_recent_count:
        Bounding-box history parameters. Growth is computed as
        (recent_median - older_median) / older_median, where older and
        recent groups are drawn from the oldest and newest ends of the
        window, with the middle samples acting as a time buffer.

    bbox_growth_threshold:
        Fractional bbox-area growth above which the cue is "growing".
        Positive growth only; shrinking bboxes do not trigger the cue.

    bbox_min_area_px2:
        Minimum bbox area for a sample to be used. Filters out tiny boxes
        whose size is dominated by detector jitter.

    max_missing_frames:
        Number of consecutive missed frames tolerated before per-track
        bbox history is reset. 0 (default) means reset on any
        non-consecutive reappearance, aligning with the pipeline's
        explicit motion_filter.reset(tid) on the same event.
    """
    speed_threshold_px_per_frame: float = 3.0
    bbox_window_size: int = 10
    bbox_min_samples: int = 6
    bbox_older_count: int = 3
    bbox_recent_count: int = 3
    bbox_growth_threshold: float = 0.05
    bbox_min_area_px2: float = 500.0
    max_missing_frames: int = 0

    def __post_init__(self):
        if self.speed_threshold_px_per_frame <= 0:
            raise ValueError("speed_threshold_px_per_frame must be > 0")
        if self.bbox_window_size < 1:
            raise ValueError("bbox_window_size must be >= 1")
        if self.bbox_min_samples < 2 or self.bbox_min_samples > self.bbox_window_size:
            raise ValueError(
                "bbox_min_samples must be between 2 and bbox_window_size"
            )
        if self.bbox_older_count < 1 or self.bbox_recent_count < 1:
            raise ValueError("bbox older/recent counts must be >= 1")
        if self.bbox_older_count + self.bbox_recent_count > self.bbox_window_size:
            raise ValueError(
                "bbox_older_count + bbox_recent_count must not exceed "
                "bbox_window_size"
            )
        if self.bbox_growth_threshold < 0 or self.bbox_min_area_px2 < 0:
            raise ValueError("bbox thresholds must be non-negative")
        if self.max_missing_frames < 0:
            raise ValueError("max_missing_frames must be >= 0")


@dataclass
class MotionAnalysisResult:
    track_id: int
    label: str
    reason: str
    filtered_speed: Optional[float]
    bbox_growth_rate: Optional[float]
    bbox_samples: int
    bbox_growth_available: bool


@dataclass
class _TrackState:
    bbox_history: List[Tuple[int, float]] = field(default_factory=list)
    last_frame_seen: int = -1


def _bbox_area(bbox) -> float:
    try:
        x1, y1, x2, y2 = map(float, bbox)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return 0.0
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)
    except (TypeError, ValueError):
        return 0.0


def _valid_speed(filtered) -> Optional[float]:
    if filtered is None or not bool(getattr(filtered, "filter_ready", False)):
        return None
    try:
        value = float(filtered.filtered_speed)
    except (AttributeError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _median(values: List[float]) -> Optional[float]:
    if not values:
        return None
    values = sorted(values)
    n = len(values)
    if n % 2:
        return values[n // 2]
    return (values[n // 2 - 1] + values[n // 2]) / 2.0


class MotionAnalyzer:
    def __init__(self, config: Optional[MotionAnalysisConfig] = None):
        self.config = config or MotionAnalysisConfig()
        self._states: Dict[int, _TrackState] = {}

    def update(
        self,
        tracked_objects,
        filtered_results,
        frame_index: int,
    ) -> Dict[int, MotionAnalysisResult]:
        tracked_objects = tracked_objects or []
        filtered_by_tid = {
            int(item.track_id): item
            for item in (filtered_results or [])
            if getattr(item, "track_id", None) is not None
        }

        # Step 1: update bbox history, resetting on gaps.
        for obj in tracked_objects:
            try:
                tid = int(obj.track_id)
            except (AttributeError, TypeError, ValueError):
                continue
            area = _bbox_area(obj.bbox)
            state = self._states.get(tid)

            needs_reset = (
                state is None
                or frame_index
                > state.last_frame_seen + self.config.max_missing_frames + 1
            )
            if needs_reset:
                state = _TrackState()
                self._states[tid] = state

            state.bbox_history.append((int(frame_index), area))
            if len(state.bbox_history) > self.config.bbox_window_size:
                state.bbox_history = state.bbox_history[
                    -self.config.bbox_window_size:
                ]
            state.last_frame_seen = int(frame_index)

        # Step 2: prune tracks not seen recently.
        prune_threshold = max(self.config.max_missing_frames, 1)
        stale = [
            tid
            for tid, state in self._states.items()
            if frame_index - state.last_frame_seen > prune_threshold
        ]
        for tid in stale:
            self._states.pop(tid, None)

        # Step 3: classify each track on this frame.
        results: Dict[int, MotionAnalysisResult] = {}
        for obj in tracked_objects:
            try:
                tid = int(obj.track_id)
            except (AttributeError, TypeError, ValueError):
                continue
            results[tid] = self._classify(tid, filtered_by_tid.get(tid))
        return results

    def reset_track(self, track_id: int) -> None:
        self._states.pop(int(track_id), None)

    def reset(self) -> None:
        self._states.clear()

    def get_state_sample_count(self, track_id: int) -> int:
        state = self._states.get(int(track_id))
        return 0 if state is None else len(state.bbox_history)

    def _bbox_growth(self, track_id: int):
        state = self._states.get(track_id)
        history = [] if state is None else state.bbox_history
        n = len(history)
        if n < self.config.bbox_min_samples:
            return False, None, n
        valid = [
            area for _, area in history
            if area >= self.config.bbox_min_area_px2
        ]
        if len(valid) < self.config.bbox_min_samples:
            return False, None, n
        older = valid[: self.config.bbox_older_count]
        recent = valid[-self.config.bbox_recent_count:]
        older_med = _median(older)
        recent_med = _median(recent)
        if older_med is None or recent_med is None or older_med <= 0:
            return False, None, n
        growth = (recent_med - older_med) / older_med
        if not math.isfinite(growth):
            return False, None, n
        return True, growth, n

    def _classify(
        self, track_id: int, filtered
    ) -> MotionAnalysisResult:
        speed = _valid_speed(filtered)
        growth_available, growth_rate, samples = self._bbox_growth(track_id)

        bbox_growing = (
            growth_available
            and growth_rate is not None
            and growth_rate >= self.config.bbox_growth_threshold
        )

        if filtered is None:
            label, reason = (
                MOTION_LABEL_UNCERTAIN,
                REASON_NO_MEASUREMENT,
            )
        elif speed is None:
            # A filtered result exists but is not ready yet (history too
            # short) or its speed is unusable. Never STATIC in that case.
            label, reason = (
                MOTION_LABEL_UNCERTAIN,
                REASON_INSUFFICIENT_HISTORY,
            )
        elif speed >= self.config.speed_threshold_px_per_frame:
            if bbox_growing:
                # High residual speed plus bbox growth is consistent with
                # a stationary foreground object under camera approach,
                # not necessarily independent motion. Ambiguous.
                label, reason = (
                    MOTION_LABEL_UNCERTAIN,
                    REASON_SPEED_HIGH_AMBIGUOUS,
                )
            else:
                label, reason = MOTION_LABEL_MOVING, REASON_SPEED_HIGH
        else:
            # speed < threshold
            if bbox_growing:
                # Bbox growth alone must not trigger MOVING; but it
                # contradicts STATIC, so return UNCERTAIN.
                label, reason = (
                    MOTION_LABEL_UNCERTAIN,
                    REASON_BBOX_GROWTH_AMBIGUOUS,
                )
            else:
                label, reason = MOTION_LABEL_STATIC, REASON_SPEED_LOW

        return MotionAnalysisResult(
            track_id=track_id,
            label=label,
            reason=reason,
            filtered_speed=speed,
            bbox_growth_rate=growth_rate,
            bbox_samples=samples,
            bbox_growth_available=growth_available,
        )