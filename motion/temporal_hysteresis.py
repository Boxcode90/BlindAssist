"""
Per-track temporal hysteresis over fused motion confidence.

Transition thresholds: Table 6 (paper page 99744).
Smoothing of fused confidence before hysteresis: Equation 10
(recency-weighted averaging).

The paper does not specify the recency weights. The default is equal weights
over the last `smoothing_window` frames, labelled as an engineering default.
"""

import math
from collections import defaultdict, deque
from dataclasses import dataclass


__all__ = [
    "TABLE_6_THRESHOLDS",
    "TemporalHysteresis",
    "HysteresisResult",
    "depth_bin",
]


TABLE_6_THRESHOLDS = {
    "extremely_close": (0.90, 0.15),
    "close":           (0.85, 0.20),
    "medium":          (0.70, 0.25),
    "distant":         (0.80, 0.20),
}

DEFAULT_SMOOTHING_WINDOW = 5
DEFAULT_MAX_MISSING_FRAMES = 10


def depth_bin(depth):
    if depth is None:
        return None
    try:
        d = float(depth)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(d):
        return None
    if d < 0.1:
        return "extremely_close"
    if d < 0.3:
        return "close"
    if d <= 0.6:
        return "medium"
    return "distant"


@dataclass
class HysteresisResult:
    smoothed_confidence: float
    state: str  # "moving" or "static"
    static_to_moving_threshold: float
    moving_to_static_threshold: float
    depth_bin: str
    window_fill: int


class TemporalHysteresis:
    """
    Maintains, per ByteTrack track_id:
      - a ring buffer of recent fused confidences (smoothing window),
      - a current binary state ("moving" or "static"),
      - the last frame_index the track was updated on.

    Equation 10 smoothing: recency-weighted average of the last N fused
    confidences, where N = smoothing_window. When the paper's exact weights
    are available, pass them via `recency_weights`; otherwise the equal-weight
    default applies (labelled engineering default).
    """

    def __init__(
        self,
        smoothing_window=DEFAULT_SMOOTHING_WINDOW,
        recency_weights=None,
        max_missing_frames=DEFAULT_MAX_MISSING_FRAMES,
    ):
        if int(smoothing_window) < 1:
            raise ValueError("smoothing_window must be >= 1")
        self.smoothing_window = int(smoothing_window)

        if recency_weights is None:
            # Engineering default: equal weights over the smoothing window.
            self.recency_weights = [1.0 / self.smoothing_window] * self.smoothing_window
        else:
            if len(recency_weights) != self.smoothing_window:
                raise ValueError(
                    "recency_weights length must equal smoothing_window"
                )
            total = float(sum(recency_weights))
            if total <= 0:
                raise ValueError("recency_weights must sum to a positive value")
            self.recency_weights = [float(w) / total for w in recency_weights]

        self.max_missing_frames = int(max_missing_frames)

        self._windows = defaultdict(lambda: deque(maxlen=self.smoothing_window))
        self._states = {}
        self._last_seen = {}

    def update(self, track_id, frame_index, fused_confidence, depth):
        bin_name = depth_bin(depth)
        window = self._windows[track_id]
        self._last_seen[track_id] = frame_index

        # If depth is unavailable, we cannot select thresholds. Preserve the
        # previous state, do not append to the window, and report NaN.
        if bin_name is None:
            return HysteresisResult(
                smoothed_confidence=float("nan"),
                state=self._states.get(track_id, "static"),
                static_to_moving_threshold=float("nan"),
                moving_to_static_threshold=float("nan"),
                depth_bin=None,
                window_fill=len(window),
            )

        s2m, m2s = TABLE_6_THRESHOLDS[bin_name]

        fc = None
        try:
            f = float(fused_confidence)
            if math.isfinite(f):
                fc = f
        except (TypeError, ValueError):
            fc = None

        if fc is not None:
            window.append(fc)

        # Evict stale tracks (any that have not been seen for too long).
        self._evict_stale(frame_index)

        if len(window) == 0:
            smoothed = float("nan")
        else:
            n = len(window)
            # Use the most recent n weights so recency is preserved even
            # when the window is not yet full.
            weights = self.recency_weights[-n:]
            total_w = sum(weights)
            if total_w <= 0:
                smoothed = float("nan")
            else:
                # deque preserves insertion order (oldest -> newest).
                smoothed = sum(w * v for w, v in zip(weights, window)) / total_w

        previous_state = self._states.get(track_id, "static")

        if math.isfinite(smoothed):
            if previous_state == "static" and smoothed >= s2m:
                new_state = "moving"
            elif previous_state == "moving" and smoothed <= m2s:
                new_state = "static"
            else:
                new_state = previous_state
        else:
            new_state = previous_state

        self._states[track_id] = new_state

        return HysteresisResult(
            smoothed_confidence=smoothed,
            state=new_state,
            static_to_moving_threshold=s2m,
            moving_to_static_threshold=m2s,
            depth_bin=bin_name,
            window_fill=len(window),
        )

    def get_state(self, track_id):
        return self._states.get(track_id, "static")

    def reset(self, track_id=None):
        if track_id is None:
            self._windows.clear()
            self._states.clear()
            self._last_seen.clear()
        else:
            self._windows.pop(track_id, None)
            self._states.pop(track_id, None)
            self._last_seen.pop(track_id, None)

    def _evict_stale(self, current_frame_index):
        cutoff = current_frame_index - self.max_missing_frames
        stale = [tid for tid, last in self._last_seen.items() if last < cutoff]
        for tid in stale:
            self._windows.pop(tid, None)
            self._states.pop(tid, None)
            self._last_seen.pop(tid, None)