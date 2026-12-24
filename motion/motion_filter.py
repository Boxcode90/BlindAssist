from dataclasses import dataclass
from typing import Dict, List, Optional
import statistics


@dataclass
class FilteredMotionResult:
    track_id: int
    class_name: str
    frame_index: int
    timestamp: float

    raw_compensated_dx: float
    raw_compensated_dy: float
    raw_compensated_speed: float

    filtered_dx: float
    filtered_dy: float
    filtered_speed: float

    history_length: int
    filter_ready: bool


class TemporalMotionFilter:
    """
    Robust temporal filtering of camera-compensated object motion.

    For each ByteTrack track_id, maintains an independent rolling window of
    the most recent valid compensated motion measurements and returns
    median-filtered dx, dy, and speed.

    Median is used instead of mean to reduce the effect of sudden
    detection/tracking outliers. Original (raw) values are preserved
    and returned alongside the filtered values.

    This module does NOT classify objects, apply thresholds, do optical flow,
    SSIM, trajectory analysis, size change, IMU, distance, or ML.
    """

    def __init__(
        self,
        window_size: int = 5,
        minimum_history: int = 3,
        max_missing_frames: int = 10,
    ):
        self.window_size = int(window_size)
        self.minimum_history = int(minimum_history)
        self.max_missing_frames = int(max_missing_frames)

        # track_id -> list of (dx, dy, speed) valid compensated measurements
        self._history: Dict[int, List[tuple]] = {}
        # track_id -> last observed frame_index
        self._last_seen: Dict[int, int] = {}

    def update(self, motion_results) -> List[FilteredMotionResult]:
        """
        Parameters
        ----------
        motion_results : list of ObjectMotionResult
            Only results with camera_compensation_valid == True and all of
            (compensated_dx, compensated_dy, compensated_speed) not None
            are added to the per-track history.

        Returns
        -------
        list of FilteredMotionResult
        """
        out: List[FilteredMotionResult] = []

        for m in motion_results:
            tid = m.track_id

            # Skip invalid camera-compensated measurements entirely.
            # Do NOT replace missing values with zero.
            if (
                not m.camera_compensation_valid
                or m.compensated_dx is None
                or m.compensated_dy is None
                or m.compensated_speed is None
            ):
                continue

            raw_dx = float(m.compensated_dx)
            raw_dy = float(m.compensated_dy)
            raw_speed = float(m.compensated_speed)

            history = self._history.setdefault(tid, [])
            history.append((raw_dx, raw_dy, raw_speed))

            # Keep only the most recent window_size measurements.
            if len(history) > self.window_size:
                history = history[-self.window_size:]
                self._history[tid] = history

            self._last_seen[tid] = m.frame_index

            history_length = len(history)

            dxs = [h[0] for h in history]
            dys = [h[1] for h in history]
            speeds = [h[2] for h in history]

            filtered_dx = statistics.median(dxs)
            filtered_dy = statistics.median(dys)
            filtered_speed = statistics.median(speeds)

            filter_ready = history_length >= self.minimum_history

            out.append(
                FilteredMotionResult(
                    track_id=tid,
                    class_name=m.class_name,
                    frame_index=m.frame_index,
                    timestamp=m.timestamp,
                    raw_compensated_dx=raw_dx,
                    raw_compensated_dy=raw_dy,
                    raw_compensated_speed=raw_speed,
                    filtered_dx=float(filtered_dx),
                    filtered_dy=float(filtered_dy),
                    filtered_speed=float(filtered_speed),
                    history_length=history_length,
                    filter_ready=bool(filter_ready),
                )
            )

        # Age out stale tracks: keep history for max_missing_frames after
        # last observation, then remove it. Never share history across IDs.
        if motion_results:
            current_frame = max(m.frame_index for m in motion_results)
            stale = [
                tid
                for tid, last in self._last_seen.items()
                if current_frame - last > self.max_missing_frames
            ]
            for tid in stale:
                self._history.pop(tid, None)
                self._last_seen.pop(tid, None)

        return out

    def get_history_length(self, track_id: int) -> int:
        return len(self._history.get(track_id, []))

    def reset(self, track_id: Optional[int] = None) -> None:
        if track_id is None:
            self._history.clear()
            self._last_seen.clear()
        else:
            self._history.pop(track_id, None)
            self._last_seen.pop(track_id, None)