"""
Per-track cue-state container for Phase 2 motion-cue computation.

MotionCueTracker holds the state that future Phase 2 cue modules will
consume:

  - raw centroid history (bounded),
  - ego-motion-compensated centroid history (bounded; accumulated from
    the per-frame compensated deltas produced by ObjectMotionEstimator),
  - resized grayscale crop history (bounded; for future SSIM appearance),
  - previous / current bounding box and area.

This module computes no cue confidence, no fusion, no hysteresis, and no
parallax. It does not import or reference any specific track class; it
consumes plain Python objects with these fields:

    obj.track_id     : int
    obj.class_name   : str
    obj.bbox         : (x1, y1, x2, y2)
    obj.centroid     : (cx, cy)
    obj.frame_index  : int
    obj.timestamp    : float

Motion results (optional) are consumed only via these fields:

    m.track_id                    : int
    m.compensated_dx / m.compensated_dy : Optional[float]
    m.camera_compensation_valid   : bool

Engineering defaults (NOT paper-specified):
    max_missing_frames                = 10
    centroid_history_len              = 10
    compensated_centroid_history_len  = 10
    crop_history_len                  = 2
    crop_target_size                  = (32, 32)

All are configurable via the constructor. None is claimed to be a
paper value. The 10-frame eviction timeout is deliberately independent
from TemporalMotionFilter and ObjectMotionEstimator so Phase 2 cue state
does not silently inherit their conventions.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


BBox = Tuple[float, float, float, float]
Centroid = Tuple[float, float]


# --------------------------------------------------------------------------- #
# Public snapshot type
# --------------------------------------------------------------------------- #
@dataclass
class TrackSnapshot:
    """Read-only view of a track's state at the end of a given update()."""
    track_id: int
    class_name: str
    frame_index: int          # last observed frame
    timestamp: float          # last observed timestamp
    bbox: BBox                # current bbox (== last observed bbox)
    centroid: Centroid        # current centroid
    previous_bbox: Optional[BBox]          # bbox from previous observation
    previous_centroid: Optional[Centroid]
    current_area: float
    previous_area: Optional[float]
    centroid_history: List[Centroid]
    compensated_centroid_history: List[Centroid]
    crop_history: List[np.ndarray]


# --------------------------------------------------------------------------- #
# Internal per-track state
# --------------------------------------------------------------------------- #
@dataclass
class _TrackState:
    track_id: int
    class_name: str
    last_frame_index: int
    last_timestamp: float
    last_bbox: BBox
    last_centroid: Centroid
    prev_bbox: Optional[BBox] = None
    prev_centroid: Optional[Centroid] = None
    last_compensated_centroid: Optional[Centroid] = None
    centroid_history: Deque[Centroid] = field(default_factory=deque)
    compensated_centroid_history: Deque[Centroid] = field(default_factory=deque)
    crop_history: Deque[np.ndarray] = field(default_factory=deque)


# --------------------------------------------------------------------------- #
# Main class
# --------------------------------------------------------------------------- #
class MotionCueTracker:
    """
    Bounded per-track state container for Phase 2.

    Usage
    -----
        tracker = MotionCueTracker()
        for frame_index, (frame, detections) in enumerate(video):
            tracked = bytetrack.update(...)
            cam     = camera_motion.update(...)
            motion  = object_motion.update(tracked, cam)
            snapshots = tracker.update(
                tracked_objects=tracked,
                motion_results=motion,
                gray=gray,
            )

    Each call to update() increments an internal frame counter unless
    frame_index is available on the tracked objects. Tracks not observed
    for more than `max_missing_frames` are removed at the end of update().
    """

    def __init__(
        self,
        max_missing_frames: int = 10,
        centroid_history_len: int = 10,
        compensated_centroid_history_len: int = 10,
        crop_history_len: int = 2,
        crop_target_size: Tuple[int, int] = (32, 32),
    ):
        if int(max_missing_frames) < 0:
            raise ValueError("max_missing_frames must be >= 0")
        if int(centroid_history_len) < 1:
            raise ValueError("centroid_history_len must be >= 1")
        if int(compensated_centroid_history_len) < 1:
            raise ValueError("compensated_centroid_history_len must be >= 1")
        if int(crop_history_len) < 1:
            raise ValueError("crop_history_len must be >= 1")
        cw, ch = int(crop_target_size[0]), int(crop_target_size[1])
        if cw < 1 or ch < 1:
            raise ValueError("crop_target_size must be positive")

        self.max_missing_frames = int(max_missing_frames)
        self.centroid_history_len = int(centroid_history_len)
        self.compensated_centroid_history_len = int(compensated_centroid_history_len)
        self.crop_history_len = int(crop_history_len)
        self.crop_target_size = (cw, ch)

        self._states: Dict[int, _TrackState] = {}
        self._last_known_frame_index: Optional[int] = None
        self._call_count: int = 0

    # ------------------------------------------------------------------ #
    # Per-frame update
    # ------------------------------------------------------------------ #
    def update(
        self,
        tracked_objects: Sequence,
        motion_results: Optional[Sequence] = None,
        gray: Optional[np.ndarray] = None,
    ) -> List[TrackSnapshot]:
        """
        Process one frame's tracked objects and update per-track state.

        tracked_objects : iterable of objects with the fields listed in the
            module docstring.
        motion_results  : optional iterable of ObjectMotionResult-like
            objects; used only to accumulate compensated centroid history.
        gray            : optional 2-D uint8 grayscale frame; used only to
            populate crop history. If None, crops are not updated this
            frame (histories are preserved).

        Returns a list of TrackSnapshot, one per tracked object this frame.
        """
        self._call_count += 1

        # Determine the frame index for eviction and storage.
        if tracked_objects:
            first = tracked_objects[0]
            frame_index = int(getattr(first, "frame_index", self._call_count - 1))
        elif self._last_known_frame_index is not None:
            frame_index = self._last_known_frame_index + 1
        else:
            frame_index = self._call_count - 1
        self._last_known_frame_index = frame_index

        # Index motion results by track_id for O(1) lookup.
        motion_by_tid: Dict[int, object] = {}
        if motion_results:
            for m in motion_results:
                tid = getattr(m, "track_id", None)
                if tid is not None:
                    motion_by_tid[int(tid)] = m

        snapshots: List[TrackSnapshot] = []

        for obj in tracked_objects:
            tid = int(obj.track_id)
            bbox = _sanitize_bbox(getattr(obj, "bbox", None))
            centroid = _sanitize_centroid(getattr(obj, "centroid", None))
            if bbox is None or centroid is None:
                # Cannot store a track without a usable position.
                continue

            state = self._states.get(tid)

            if state is None:
                state = _TrackState(
                    track_id=tid,
                    class_name=str(getattr(obj, "class_name", "")),
                    last_frame_index=frame_index,
                    last_timestamp=float(getattr(obj, "timestamp", 0.0)),
                    last_bbox=bbox,
                    last_centroid=centroid,
                )
                state.centroid_history = deque(maxlen=self.centroid_history_len)
                state.compensated_centroid_history = deque(
                    maxlen=self.compensated_centroid_history_len
                )
                state.crop_history = deque(maxlen=self.crop_history_len)
                # Anchor compensated centroid at the first observed centroid
                # so later accumulation has a reference. This anchor is raw,
                # not compensated; there is no prior frame to compensate from.
                state.last_compensated_centroid = centroid
                state.compensated_centroid_history.append(centroid)
                self._states[tid] = state
            else:
                state.prev_bbox = state.last_bbox
                state.prev_centroid = state.last_centroid

            # Raw centroid history (bounded).
            state.centroid_history.append(centroid)

            # Compensated centroid history (bounded), only when a valid
            # per-frame compensated delta is available.
            m = motion_by_tid.get(tid)
            if m is not None and bool(getattr(m, "camera_compensation_valid", False)):
                cdx = getattr(m, "compensated_dx", None)
                cdy = getattr(m, "compensated_dy", None)
                if cdx is not None and cdy is not None and state.last_compensated_centroid is not None:
                    lx, ly = state.last_compensated_centroid
                    new_comp = (lx + float(cdx), ly + float(cdy))
                    state.compensated_centroid_history.append(new_comp)
                    state.last_compensated_centroid = new_comp

            # Crop history (bounded). Only updated when gray is available
            # and the bbox yields a non-empty crop.
            if gray is not None:
                crop = self._crop_and_resize(gray, bbox)
                if crop is not None:
                    state.crop_history.append(crop)

            # Commit current observation.
            state.class_name = str(getattr(obj, "class_name", state.class_name))
            state.last_bbox = bbox
            state.last_centroid = centroid
            state.last_frame_index = frame_index
            state.last_timestamp = float(getattr(obj, "timestamp", state.last_timestamp))

            snapshots.append(self._make_snapshot(state))

        self._evict(frame_index)
        return snapshots

    # ------------------------------------------------------------------ #
    # Accessors
    # ------------------------------------------------------------------ #
    def get_snapshot(self, track_id: int) -> Optional[TrackSnapshot]:
        """Return a read-only snapshot for a track, or None if unknown."""
        state = self._states.get(int(track_id))
        if state is None:
            return None
        return self._make_snapshot(state)

    def active_track_ids(self) -> List[int]:
        """Track IDs currently held (not yet evicted)."""
        return list(self._states.keys())

    def reset(self, track_id: Optional[int] = None) -> None:
        """Clear state for one track, or all state if track_id is None."""
        if track_id is None:
            self._states.clear()
            self._last_known_frame_index = None
            self._call_count = 0
        else:
            self._states.pop(int(track_id), None)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _make_snapshot(self, state: _TrackState) -> TrackSnapshot:
        prev_area = _bbox_area(state.prev_bbox) if state.prev_bbox else None
        return TrackSnapshot(
            track_id=state.track_id,
            class_name=state.class_name,
            frame_index=state.last_frame_index,
            timestamp=state.last_timestamp,
            bbox=state.last_bbox,
            centroid=state.last_centroid,
            previous_bbox=state.prev_bbox,
            previous_centroid=state.prev_centroid,
            current_area=_bbox_area(state.last_bbox),
            previous_area=prev_area,
            centroid_history=list(state.centroid_history),
            compensated_centroid_history=list(state.compensated_centroid_history),
            crop_history=list(state.crop_history),
        )

    def _crop_and_resize(
        self,
        gray: np.ndarray,
        bbox: BBox,
    ) -> Optional[np.ndarray]:
        if gray is None or gray.ndim != 2:
            return None
        h, w = gray.shape[:2]
        if h == 0 or w == 0:
            return None

        x1, y1, x2, y2 = bbox
        x1i = int(np.floor(x1))
        y1i = int(np.floor(y1))
        x2i = int(np.ceil(x2))
        y2i = int(np.ceil(y2))

        x1i = max(0, min(x1i, w))
        y1i = max(0, min(y1i, h))
        x2i = max(0, min(x2i, w))
        y2i = max(0, min(y2i, h))

        if x2i <= x1i or y2i <= y1i:
            return None

        crop = gray[y1i:y2i, x1i:x2i]
        if crop.size == 0:
            return None

        try:
            return cv2.resize(
                crop, self.crop_target_size, interpolation=cv2.INTER_AREA
            )
        except cv2.error:
            return None

    def _evict(self, current_frame_index: int) -> None:
        if self.max_missing_frames < 0:
            return
        cutoff = current_frame_index - self.max_missing_frames
        stale = [
            tid for tid, st in self._states.items()
            if st.last_frame_index < cutoff
        ]
        for tid in stale:
            del self._states[tid]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _sanitize_bbox(bbox) -> Optional[BBox]:
    if bbox is None:
        return None
    try:
        x1, y1, x2, y2 = bbox
    except (TypeError, ValueError):
        return None
    try:
        vals = (float(x1), float(y1), float(x2), float(y2))
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(v) for v in vals):
        return None
    return vals


def _sanitize_centroid(centroid) -> Optional[Centroid]:
    if centroid is None:
        return None
    try:
        cx, cy = centroid
    except (TypeError, ValueError):
        return None
    try:
        vals = (float(cx), float(cy))
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(v) for v in vals):
        return None
    return vals


def _bbox_area(bbox: Optional[BBox]) -> float:
    if bbox is None:
        return 0.0
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    if w <= 0.0 or h <= 0.0:
        return 0.0
    return float(w * h)