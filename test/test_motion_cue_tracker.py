"""
Focused unit tests for MotionCueTracker.

Covers:
  - Initial track creation and subsequent updates.
  - Multiple independent track IDs.
  - Bounded centroid, compensated-centroid, and crop histories.
  - Missing-track eviction at the configured timeout.
  - Configurable timeout and the default of 10.
  - Invalid inputs handled safely.
  - reset() behaviour.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pytest

try:
    from motion.motion_cue_tracker import MotionCueTracker, TrackSnapshot
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from motion.motion_cue_tracker import MotionCueTracker, TrackSnapshot


# --------------------------------------------------------------------------- #
# Test doubles
# --------------------------------------------------------------------------- #
@dataclass
class _FakeTrackedObject:
    track_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]
    centroid: Tuple[float, float]
    frame_index: int
    timestamp: float


@dataclass
class _FakeMotionResult:
    track_id: int
    compensated_dx: Optional[float]
    compensated_dy: Optional[float]
    camera_compensation_valid: bool


def _to(tid, frame, cx, cy, w=20.0, h=20.0, cls="car"):
    return _FakeTrackedObject(
        track_id=tid,
        class_name=cls,
        bbox=(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0),
        centroid=(cx, cy),
        frame_index=frame,
        timestamp=frame * 0.033,
    )


def _mr(tid, cdx, cdy, valid=True):
    return _FakeMotionResult(
        track_id=tid,
        compensated_dx=cdx,
        compensated_dy=cdy,
        camera_compensation_valid=valid,
    )


def _gray(h=64, w=64):
    # Deterministic synthetic image.
    return np.arange(h * w, dtype=np.uint8).reshape(h, w)


# --------------------------------------------------------------------------- #
# 1. Creation and updates
# --------------------------------------------------------------------------- #
def test_first_update_creates_track():
    t = MotionCueTracker()
    snaps = t.update([_to(1, 0, 32.0, 32.0)])
    assert len(snaps) == 1
    s = snaps[0]
    assert s.track_id == 1
    assert s.class_name == "car"
    assert s.frame_index == 0
    assert s.centroid == (32.0, 32.0)
    assert s.previous_centroid is None
    assert s.previous_bbox is None
    assert s.current_area == pytest.approx(400.0)
    assert s.previous_area is None
    assert s.centroid_history == [(32.0, 32.0)]
    # First observation anchors the compensated history.
    assert s.compensated_centroid_history == [(32.0, 32.0)]
    assert s.crop_history == []


def test_subsequent_update_records_previous():
    t = MotionCueTracker()
    t.update([_to(1, 0, 32.0, 32.0)])
    snaps = t.update([_to(1, 1, 34.0, 33.0)])
    s = snaps[0]
    assert s.frame_index == 1
    assert s.centroid == (34.0, 33.0)
    assert s.previous_centroid == (32.0, 32.0)
    assert s.previous_bbox is not None
    assert s.current_area == pytest.approx(400.0)
    assert s.previous_area == pytest.approx(400.0)
    assert s.centroid_history == [(32.0, 32.0), (34.0, 33.0)]


# --------------------------------------------------------------------------- #
# 2. Multiple independent tracks
# --------------------------------------------------------------------------- #
def test_multiple_tracks_are_independent():
    t = MotionCueTracker()
    t.update([_to(1, 0, 10.0, 10.0), _to(2, 0, 50.0, 50.0)])
    t.update([_to(1, 1, 11.0, 10.0), _to(2, 1, 49.0, 50.0)])
    t.update([_to(1, 2, 12.0, 10.0)])  # track 2 missing

    s1 = t.get_snapshot(1)
    s2 = t.get_snapshot(2)
    assert s1 is not None and s2 is not None
    assert s1.centroid_history == [(10.0, 10.0), (11.0, 10.0), (12.0, 10.0)]
    assert s2.centroid_history == [(50.0, 50.0), (49.0, 50.0)]
    assert 1 in t.active_track_ids()
    assert 2 in t.active_track_ids()


def test_unknown_track_returns_none():
    t = MotionCueTracker()
    assert t.get_snapshot(999) is None
    assert t.active_track_ids() == []


# --------------------------------------------------------------------------- #
# 3. Bounded histories
# --------------------------------------------------------------------------- #
def test_centroid_history_is_bounded():
    t = MotionCueTracker(centroid_history_len=3)
    for i in range(6):
        t.update([_to(1, i, float(i), 0.0)])
    s = t.get_snapshot(1)
    assert len(s.centroid_history) == 3
    # Deque keeps the most recent entries.
    assert s.centroid_history == [(3.0, 0.0), (4.0, 0.0), (5.0, 0.0)]


def test_compensated_centroid_history_is_bounded():
    t = MotionCueTracker(compensated_centroid_history_len=3)
    t.update([_to(1, 0, 0.0, 0.0)])
    for i in range(1, 6):
        t.update(
            [_to(1, i, float(i), 0.0)],
            motion_results=[_mr(1, 1.0, 0.0)],
        )
    s = t.get_snapshot(1)
    assert len(s.compensated_centroid_history) == 3
    # First entry is (0,0) anchor; each subsequent adds (1,0).
    # After 5 updates: (0,0), (1,0), (2,0), (3,0), (4,0), (5,0) -> last 3.
    assert s.compensated_centroid_history == [
        (3.0, 0.0), (4.0, 0.0), (5.0, 0.0)
    ]


def test_crop_history_is_bounded():
    t = MotionCueTracker(crop_history_len=2)
    g = _gray()
    for i in range(5):
        t.update([_to(1, i, 20.0, 20.0)], gray=g)
    s = t.get_snapshot(1)
    assert len(s.crop_history) == 2
    for crop in s.crop_history:
        assert crop.shape == t.crop_target_size


# --------------------------------------------------------------------------- #
# 4. Compensated centroid accumulation
# --------------------------------------------------------------------------- #
def test_compensated_history_only_updates_when_valid():
    t = MotionCueTracker()
    t.update([_to(1, 0, 0.0, 0.0)])
    # Invalid compensation: no update to compensated history.
    t.update([_to(1, 1, 1.0, 0.0)], motion_results=[_mr(1, 1.0, 0.0, valid=False)])
    s = t.get_snapshot(1)
    assert s.compensated_centroid_history == [(0.0, 0.0)]

    # Valid compensation on next frame.
    t.update([_to(1, 2, 2.0, 0.0)], motion_results=[_mr(1, 1.0, 0.5)])
    s = t.get_snapshot(1)
    assert s.compensated_centroid_history == [(0.0, 0.0), (1.0, 0.5)]


def test_no_motion_results_leaves_compensated_unchanged():
    t = MotionCueTracker()
    t.update([_to(1, 0, 5.0, 5.0)])
    t.update([_to(1, 1, 6.0, 5.0)])
    s = t.get_snapshot(1)
    assert s.compensated_centroid_history == [(5.0, 5.0)]


# --------------------------------------------------------------------------- #
# 5. Eviction
# --------------------------------------------------------------------------- #
def test_evicts_after_default_timeout():
    t = MotionCueTracker()  # default max_missing_frames = 10
    t.update([_to(1, 0, 0.0, 0.0)])
    # Advance 11 frames with no track 1
    for i in range(1, 12):
        t.update([_to(2, i, 10.0, 10.0)])
    assert 1 not in t.active_track_ids()
    assert t.get_snapshot(1) is None


def test_track_survives_within_timeout():
    t = MotionCueTracker(max_missing_frames=5)
    t.update([_to(1, 0, 0.0, 0.0)])
    for i in range(1, 5):
        t.update([_to(2, i, 10.0, 10.0)])
    assert 1 in t.active_track_ids()


def test_configurable_timeout_1():
    t = MotionCueTracker(max_missing_frames=1)
    t.update([_to(1, 0, 0.0, 0.0)])
    t.update([_to(2, 1, 10.0, 10.0)])
    # After one missing frame, cutoff = 1 - 1 = 0; last_seen(1) = 0 -> kept.
    assert 1 in t.active_track_ids()
    t.update([_to(2, 2, 10.0, 10.0)])
    # cutoff = 2 - 1 = 1; last_seen(1) = 0 < 1 -> evicted.
    assert 1 not in t.active_track_ids()


def test_default_max_missing_frames_is_10():
    t = MotionCueTracker()
    assert t.max_missing_frames == 10


# --------------------------------------------------------------------------- #
# 6. Invalid inputs
# --------------------------------------------------------------------------- #
def test_invalid_bbox_skipped():
    t = MotionCueTracker()
    obj = _FakeTrackedObject(
        track_id=1, class_name="car",
        bbox=(float("nan"), 0.0, 1.0, 1.0),  # NaN bbox
        centroid=(0.0, 0.0), frame_index=0, timestamp=0.0,
    )
    snaps = t.update([obj])
    assert snaps == []
    assert t.active_track_ids() == []


def test_invalid_centroid_skipped():
    t = MotionCueTracker()
    obj = _FakeTrackedObject(
        track_id=1, class_name="car",
        bbox=(0.0, 0.0, 10.0, 10.0),
        centroid=(float("inf"), 0.0),
        frame_index=0, timestamp=0.0,
    )
    snaps = t.update([obj])
    assert snaps == []


def test_gray_none_does_not_update_crops():
    t = MotionCueTracker()
    t.update([_to(1, 0, 20.0, 20.0)], gray=None)
    s = t.get_snapshot(1)
    assert s.crop_history == []


def test_crop_skipped_for_degenerate_bbox():
    t = MotionCueTracker()
    obj = _FakeTrackedObject(
        track_id=1, class_name="car",
        bbox=(10.0, 10.0, 10.0, 10.0),  # zero-area
        centroid=(10.0, 10.0), frame_index=0, timestamp=0.0,
    )
    t.update([obj], gray=_gray())
    s = t.get_snapshot(1)
    assert s.crop_history == []


def test_empty_tracked_objects_returns_empty():
    t = MotionCueTracker()
    snaps = t.update([])
    assert snaps == []


def test_crop_resized_to_target_size():
    t = MotionCueTracker(crop_target_size=(16, 24))
    t.update([_to(1, 0, 20.0, 20.0)], gray=_gray())
    s = t.get_snapshot(1)
    assert len(s.crop_history) == 1
    # cv2.resize produces (width, height) tuple in (cols, rows).
    assert s.crop_history[0].shape == (24, 16)


# --------------------------------------------------------------------------- #
# 7. Reset
# --------------------------------------------------------------------------- #
def test_reset_one_track():
    t = MotionCueTracker()
    t.update([_to(1, 0, 0.0, 0.0), _to(2, 0, 10.0, 10.0)])
    t.reset(1)
    assert t.get_snapshot(1) is None
    assert t.get_snapshot(2) is not None


def test_reset_all():
    t = MotionCueTracker()
    t.update([_to(1, 0, 0.0, 0.0), _to(2, 0, 10.0, 10.0)])
    t.reset()
    assert t.active_track_ids() == []


# --------------------------------------------------------------------------- #
# 8. Constructor validation
# --------------------------------------------------------------------------- #
def test_invalid_constructor_args_rejected():
    with pytest.raises(ValueError):
        MotionCueTracker(max_missing_frames=-1)
    with pytest.raises(ValueError):
        MotionCueTracker(centroid_history_len=0)
    with pytest.raises(ValueError):
        MotionCueTracker(compensated_centroid_history_len=0)
    with pytest.raises(ValueError):
        MotionCueTracker(crop_history_len=0)
    with pytest.raises(ValueError):
        MotionCueTracker(crop_target_size=(0, 32))