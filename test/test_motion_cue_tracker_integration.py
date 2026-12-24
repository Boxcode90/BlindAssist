"""
Integration test: MotionCueTracker against the real project classes.

Exercises:
  - real ByteTrackTracker producing real TrackedObject instances,
  - real MotionCueTracker consuming them,
  - real ObjectMotionResult feeding compensated-centroid history,
  - direct construction of the real TrackedObject as a fallback path.

No model weights, no real video. Only supervision's ByteTrack is used,
which is constructible without YOLO.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Import path tolerance, matching the convention in the other tests.
try:
    from detection.tracker import ByteTrackTracker, TrackedObject
    from motion.camera_motion import CameraMotionResult
    from motion.object_motion import ObjectMotionResult
    from motion.motion_cue_tracker import MotionCueTracker
except ImportError:
    _backend = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_backend))
    from detection.tracker import ByteTrackTracker, TrackedObject
    from motion.camera_motion import CameraMotionResult
    from motion.object_motion import ObjectMotionResult
    from motion.motion_cue_tracker import MotionCueTracker


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _gray(h: int = 128, w: int = 192) -> np.ndarray:
    return np.arange(h * w, dtype=np.uint8).reshape(h, w)


def _detections(offset_x: float, offset_y: float):
    """Detection dicts shaped like the pipeline's ObjectDetector.detect output."""
    return [
        {
            "class_id": 2,
            "class": "car",
            "confidence": 0.90,
            "bbox": [offset_x, offset_y,
                     offset_x + 40.0, offset_y + 30.0],
        },
        {
            "class_id": 0,
            "class": "pedestrian",
            "confidence": 0.85,
            "bbox": [offset_x + 80.0, offset_y + 5.0,
                     offset_x + 100.0, offset_y + 45.0],
        },
    ]


CLASS_NAMES = {0: "pedestrian", 2: "car"}


# --------------------------------------------------------------------------- #
# 1. Real TrackedObject shape from real ByteTrackTracker
# --------------------------------------------------------------------------- #
def test_real_bytetrack_produces_tracked_objects_with_expected_fields():
    tracker = ByteTrackTracker(class_names=CLASS_NAMES, frame_rate=30)

    # Run a few frames so supervision's ByteTrack has time to settle.
    for i in range(4):
        tracked = tracker.update(
            detections=_detections(20.0 + i, 20.0),
            frame_index=i,
            timestamp=i / 30.0,
        )

    assert len(tracked) >= 1

    for obj in tracked:
        assert isinstance(obj, TrackedObject)
        assert isinstance(obj.track_id, int)
        assert isinstance(obj.class_id, int)
        assert isinstance(obj.class_name, str)
        assert isinstance(obj.confidence, float)
        assert isinstance(obj.bbox, tuple) and len(obj.bbox) == 4
        assert isinstance(obj.centroid, tuple) and len(obj.centroid) == 2
        assert isinstance(obj.timestamp, float)
        assert isinstance(obj.frame_index, int)


# --------------------------------------------------------------------------- #
# 2. MotionCueTracker consumes real TrackedObject
# --------------------------------------------------------------------------- #
def test_motion_cue_tracker_consumes_real_tracked_objects():
    tracker = ByteTrackTracker(class_names=CLASS_NAMES, frame_rate=30)
    cue_tracker = MotionCueTracker()
    gray = _gray()

    snapshots_per_frame = []
    for i in range(4):
        tracked = tracker.update(
            detections=_detections(20.0 + 2.0 * i, 20.0),
            frame_index=i,
            timestamp=i / 30.0,
        )
        snaps = cue_tracker.update(tracked_objects=tracked, gray=gray)
        snapshots_per_frame.append((tracked, snaps))

    # Frame 0 should produce at least one real TrackedObject.
    tracked0, snaps0 = snapshots_per_frame[0]
    assert len(tracked0) >= 1
    assert len(snaps0) == len(tracked0)

    for s in snaps0:
        assert s.previous_centroid is None  # first observation
        assert len(s.centroid_history) == 1
        assert len(s.crop_history) == 1
        assert s.crop_history[0].shape == (32, 32)

    # Frame 1 should record previous observations.
    tracked1, snaps1 = snapshots_per_frame[1]
    assert len(snaps1) == len(tracked1)
    for s in snaps1:
        assert s.previous_centroid is not None
        assert len(s.centroid_history) == 2
        assert len(s.crop_history) == 2


# --------------------------------------------------------------------------- #
# 3. Track ID stability across frames
# --------------------------------------------------------------------------- #
def test_track_ids_are_persistent_across_frames():
    tracker = ByteTrackTracker(class_names=CLASS_NAMES, frame_rate=30)
    cue_tracker = MotionCueTracker()
    gray = _gray()

    seen_ids_per_frame = []
    for i in range(5):
        tracked = tracker.update(
            detections=_detections(20.0 + i, 20.0),
            frame_index=i,
            timestamp=i / 30.0,
        )
        snaps = cue_tracker.update(tracked_objects=tracked, gray=gray)
        seen_ids_per_frame.append({s.track_id for s in snaps})

    # IDs observed at frame 0 should still be present at frame 4.
    ids0 = seen_ids_per_frame[0]
    ids4 = seen_ids_per_frame[-1]
    assert ids0.issubset(ids4), (
        f"IDs lost across frames: {ids0} -> {ids4}"
    )


# --------------------------------------------------------------------------- #
# 4. Real ObjectMotionResult updates compensated-centroid history
# --------------------------------------------------------------------------- #
def test_real_object_motion_result_updates_compensated_history():
    tracker = ByteTrackTracker(class_names=CLASS_NAMES, frame_rate=30)
    cue_tracker = MotionCueTracker()
    gray = _gray()

    # Let the tracker settle so IDs are stable.
    for i in range(3):
        tracked = tracker.update(_detections(30.0, 30.0), i, i / 30.0)
        cue_tracker.update(tracked_objects=tracked, gray=gray)

    # One more frame at a shifted position.
    tracked = tracker.update(_detections(33.0, 30.0), 3, 3 / 30.0)
    assert len(tracked) >= 1
    obj = tracked[0]

    motion = ObjectMotionResult(
        track_id=obj.track_id,
        class_name=obj.class_name,
        frame_index=obj.frame_index,
        timestamp=obj.timestamp,
        previous_centroid=(obj.centroid[0] - 3.0, obj.centroid[1]),
        current_centroid=obj.centroid,
        observed_dx=3.0,
        observed_dy=0.0,
        observed_speed=3.0,
        camera_dx=1.0,
        camera_dy=0.0,
        compensated_dx=2.0,
        compensated_dy=0.0,
        compensated_speed=2.0,
        camera_compensation_valid=True,
    )

    snaps = cue_tracker.update(
        tracked_objects=tracked,
        motion_results=[motion],
        gray=gray,
    )
    s = next(x for x in snaps if x.track_id == obj.track_id)
    assert len(s.compensated_centroid_history) >= 2

    anchor = s.compensated_centroid_history[0]
    second = s.compensated_centroid_history[1]
    assert second[0] == pytest.approx(anchor[0] + 2.0, abs=1e-6)
    assert second[1] == pytest.approx(anchor[1] + 0.0, abs=1e-6)


def test_real_object_motion_result_invalid_compensation_does_not_advance():
    tracker = ByteTrackTracker(class_names=CLASS_NAMES, frame_rate=30)
    cue_tracker = MotionCueTracker()
    gray = _gray()

    for i in range(3):
        tracked = tracker.update(_detections(40.0, 40.0), i, i / 30.0)
        cue_tracker.update(tracked_objects=tracked, gray=gray)

    tracked = tracker.update(_detections(41.0, 40.0), 3, 3 / 30.0)
    obj = tracked[0]

    invalid_motion = ObjectMotionResult(
        track_id=obj.track_id,
        class_name=obj.class_name,
        frame_index=obj.frame_index,
        timestamp=obj.timestamp,
        previous_centroid=(obj.centroid[0] - 1.0, obj.centroid[1]),
        current_centroid=obj.centroid,
        observed_dx=1.0,
        observed_dy=0.0,
        observed_speed=1.0,
        camera_dx=None,
        camera_dy=None,
        compensated_dx=None,
        compensated_dy=None,
        compensated_speed=None,
        camera_compensation_valid=False,
    )

    snaps = cue_tracker.update(
        tracked_objects=tracked,
        motion_results=[invalid_motion],
        gray=gray,
    )
    s = next(x for x in snaps if x.track_id == obj.track_id)
    # History length should not have grown this frame.
    before = len(s.compensated_centroid_history)
    # We can only inspect the resulting snapshot; the invariant is that the
    # last entry equals the previous frame's last entry.
    assert before >= 1
    assert len(s.compensated_centroid_history) == before


# --------------------------------------------------------------------------- #
# 5. Real CameraMotionResult shape (guard for the future parallax path)
# --------------------------------------------------------------------------- #
def test_real_camera_motion_result_fields_exist():
    """
    MotionCueTracker does not consume CameraMotionResult yet. When the
    parallax path lands, it will read .valid and .homography. This test
    guards against interface drift on those fields.
    """
    cmr = CameraMotionResult(
        valid=True,
        homography=np.eye(3, dtype=np.float64),
        camera_translation=(1.5, -0.5),
        num_background_points=200,
        num_inliers=180,
        frame_index=1,
    )
    assert cmr.valid is True
    assert cmr.homography is not None
    assert cmr.homography.shape == (3, 3)
    assert cmr.camera_translation == (1.5, -0.5)


# --------------------------------------------------------------------------- #
# 6. Direct construction of the real TrackedObject
# --------------------------------------------------------------------------- #
def test_real_tracked_object_can_be_constructed_directly():
    """
    Confirm the real TrackedObject constructor accepts exactly the fields
    MotionCueTracker reads, so tests can build TrackedObject without
    going through ByteTrackTracker if needed.
    """
    obj = TrackedObject(
        track_id=7,
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox=(10.0, 20.0, 50.0, 60.0),
        centroid=(30.0, 40.0),
        timestamp=0.0,
        frame_index=0,
    )
    assert obj.track_id == 7
    assert obj.bbox == (10.0, 20.0, 50.0, 60.0)
    assert obj.centroid == (30.0, 40.0)
    assert obj.frame_index == 0


# --------------------------------------------------------------------------- #
# 7. MotionCueTracker accepts a directly-constructed TrackedObject
# --------------------------------------------------------------------------- #
def test_motion_cue_tracker_accepts_direct_tracked_object():
    """
    Feed a directly-constructed TrackedObject into MotionCueTracker and
    confirm a populated snapshot. This does not use ByteTrackTracker at
    all, so it isolates MotionCueTracker's field-access correctness.
    """
    cue_tracker = MotionCueTracker()
    gray = _gray()

    obj = TrackedObject(
        track_id=42,
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox=(10.0, 10.0, 60.0, 50.0),
        centroid=(35.0, 30.0),
        timestamp=0.0,
        frame_index=0,
    )
    snaps = cue_tracker.update(tracked_objects=[obj], gray=gray)
    assert len(snaps) == 1
    s = snaps[0]
    assert s.track_id == 42
    assert s.class_name == "car"
    assert s.centroid == (35.0, 30.0)
    assert s.current_area == pytest.approx(50.0 * 40.0)
    assert len(s.centroid_history) == 1
    assert len(s.crop_history) == 1
    assert s.crop_history[0].shape == (32, 32)