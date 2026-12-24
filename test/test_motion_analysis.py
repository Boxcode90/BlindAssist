"""Unit tests for conservative motion classification.

These tests exercise MotionAnalyzer directly and ObjectMotionEstimator
through synthetic camera-motion interfaces. They do NOT prove that real
hallway video is classified correctly; that requires running the full
pipeline on representative video.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# Allow `python -m pytest test/test_motion_analysis.py` from backend/.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from motion.motion_analysis import (  # noqa: E402
    MotionAnalysisConfig,
    MotionAnalyzer,
    MOTION_LABEL_MOVING,
    MOTION_LABEL_STATIC,
    MOTION_LABEL_UNCERTAIN,
    REASON_SPEED_HIGH,
    REASON_SPEED_HIGH_AMBIGUOUS,
    REASON_BBOX_GROWTH_AMBIGUOUS,
    REASON_SPEED_LOW,
    REASON_NO_MEASUREMENT,
    REASON_INSUFFICIENT_HISTORY,
)
from motion.object_motion import ObjectMotionEstimator  # noqa: E402


def make_object(track_id=1, frame_index=0, bbox=(0.0, 0.0, 30.0, 30.0)):
    x1, y1, x2, y2 = bbox
    return SimpleNamespace(
        track_id=track_id,
        class_id=0,
        class_name="person",
        confidence=0.9,
        bbox=bbox,
        centroid=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
        timestamp=float(frame_index) / 30.0,
        frame_index=frame_index,
    )


def make_filtered(track_id=1, frame_index=0, speed=10.0, ready=True):
    return SimpleNamespace(
        track_id=track_id,
        class_name="person",
        frame_index=frame_index,
        timestamp=float(frame_index) / 30.0,
        filter_ready=bool(ready),
        filtered_speed=float(speed),
    )


def stable_bbox(frame_index):
    return (0.0, 0.0, 30.0, 30.0)


def growing_bbox(frame_index):
    # Area 900 for the first three samples, area 1600 for the last three.
    # With bbox_min_samples=6, older_count=3, recent_count=3 this is
    # unambiguous growth well above the default 5% threshold.
    if frame_index < 3:
        return (0.0, 0.0, 30.0, 30.0)
    return (0.0, 0.0, 40.0, 40.0)


def run_six_frames(analyzer, speed, bbox_fn, start=0):
    last_result = None
    for frame_index in range(start, start + 6):
        results = analyzer.update(
            tracked_objects=[make_object(1, frame_index, bbox_fn(frame_index))],
            filtered_results=[make_filtered(1, frame_index, speed, ready=True)],
            frame_index=frame_index,
        )
        last_result = results[1]
    return last_result


def test_high_speed_with_stable_bbox_is_moving():
    analyzer = MotionAnalyzer(MotionAnalysisConfig())
    result = run_six_frames(analyzer, speed=10.0, bbox_fn=stable_bbox)

    assert result.label == MOTION_LABEL_MOVING
    assert result.reason == REASON_SPEED_HIGH
    assert result.bbox_growth_available is True
    assert result.bbox_growth_rate is not None
    assert result.bbox_growth_rate < analyzer.config.bbox_growth_threshold


def test_high_speed_with_growing_bbox_is_uncertain():
    analyzer = MotionAnalyzer(MotionAnalysisConfig())
    result = run_six_frames(analyzer, speed=10.0, bbox_fn=growing_bbox)

    assert result.label == MOTION_LABEL_UNCERTAIN
    assert result.reason == REASON_SPEED_HIGH_AMBIGUOUS
    assert result.bbox_growth_available is True
    assert result.bbox_growth_rate is not None
    assert result.bbox_growth_rate >= analyzer.config.bbox_growth_threshold


def test_low_speed_with_growing_bbox_is_uncertain_not_moving():
    analyzer = MotionAnalyzer(MotionAnalysisConfig())
    result = run_six_frames(analyzer, speed=0.5, bbox_fn=growing_bbox)

    assert result.label == MOTION_LABEL_UNCERTAIN
    assert result.reason == REASON_BBOX_GROWTH_AMBIGUOUS
    assert result.bbox_growth_available is True


def test_low_speed_with_stable_bbox_is_static():
    analyzer = MotionAnalyzer(MotionAnalysisConfig())
    result = run_six_frames(analyzer, speed=0.5, bbox_fn=stable_bbox)

    assert result.label == MOTION_LABEL_STATIC
    assert result.reason == REASON_SPEED_LOW
    assert result.bbox_growth_available is True


def test_missing_filtered_measurement_is_uncertain():
    analyzer = MotionAnalyzer(MotionAnalysisConfig())
    results = analyzer.update(
        tracked_objects=[make_object(1, 0, stable_bbox(0))],
        filtered_results=[],
        frame_index=0,
    )

    result = results[1]
    assert result.label == MOTION_LABEL_UNCERTAIN
    assert result.reason == REASON_NO_MEASUREMENT
    assert result.filtered_speed is None


def test_unready_filtered_measurement_is_uncertain_not_static():
    analyzer = MotionAnalyzer(MotionAnalysisConfig())
    results = analyzer.update(
        tracked_objects=[make_object(1, 0, stable_bbox(0))],
        filtered_results=[make_filtered(1, 0, speed=10.0, ready=False)],
        frame_index=0,
    )

    result = results[1]
    assert result.label == MOTION_LABEL_UNCERTAIN
    assert result.reason == REASON_INSUFFICIENT_HISTORY
    assert result.filtered_speed is None


def test_high_speed_with_insufficient_bbox_history_still_moving():
    # Bbox cue is unavailable, so high speed is not contradicted by growth.
    analyzer = MotionAnalyzer(MotionAnalysisConfig())
    results = analyzer.update(
        tracked_objects=[make_object(1, 0, growing_bbox(0))],
        filtered_results=[make_filtered(1, 0, speed=10.0, ready=True)],
        frame_index=0,
    )

    result = results[1]
    assert result.label == MOTION_LABEL_MOVING
    assert result.reason == REASON_SPEED_HIGH
    assert result.bbox_growth_available is False
    assert result.bbox_samples == 1


def test_one_frame_gap_resets_bbox_history_and_avoids_stale_growth_label():
    analyzer = MotionAnalyzer(
        MotionAnalysisConfig(max_missing_frames=0)
    )

    # Six growing-bbox frames with high speed -> ambiguous.
    result = run_six_frames(analyzer, speed=10.0, bbox_fn=growing_bbox)
    assert result.label == MOTION_LABEL_UNCERTAIN
    assert result.reason == REASON_SPEED_HIGH_AMBIGUOUS

    # Track absent for exactly one frame.
    analyzer.update(tracked_objects=[], filtered_results=[], frame_index=6)

    # Reappears on frame 7. History must reset; stale growth must not apply.
    results = analyzer.update(
        tracked_objects=[make_object(1, 7, stable_bbox(7))],
        filtered_results=[make_filtered(1, 7, speed=10.0, ready=True)],
        frame_index=7,
    )
    result = results[1]

    assert result.bbox_samples == 1
    assert result.bbox_growth_available is False
    assert result.label == MOTION_LABEL_MOVING
    assert result.reason == REASON_SPEED_HIGH


def test_update_signature_and_result_fields_used_by_main():
    analyzer = MotionAnalyzer(MotionAnalysisConfig())
    results = analyzer.update(
        tracked_objects=[make_object(1, 0)],
        filtered_results=[make_filtered(1, 0, speed=10.0, ready=True)],
        frame_index=0,
    )

    result = results[1]
    for attr in (
        "track_id",
        "label",
        "reason",
        "filtered_speed",
        "bbox_growth_rate",
        "bbox_samples",
        "bbox_growth_available",
    ):
        assert hasattr(result, attr)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"speed_threshold_px_per_frame": 0},
        {"speed_threshold_px_per_frame": -1.0},
        {"bbox_window_size": 0},
        {"bbox_window_size": 5, "bbox_min_samples": 6},
        {"bbox_min_samples": 1},
        {"bbox_older_count": 0},
        {"bbox_recent_count": 0},
        {"bbox_window_size": 5, "bbox_older_count": 3, "bbox_recent_count": 3},
        {"bbox_growth_threshold": -0.01},
        {"bbox_min_area_px2": -1.0},
        {"max_missing_frames": -1},
    ],
)
def test_invalid_configuration_raises(kwargs):
    with pytest.raises(ValueError):
        MotionAnalysisConfig(**kwargs)


def test_object_motion_homography_compensation_residual():
    estimator = ObjectMotionEstimator()

    homography = np.array(
        [[1.0, 0.0, 10.0],
         [0.0, 1.0, 0.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    cam0 = SimpleNamespace(
        valid=True,
        camera_translation=(10.0, 0.0),
        homography=homography,
        frame_index=0,
    )
    cam1 = SimpleNamespace(
        valid=True,
        camera_translation=(10.0, 0.0),
        homography=homography,
        frame_index=1,
    )

    # Previous centroid = (100, 100).
    estimator.update(
        [make_object(1, 0, bbox=(90.0, 90.0, 110.0, 110.0))],
        cam0,
    )
    # Current centroid = (105, 100). Observed dx = +5.
    # Homography projects previous centroid to (110, 100).
    # Compensated residual dx = 105 - 110 = -5.
    results = estimator.update(
        [make_object(1, 1, bbox=(90.0, 80.0, 120.0, 120.0))],
        cam1,
    )

    assert len(results) == 1
    result = results[0]
    assert result.camera_compensation_valid is True
    assert result.compensated_dx == pytest.approx(-5.0)
    assert result.compensated_dy == pytest.approx(0.0)
    assert result.compensated_speed == pytest.approx(5.0)


def test_object_motion_invalid_camera_does_not_produce_zero_motion():
    estimator = ObjectMotionEstimator()
    cam_invalid0 = SimpleNamespace(
        valid=False,
        camera_translation=None,
        homography=None,
        frame_index=0,
    )
    cam_invalid1 = SimpleNamespace(
        valid=False,
        camera_translation=None,
        homography=None,
        frame_index=1,
    )

    estimator.update(
        [make_object(1, 0, bbox=(90.0, 90.0, 110.0, 110.0))],
        cam_invalid0,
    )
    results = estimator.update(
        [make_object(1, 1, bbox=(95.0, 90.0, 115.0, 110.0))],
        cam_invalid1,
    )

    assert len(results) == 1
    result = results[0]
    assert result.camera_compensation_valid is False
    assert result.compensated_dx is None
    assert result.compensated_dy is None
    assert result.compensated_speed is None