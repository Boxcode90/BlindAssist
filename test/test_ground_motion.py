"""
Tests for backend.motion.ground_motion.GroundMotionEstimator.

Run:  pytest backend/motion/tests/test_ground_motion.py -v
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from backend.motion.ground_motion import (
    MOTION_LABEL_MOVING,
    MOTION_LABEL_STATIC,
    MOTION_LABEL_UNCERTAIN,
    REF_REASON_SCENE_CUT,
    TRACK_REASON_CLASS_NOT_CONFIGURED,
    TRACK_REASON_FRAME_GAP,
    TRACK_REASON_NO_GROUND_REF,
    TRACK_REASON_OK,
    GroundMotionEstimator,
    ReferenceRegionConfig,
)


@dataclass
class MockTrack:
    track_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]
    frame_index: int = 0
    timestamp: float = 0.0
    confidence: float = 1.0


def _textured_bg(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (h, w), dtype=np.uint8)
    return cv2.GaussianBlur(img, (5, 5), 1.0)


def _draw_object(
    frame: np.ndarray,
    bbox: Tuple[float, float, float, float],
    color: int = 200,
) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(
        out,
        (int(bbox[0]), int(bbox[1])),
        (int(bbox[2]), int(bbox[3])),
        color, -1,
    )
    return out


def _make_motion_sequence(
    h: int, w: int, seed: int, n_frames: int,
    bg_per_frame: Tuple[float, float],
    obj_per_frame: List[Tuple[float, float, float, float]],
    obj_color: int = 200,
) -> List[Tuple[np.ndarray, Tuple[float, float, float, float]]]:
    """
    Build n_frames frames where the background shifts cumulatively by
    `bg_per_frame` per frame and the object is drawn at obj_per_frame[i].
    """
    bg = _textured_bg(h, w, seed=seed)
    out = []
    for i in range(n_frames):
        dx = bg_per_frame[0] * i
        dy = bg_per_frame[1] * i
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(
            bg, M, (w, h), borderMode=cv2.BORDER_REFLECT
        )
        bbox = obj_per_frame[i]
        frame = _draw_object(frame, bbox, obj_color)
        out.append((frame, bbox))
    return out


def _make_estimator(regions, **overrides) -> GroundMotionEstimator:
    cfg = dict(
        reference_regions=regions,
        proc_scale=0.5,
        moving_threshold=0.08,
        static_threshold=0.02,
        history_size=4,
        moving_min_count=2,
        static_min_count=2,
        hysteresis_frames=1,
        scene_cut_thresh=45.0,
    )
    cfg.update(overrides)
    return GroundMotionEstimator(**cfg)


def _ground_region(name: str = "road") -> ReferenceRegionConfig:
    return ReferenceRegionConfig(
        name=name,
        polygon_norm=[(0.05, 0.4), (0.95, 0.4), (0.95, 0.98), (0.05, 0.98)],
        applies_to_ground_contact=True,
    )


def _building_region(name: str = "facade") -> ReferenceRegionConfig:
    return ReferenceRegionConfig(
        name=name,
        polygon_norm=[(0.05, 0.02), (0.95, 0.02), (0.95, 0.35), (0.05, 0.35)],
        applies_to_ground_contact=False,
    )


def _run_frames(
    estimator,
    frames_and_bboxes,
    class_name: str = "car",
    track_id: int = 1,
    frame_start: int = 0,
):
    results = []
    for i, (frame, bbox) in enumerate(frames_and_bboxes):
        track = MockTrack(
            track_id=track_id,
            class_name=class_name,
            bbox=bbox,
            frame_index=frame_start + i,
            timestamp=float(frame_start + i) / 30.0,
        )
        res = estimator.update(frame, [track])
        results.append(res.tracks[track_id])
    return results


# --------------------------------------------------------------------------
# 1. Stationary object, stationary camera  -> STATIC
# --------------------------------------------------------------------------
def test_stationary_object_stationary_camera_yields_static():
    bbox0 = (280.0, 200.0, 360.0, 280.0)
    frames = _make_motion_sequence(
        h=480, w=640, seed=1, n_frames=6,
        bg_per_frame=(0.0, 0.0),
        obj_per_frame=[bbox0] * 6,
    )
    est = _make_estimator([_ground_region()])
    results = _run_frames(est, frames)

    assert results[0].motion_label == MOTION_LABEL_UNCERTAIN
    for r in results[2:]:
        assert r.motion_label == MOTION_LABEL_STATIC, (
            f"expected STATIC, got {r.motion_label} "
            f"(residual={r.normalized_residual})"
        )
        assert r.valid_observations_in_history >= 2


# --------------------------------------------------------------------------
# 2. Object moving +3, +6, +9, +12 px, stationary camera -> MOVING
# --------------------------------------------------------------------------
def test_object_moving_3_6_9_12_px_stationary_camera():
    bbox0 = (280.0, 200.0, 340.0, 260.0)  # 60x60
    obj_per_frame = [
        (bbox0[0] + 3 * i, bbox0[1], bbox0[2] + 3 * i, bbox0[3])
        for i in range(5)
    ]
    frames = _make_motion_sequence(
        h=480, w=640, seed=2, n_frames=5,
        bg_per_frame=(0.0, 0.0),
        obj_per_frame=obj_per_frame,
    )
    est = _make_estimator(
        [_ground_region()],
        moving_threshold=0.03,
        static_threshold=0.01,
    )
    results = _run_frames(est, frames)

    assert results[-1].motion_label == MOTION_LABEL_MOVING, (
        f"expected MOVING; diag={results[-1].classification_diagnostic}; "
        f"last_gap={results[-1].last_frame_gap}"
    )
    assert results[-1].last_frame_gap == 1


# --------------------------------------------------------------------------
# 3. Stationary object, camera-induced bg shift +3/frame -> STATIC
# --------------------------------------------------------------------------
def test_stationary_object_camera_moving_3_6_9_12_px():
    bbox0 = (280.0, 200.0, 340.0, 260.0)
    cam = (3.0, 0.0)
    obj_per_frame = [
        (
            bbox0[0] + cam[0] * i, bbox0[1] + cam[1] * i,
            bbox0[2] + cam[0] * i, bbox0[3] + cam[1] * i,
        )
        for i in range(5)
    ]
    frames = _make_motion_sequence(
        h=480, w=640, seed=3, n_frames=5,
        bg_per_frame=cam,
        obj_per_frame=obj_per_frame,
    )
    est = _make_estimator([_ground_region()])
    results = _run_frames(est, frames)

    assert results[-1].motion_label == MOTION_LABEL_STATIC, (
        f"expected STATIC; got {results[-1].motion_label}; "
        f"residual={results[-1].normalized_residual}"
    )


# --------------------------------------------------------------------------
# 4. Independently moving object with camera motion -> MOVING
# --------------------------------------------------------------------------
def test_independent_object_with_camera_motion():
    bbox0 = (280.0, 200.0, 340.0, 260.0)
    cam = (3.0, 0.0)
    obj_extra = 3.0
    obj_per_frame = [
        (
            bbox0[0] + cam[0] * i + obj_extra * i, bbox0[1] + cam[1] * i,
            bbox0[2] + cam[0] * i + obj_extra * i, bbox0[3] + cam[1] * i,
        )
        for i in range(5)
    ]
    frames = _make_motion_sequence(
        h=480, w=640, seed=4, n_frames=5,
        bg_per_frame=cam,
        obj_per_frame=obj_per_frame,
    )
    est = _make_estimator(
        [_ground_region()],
        moving_threshold=0.03,
        static_threshold=0.01,
    )
    results = _run_frames(est, frames)

    assert results[-1].motion_label == MOTION_LABEL_MOVING, (
        f"expected MOVING; got {results[-1].motion_label}; "
        f"residual={results[-1].normalized_residual}"
    )


# --------------------------------------------------------------------------
# 5. Approaching vehicle: bbox grows, bottom-centre shifts slowly.
# --------------------------------------------------------------------------
def test_approaching_vehicle_growing_bbox_slow_bottom_centre():
    bc0_x, bc0_y = 320.0, 300.0
    obj_per_frame = []
    for i in range(5):
        size = 40.0 + 15.0 * i
        bc_y = bc0_y + 2.0 * i
        obj_per_frame.append(
            (bc0_x - size / 2.0, bc_y - size,
             bc0_x + size / 2.0, bc_y)
        )
    frames = _make_motion_sequence(
        h=480, w=640, seed=5, n_frames=5,
        bg_per_frame=(0.0, 0.0),
        obj_per_frame=obj_per_frame,
    )
    est = _make_estimator([_ground_region()])
    results = _run_frames(est, frames)
    last = results[-1]

    if last.bbox_width_change is not None:
        assert last.bbox_width_change > 0.0
    if last.bbox_height_change is not None:
        assert last.bbox_height_change > 0.0

    assert last.motion_label in (
        MOTION_LABEL_STATIC, MOTION_LABEL_UNCERTAIN,
    ), f"expected STATIC/UNCERTAIN, got {last.motion_label}"


# --------------------------------------------------------------------------
# 6. Object crossing a reference-polygon boundary -> UNCERTAIN
# --------------------------------------------------------------------------
def test_object_leaving_reference_polygon_is_uncertain():
    region = ReferenceRegionConfig(
        name="road",
        polygon_norm=[(0.30, 0.30), (0.70, 0.30), (0.70, 0.95), (0.30, 0.95)],
        applies_to_ground_contact=True,
    )
    bbox_inside = (280.0, 200.0, 360.0, 240.0)
    bbox_outside = (610.0, 200.0, 690.0, 240.0)
    frames = _make_motion_sequence(
        h=480, w=640, seed=6, n_frames=4,
        bg_per_frame=(0.0, 0.0),
        obj_per_frame=[
            bbox_inside, bbox_inside, bbox_outside, bbox_outside,
        ],
    )
    est = _make_estimator([region])
    results = _run_frames(est, frames)

    last = results[-1]
    assert last.motion_label == MOTION_LABEL_UNCERTAIN
    assert (
        "outside" in last.reason
        or last.reason in (TRACK_REASON_NO_GROUND_REF,)
    )


# --------------------------------------------------------------------------
# 7. Ground-class with only building reference available -> UNCERTAIN
# --------------------------------------------------------------------------
def test_ground_class_with_only_building_reference_is_uncertain():
    building = _building_region()
    bbox = (280.0, 200.0, 360.0, 280.0)
    frames = _make_motion_sequence(
        h=480, w=640, seed=7, n_frames=4,
        bg_per_frame=(0.0, 0.0),
        obj_per_frame=[bbox] * 4,
    )
    est = _make_estimator([building])
    results = _run_frames(est, frames, class_name="car")

    last = results[-1]
    assert last.motion_label == MOTION_LABEL_UNCERTAIN
    assert last.selected_reference == ""
    assert last.reference_valid is False
    assert last.reason == TRACK_REASON_NO_GROUND_REF


# --------------------------------------------------------------------------
# 8. Fix: current-frame bbox occlusion of reference features.
#    Warm-up frame 0 must be skipped — the estimator returns first_frame
#    there and never computes a reference. Frame 1 introduces NEW
#    current-frame occluders; the previous-frame mask must not be shrunk
#    by them, so the reference must remain valid.
# --------------------------------------------------------------------------
def test_current_frame_bbox_occlusion_does_not_break_homography():
    region = _ground_region()
    bbox = (280.0, 200.0, 360.0, 280.0)
    frame = _draw_object(_textured_bg(480, 640, seed=8), bbox)

    track_main = MockTrack(track_id=1, class_name="car", bbox=bbox)

    est = _make_estimator([region])

    # Frame 0: warm-up. Only the main track is present, so the previous-
    # frame mask is not pre-shrunk by any occluder.
    res0 = est.update(frame, [track_main])
    assert res0.first_frame is True
    # Sanity: first_frame is always UNCERTAIN and reference is invalid.
    assert res0.references["road"].valid is False
    assert res0.tracks[1].motion_label == MOTION_LABEL_UNCERTAIN

    # Frame 1: main track plus two new current-frame occluders that
    # cover meaningful portions of the road region. With Fix 1 correct,
    # the previous-frame Shi-Tomasi mask excludes only the previous main
    # bbox — the occluder rectangles are applied via _post_filter_lk,
    # not via the detection mask.
    occluder1 = MockTrack(
        track_id=2, class_name="car",
        bbox=(100.0, 350.0, 180.0, 430.0),
    )
    occluder2 = MockTrack(
        track_id=3, class_name="car",
        bbox=(450.0, 350.0, 530.0, 430.0),
    )
    track_main.frame_index = 1
    occluder1.frame_index = 1
    occluder2.frame_index = 1
    res1 = est.update(frame, [track_main, occluder1, occluder2])

    ref = res1.references["road"]
    assert ref.valid, (
        f"reference invalid after current-frame occluders: {ref.reason} "
        f"(tracked={ref.tracked_count}, inliers={ref.inlier_count}, "
        f"lk_rejected={ref.lk_rejected_count})"
    )
    assert ref.tracked_count >= est.min_features_per_region


# --------------------------------------------------------------------------
# 9. Fix: scene-cut detection must fire on a deterministic huge visual
#    change. Two independently seeded textures differ by only ~16-20 mean
#    absolute difference after blur, which is below the 45 threshold;
#    a textured frame vs a uniform black frame differs by ~128.
# --------------------------------------------------------------------------
def test_scene_cut_detected_and_resets_state():
    est = _make_estimator([_ground_region()], scene_cut_thresh=45.0)
    bbox = (280.0, 200.0, 360.0, 280.0)
    track = MockTrack(track_id=1, class_name="car", bbox=bbox)

    # Textured first frame: mean ~128 after blur.
    frame_a = _textured_bg(480, 640, seed=11)
    res0 = est.update(frame_a, [track])
    assert res0.first_frame is True

    # Uniform black frame: mean 0. Mean absolute difference ~= 128,
    # deterministically above scene_cut_thresh=45.
    frame_b = np.zeros((480, 640), dtype=np.uint8)
    track.frame_index = 1
    res1 = est.update(frame_b, [track])

    assert res1.scene_cut_detected is True
    assert res1.reset_reason == REF_REASON_SCENE_CUT
    assert res1.tracks[1].motion_label == MOTION_LABEL_UNCERTAIN


def test_frame_size_change_resets_state():
    est = _make_estimator([_ground_region()])
    bbox = (100.0, 100.0, 200.0, 200.0)
    track = MockTrack(track_id=1, class_name="car", bbox=bbox)

    res0 = est.update(_textured_bg(480, 640, seed=12), [track])
    assert res0.first_frame is True

    track.frame_index = 1
    res1 = est.update(_textured_bg(360, 480, seed=12), [track])
    assert res1.first_frame is True
    assert res1.reset_reason == "frame_size_changed"


# --------------------------------------------------------------------------
# 10. Fix: invalid ground reference after MOVING -> UNCERTAIN (no scene cut)
# --------------------------------------------------------------------------
def test_invalid_reference_after_moving_returns_uncertain():
    region = _ground_region()
    bbox_prev = (280.0, 200.0, 360.0, 280.0)
    bbox_curr = (310.0, 200.0, 390.0, 280.0)

    obj_per_frame = [
        bbox_prev, bbox_curr, bbox_prev, bbox_curr, bbox_prev, bbox_curr,
    ]
    frames = _make_motion_sequence(
        h=480, w=640, seed=10, n_frames=6,
        bg_per_frame=(0.0, 0.0),
        obj_per_frame=obj_per_frame,
    )

    # Scene-cut detection is disabled for THIS TEST ONLY so the transition
    # to a flat frame is attributable to missing ground features rather
    # than to a reset. Not disabled globally.
    est = _make_estimator([region], scene_cut_thresh=1e6)
    results = _run_frames(est, frames)
    assert results[-1].motion_label == MOTION_LABEL_MOVING, (
        f"setup failed: expected MOVING, got {results[-1].motion_label}; "
        f"diag={results[-1].classification_diagnostic}"
    )

    flat = np.full((480, 640, 3), 128, dtype=np.uint8)
    track_a = MockTrack(
        track_id=1, class_name="car", bbox=bbox_curr, frame_index=6,
    )
    est.update(flat, [track_a])
    track_b = MockTrack(
        track_id=1, class_name="car", bbox=bbox_curr, frame_index=7,
    )
    res_b = est.update(flat, [track_b])

    assert res_b.scene_cut_detected is False
    ref = res_b.references["road"]
    assert ref.valid is False
    assert ref.reason in (
        "too_few_features", "empty_region", "too_few_lk_inliers",
    ), f"expected feature-insufficiency reason, got {ref.reason}"

    track = res_b.tracks[1]
    assert track.motion_label == MOTION_LABEL_UNCERTAIN
    assert track.reason == TRACK_REASON_NO_GROUND_REF
    assert track.reference_valid is False
    assert track.selected_reference == ""


# --------------------------------------------------------------------------
# 11. Fix: invalid-frame reacquisition must not permanently retain a
#     stale MOVING label. Documents the actual transition: with a bounded
#     history deque of length `history_size`, old MOVING residuals age out
#     once `history_size` valid stationary observations have accumulated.
# --------------------------------------------------------------------------
def test_moving_stale_history_does_not_persist_after_reacquisition():
    """
    Scenario
    --------
    Frames  0-5  : textured, object moving +30 px/frame    -> MOVING
    Frame   6    : textured, object STOPS  (residual ~ 0)
    Frames  7-10 : uniform 128 grey         (reference invalid)
    Frame  11    : textured, prev uniform   (reference invalid)
    Frames 12-20 : textured, stationary     (reacquired)

    Only 5 invalid frames (< stale_after_invalid_frames=8), so history
    must be preserved across the gap. Once `history_size=4` valid
    stationary observations have accumulated, the stale MOVING
    residuals must be evicted from the deque and the label must
    transition out of MOVING.

    Scene-cut detection is disabled *for this test only* so the
    textured→uniform→textured transitions do not reset state.
    """
    region = _ground_region()
    step = 30.0
    est = _make_estimator(
        [region],
        scene_cut_thresh=1e6,
    )

    bg = _textured_bg(480, 640, seed=200)
    uniform = np.full((480, 640), 128, dtype=np.uint8)
    bbox0 = (280.0, 200.0, 340.0, 260.0)
    final_bbox = (
        bbox0[0] + step * 5, bbox0[1],
        bbox0[2] + step * 5, bbox0[3],
    )

    frames = []
    # Frames 0-5: textured, moving.
    for i in range(6):
        bbox = (bbox0[0] + step * i, bbox0[1],
                bbox0[2] + step * i, bbox0[3])
        frames.append((_draw_object(bg, bbox), bbox))
    # Frame 6: textured, stationary (bbox frozen).
    frames.append((_draw_object(bg, final_bbox), final_bbox))
    # Frames 7-10: uniform. Reference invalid (prev uniform).
    for _ in range(4):
        frames.append((uniform, final_bbox))
    # Frame 11: textured; prev is uniform → reference still invalid.
    frames.append((_draw_object(bg, final_bbox), final_bbox))
    # Frames 12-20: textured stationary; reference valid, reacquired.
    for _ in range(9):
        frames.append((_draw_object(bg, final_bbox), final_bbox))

    results = _run_frames(est, frames)

    # MOVING established before the invalid run.
    for i in (2, 3, 4, 5):
        assert results[i].motion_label == MOTION_LABEL_MOVING, (
            f"frame {i}: expected MOVING, got {results[i].motion_label}; "
            f"diag={results[i].classification_diagnostic}"
        )

    # Definitely-invalid frames must be UNCERTAIN, not a stale MOVING.
    for i in (8, 9, 10, 11):
        assert results[i].motion_label == MOTION_LABEL_UNCERTAIN, (
            f"frame {i}: expected UNCERTAIN, got {results[i].motion_label}"
        )

    # Stale history must not persist. After `history_size` valid stationary
    # frames the label must settle to STATIC.
    last = results[-1]
    assert last.motion_label == MOTION_LABEL_STATIC, (
        f"expected STATIC after reacquisition, got {last.motion_label}; "
        f"history={last.residual_history}, "
        f"mean={last.mean_normalized_residual}"
    )


# --------------------------------------------------------------------------
# 12. Invalid homography / insufficient features
# --------------------------------------------------------------------------
def test_uniform_region_produces_too_few_features():
    est = _make_estimator([_ground_region()])
    flat = np.full((480, 640, 3), 128, dtype=np.uint8)
    track = MockTrack(
        track_id=1, class_name="car",
        bbox=(280.0, 200.0, 360.0, 280.0),
    )
    res = est.update(flat, [track])
    assert res.first_frame is True
    track.frame_index = 1
    res = est.update(flat, [track])
    ref = res.references["road"]
    assert ref.valid is False
    assert ref.reason in (
        "too_few_features", "empty_region", "too_few_lk_inliers",
    )


# --------------------------------------------------------------------------
# 13. Robustness: bad bbox, unknown class, overhead class
# --------------------------------------------------------------------------
def test_bad_bbox_does_not_crash():
    est = _make_estimator([_ground_region()])
    frame = _textured_bg(480, 640, seed=13)
    bad_track = MockTrack(
        track_id=1, class_name="car", bbox=(0.0, 0.0, 0.0, 0.0)
    )
    res = est.update(frame, [bad_track])
    assert res.tracks[1].motion_label == MOTION_LABEL_UNCERTAIN


def test_unknown_class_produces_uncertain():
    est = _make_estimator([_ground_region()])
    bbox = (280.0, 200.0, 360.0, 280.0)
    frames = _make_motion_sequence(
        h=480, w=640, seed=14, n_frames=3,
        bg_per_frame=(0.0, 0.0),
        obj_per_frame=[bbox] * 3,
    )
    results = _run_frames(est, frames, class_name="traffic_cone")
    assert results[-1].motion_label == MOTION_LABEL_UNCERTAIN
    assert results[-1].reason == TRACK_REASON_CLASS_NOT_CONFIGURED


def test_overhead_class_uses_building_reference():
    building = _building_region()
    est = _make_estimator(
        [building],
        ground_contact_classes=["car"],
        overhead_contact_classes=["drone"],
    )
    bbox = (280.0, 80.0, 340.0, 140.0)
    frames = _make_motion_sequence(
        h=480, w=640, seed=15, n_frames=4,
        bg_per_frame=(0.0, 0.0),
        obj_per_frame=[bbox] * 4,
    )
    results = _run_frames(est, frames, class_name="drone")
    assert results[-1].selected_reference == "facade"
    assert results[-1].reference_valid is True


# --------------------------------------------------------------------------
# 14. reference_disagreement is always None (v2 behavior)
# --------------------------------------------------------------------------
def test_reference_disagreement_is_always_none():
    ground = _ground_region("road")
    building = _building_region("facade")
    est = _make_estimator([ground, building])
    bbox = (280.0, 200.0, 360.0, 280.0)
    frame = _draw_object(_textured_bg(480, 640, seed=16), bbox)
    track = MockTrack(track_id=1, class_name="car", bbox=bbox)
    est.update(frame, [track])
    track.frame_index = 1
    res = est.update(frame, [track])
    assert res.reference_disagreement is None


# --------------------------------------------------------------------------
# 15. Polygon validation (Fix 4)
# --------------------------------------------------------------------------
def test_estimator_rejects_two_point_polygon():
    with pytest.raises(ValueError):
        GroundMotionEstimator(
            reference_regions=[
                ReferenceRegionConfig(
                    name="bad",
                    polygon_norm=[(0.1, 0.1), (0.9, 0.9)],
                )
            ]
        )


def test_estimator_rejects_collinear_polygon():
    with pytest.raises(ValueError):
        GroundMotionEstimator(
            reference_regions=[
                ReferenceRegionConfig(
                    name="line",
                    polygon_norm=[(0.1, 0.1), (0.5, 0.5), (0.9, 0.9)],
                )
            ]
        )


def test_estimator_rejects_duplicate_vertices():
    with pytest.raises(ValueError):
        GroundMotionEstimator(
            reference_regions=[
                ReferenceRegionConfig(
                    name="dup",
                    polygon_norm=[(0.2, 0.2), (0.2, 0.2), (0.8, 0.8)],
                )
            ]
        )


def test_estimator_rejects_out_of_range_polygon():
    with pytest.raises(ValueError):
        GroundMotionEstimator(
            reference_regions=[
                ReferenceRegionConfig(
                    name="out",
                    polygon_norm=[(-0.1, 0.0), (1.1, 0.0), (0.5, 1.0)],
                )
            ]
        )


def test_estimator_accepts_valid_polygon():
    est = GroundMotionEstimator(
        reference_regions=[_ground_region(), _building_region()]
    )
    assert "road" in est._region_by_name
    assert "facade" in est._region_by_name


def test_estimator_rejects_invalid_thresholds():
    with pytest.raises(ValueError):
        GroundMotionEstimator(
            reference_regions=[],
            moving_threshold=0.02,
            static_threshold=0.05,
        )


def test_estimator_rejects_bad_gray_shape():
    est = _make_estimator([_ground_region()])
    frame = _textured_bg(480, 640)
    bad_gray = np.zeros((100, 100), dtype=np.uint8)
    with pytest.raises(ValueError):
        est.update(frame, [], gray=bad_gray)


# --------------------------------------------------------------------------
# 16. Frame-gap invalidation (Fix 5)
# --------------------------------------------------------------------------
def test_large_frame_gap_invalidates_measurement():
    est = _make_estimator(
        [_ground_region()], max_consecutive_frame_gap=2,
    )
    bbox = (280.0, 200.0, 360.0, 280.0)
    frame = _draw_object(_textured_bg(480, 640, seed=17), bbox)

    track = MockTrack(track_id=1, class_name="car", bbox=bbox,
                      frame_index=0)
    est.update(frame, [track])

    track.frame_index = 1
    est.update(frame, [track])

    track.frame_index = 11
    res = est.update(frame, [track])
    r = res.tracks[1]

    assert r.motion_label == MOTION_LABEL_UNCERTAIN
    assert r.reason == TRACK_REASON_FRAME_GAP
    assert r.last_frame_gap == 10
    assert r.history_length == 0


def test_small_frame_gap_is_tolerated():
    est = _make_estimator(
        [_ground_region()], max_consecutive_frame_gap=2,
    )
    bbox = (280.0, 200.0, 360.0, 280.0)
    frame = _draw_object(_textured_bg(480, 640, seed=18), bbox)

    track = MockTrack(track_id=1, class_name="car", bbox=bbox,
                      frame_index=0)
    est.update(frame, [track])

    track.frame_index = 2
    res = est.update(frame, [track])
    r = res.tracks[1]
    assert r.reason != TRACK_REASON_FRAME_GAP