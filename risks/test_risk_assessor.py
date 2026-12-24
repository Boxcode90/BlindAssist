"""
Unit tests for the standalone ``risk_assessor.py`` module.

These tests are self-contained: they do not require YOLO, ByteTrack,
OpenCV, video input, a GPU, or any other pipeline dependency. Every
input is a lightweight ``SimpleNamespace`` mock that reproduces the
attributes ``RiskAssessor.update()`` reads.

Run with:
    pytest test_risk_assessor.py -v

Behaviour verified against the actual ``risk_assessor.py`` implementation:

    * New tracks always start at UNCERTAIN and cannot be promoted on
      their first observation, regardless of ``promote_*_frames``.
    * HIGH is gated on approach evidence plus corroboration.
    * Missing measurements are ``None``, never silently coerced to 0.
    * Hysteresis requires consecutive observations; gaps, invalid
      bboxes, and UNCERTAIN observations all reset pending counters.
    * Growth history is cleared after a gap > max_frame_gap_for_growth,
      and a fresh GroundMotion measurement after such a gap is not
      blended with the stale EMA.
"""

import math
from types import SimpleNamespace

import pytest

from risks.risk_assessor import (
    RISK_HIGH, RISK_LOW, RISK_MEDIUM, RISK_UNCERTAIN, RiskAssessor
)


# --------------------------------------------------------------------------- #
# Mock builders
# --------------------------------------------------------------------------- #
def make_person(track_id, bbox, class_name="person", confidence=0.9):
    return SimpleNamespace(
        track_id=track_id,
        bbox=bbox,
        class_name=class_name,
        confidence=confidence,
    )


def make_ground(
    track_id,
    width_change=None,
    height_change=None,
    norm_res=None,
    reference_valid=True,
):
    return SimpleNamespace(
        track_id=track_id,
        reference_valid=reference_valid,
        bbox_width_change=width_change,
        bbox_height_change=height_change,
        normalized_residual=norm_res,
    )


def make_ped(track_id, disp=None, fp_x=None, fp_y=None, valid=True):
    return SimpleNamespace(
        track_id=track_id,
        measurement_valid=valid,
        displacement_magnitude=disp,
        footpoint_x=fp_x,
        footpoint_y=fp_y,
    )


def make_mc(label):
    return SimpleNamespace(label=label)


def ground_result(tracks):
    return SimpleNamespace(tracks=tracks)


# --------------------------------------------------------------------------- #
# 1. Initialisation and basic behaviour
# --------------------------------------------------------------------------- #
def test_new_track_starts_uncertain():
    ra = RiskAssessor()
    obj = make_person(1, (300, 200, 400, 400))
    result = ra.update(
        [obj], frame_index=0, timestamp=0.0,
        image_width=640, image_height=480,
    )
    assert result[1].risk_level == RISK_UNCERTAIN


def test_first_observation_never_promotes_even_with_threshold_1():
    """The is_first_observation gate blocks promotion on frame 1."""
    ra = RiskAssessor(
        promote_to_medium_frames=1,
        promote_to_high_frames=1,
    )
    obj = make_person(1, (300, 300, 400, 400))
    ground = make_ground(
        1, width_change=0.10, height_change=0.10, norm_res=0.30,
    )
    ped = make_ped(1, disp=15.0, fp_x=350, fp_y=400)

    r0 = ra.update(
        [obj], 0, 0.0, 640, 480,
        ground_motion_result=ground_result({1: ground}),
        pedestrian_motion_results={1: ped},
    )
    # Despite thresholds=1 and HIGH-producing evidence, frame 1 is UNCERTAIN.
    assert r0[1].risk_level == RISK_UNCERTAIN, (
        "First observation must never promote, regardless of config"
    )

    # On the second observation (still HIGH raw), promotion may occur.
    r1 = ra.update(
        [obj], 1, 0.033, 640, 480,
        ground_motion_result=ground_result({1: ground}),
        pedestrian_motion_results={1: ped},
    )
    assert r1[1].risk_level == RISK_HIGH


def test_invalid_bbox_returns_uncertain():
    ra = RiskAssessor()
    for bad_bbox in [
        (float("nan"), 100, 200, 300),
        (float("inf"), 100, 200, 300),
        (200, 100, 100, 300),   # x2 <= x1
        (100, 300, 200, 100),   # y2 <= y1
    ]:
        obj = make_person(1, bad_bbox)
        r = ra.update([obj], 0, 0.0, 640, 480)
        assert r[1].risk_level == RISK_UNCERTAIN, (
            f"Invalid bbox {bad_bbox} produced non-UNCERTAIN level"
        )
        assert r[1].bbox_valid is False


def test_multiple_tracks_have_independent_state():
    ra = RiskAssessor()
    obj1 = make_person(1, (300, 300, 400, 400))
    obj2 = make_person(2, (300, 300, 400, 400))
    ground = make_ground(
        1, width_change=0.10, height_change=0.10, norm_res=0.20,
    )
    ped = make_ped(1, disp=15.0, fp_x=350, fp_y=400)

    # Frame 0: both tracks, no HIGH evidence yet.
    r0 = ra.update([obj1, obj2], 0, 0.0, 640, 480)
    assert r0[1].risk_level == RISK_UNCERTAIN
    assert r0[2].risk_level == RISK_UNCERTAIN

    # Frames 1-3: only track 1 with strong HIGH evidence.
    r = None
    for i in (1, 2, 3):
        r = ra.update(
            [obj1], i, i * 0.033, 640, 480,
            ground_motion_result=ground_result({1: ground}),
            pedestrian_motion_results={1: ped},
        )
    assert r[1].risk_level == RISK_HIGH
    assert 2 not in r  # track 2 not present

    # Frame 4: both tracks back. Track 2 must not inherit track 1's HIGH.
    r4 = ra.update([obj1, obj2], 4, 0.132, 640, 480)
    assert r4[1].risk_level == RISK_HIGH   # confirmed, demotion pending
    assert r4[2].risk_level == RISK_UNCERTAIN  # fresh after gap


# --------------------------------------------------------------------------- #
# 2. Risk-level behaviour
# --------------------------------------------------------------------------- #
def test_sustained_approach_promotes_to_high():
    """3 consecutive HIGH-producing frames promote with defaults."""
    ra = RiskAssessor()  # promote_to_high_frames=3
    obj = make_person(1, (300, 300, 400, 400))
    ground = make_ground(
        1, width_change=0.10, height_change=0.10, norm_res=0.20,
    )
    ped = make_ped(1, disp=15.0, fp_x=350, fp_y=400)

    levels = []
    for i in range(3):
        r = ra.update(
            [obj], i, i * 0.033, 640, 480,
            ground_motion_result=ground_result({1: ground}),
            pedestrian_motion_results={1: ped},
        )
        levels.append(r[1].risk_level)

    assert levels[0] == RISK_UNCERTAIN, "Frame 0 must be UNCERTAIN"
    assert levels[1] == RISK_UNCERTAIN, (
        "Frame 1 should not promote yet (needs 3 consecutive HIGH)"
    )
    assert levels[2] == RISK_HIGH, (
        "Frame 2 should promote (3rd consecutive HIGH)"
    )


def test_strong_approach_without_corroboration_capped_at_medium():
    ra = RiskAssessor()
    # Small bbox → proximity < high_proximity_gate.
    # No motion evidence → has_motion False.
    obj = make_person(1, (300, 300, 400, 400))
    ground = make_ground(1, width_change=0.10, height_change=0.10)

    results = []
    for i in range(5):
        r = ra.update(
            [obj], i, i * 0.033, 640, 480,
            ground_motion_result=ground_result({1: ground}),
        )
        results.append(r[1].risk_level)

    # Strong approach (1.0) alone must be MEDIUM, not HIGH.
    assert results[-1] == RISK_MEDIUM
    assert RISK_HIGH not in results


def test_pedestrian_motion_alone_not_high():
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    ped = make_ped(1, disp=20.0, fp_x=350, fp_y=400)
    # No GroundMotion, no bbox change → approach via fallback is 0.

    for i in range(6):
        r = ra.update(
            [obj], i, i * 0.033, 640, 480,
            pedestrian_motion_results={1: ped},
        )
        assert r[1].risk_level != RISK_HIGH, (
            f"Pedestrian motion alone produced HIGH at frame {i}"
        )


def test_ground_motion_alone_not_high():
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    ground = make_ground(1, norm_res=0.30)  # no bbox change

    for i in range(6):
        r = ra.update(
            [obj], i, i * 0.033, 640, 480,
            ground_motion_result=ground_result({1: ground}),
        )
        assert r[1].risk_level != RISK_HIGH, (
            f"Ground motion residual alone produced HIGH at frame {i}"
        )


def test_large_stationary_bbox_not_high():
    ra = RiskAssessor()
    # Huge bbox, no motion, no approach.
    obj = make_person(1, (100, 100, 540, 460))
    for i in range(5):
        r = ra.update([obj], i, i * 0.033, 640, 480)
        assert r[1].risk_level != RISK_HIGH, (
            f"Large stationary bbox produced HIGH at frame {i}"
        )


def test_receding_bbox_produces_zero_approach_not_none():
    ra = RiskAssessor()
    obj0 = make_person(1, (300, 200, 500, 500))  # diag = 360.6
    ra.update([obj0], 0, 0.0, 640, 480)

    obj1 = make_person(1, (300, 300, 400, 400))  # diag = 141.4
    r1 = ra.update([obj1], 1, 0.033, 640, 480)

    assert r1[1].approach_score == 0.0, (
        "Receding bbox must yield 0.0 approach, not None"
    )
    assert r1[1].approach_score is not None


def test_insufficient_measurements_produce_uncertain():
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    r = ra.update([obj], 0, 0.0, 640, 480)
    # Frame 0: no prev bbox, no GroundMotion, no ped.
    # Only proximity is available → active_count == 1 < min_features_for_level.
    assert r[1].active_feature_count == 1
    assert r[1].risk_level == RISK_UNCERTAIN


# --------------------------------------------------------------------------- #
# 3. Hysteresis
# --------------------------------------------------------------------------- #
def _high_evidence():
    ground = make_ground(
        1, width_change=0.10, height_change=0.10, norm_res=0.20,
    )
    ped = make_ped(1, disp=15.0, fp_x=350, fp_y=400)
    return ground, ped


def test_promotion_requires_consecutive_observations():
    ra = RiskAssessor(promote_to_high_frames=3)
    obj = make_person(1, (300, 300, 400, 400))
    ground, ped = _high_evidence()

    levels = []
    for i in range(3):
        r = ra.update(
            [obj], i, i * 0.033, 640, 480,
            ground_motion_result=ground_result({1: ground}),
            pedestrian_motion_results={1: ped},
        )
        levels.append(r[1].risk_level)

    assert levels[:2] == [RISK_UNCERTAIN, RISK_UNCERTAIN]
    assert levels[2] == RISK_HIGH


def test_uncertain_observation_resets_pending_promotion():
    """An observation whose raw level is UNCERTAIN resets the streak.

    `min_features_for_level` is raised to 3 so that consecutive frames
    carrying only approach+proximity (2 features, no GroundMotion, no
    ped) genuinely produce raw=UNCERTAIN and exercise the reset branch.
    """
    ra = RiskAssessor(
        min_features_for_level=3,
        promote_to_high_frames=2,
        promote_to_medium_frames=2,
    )
    obj = make_person(1, (200, 100, 400, 400))  # large bbox → proximity
    ground = make_ground(
        1, width_change=0.10, height_change=0.10, norm_res=0.30,
    )

    # Frame 0: proximity only → active_count=1 < 3 → UNCERTAIN.
    r0 = ra.update([obj], 0, 0.0, 640, 480)
    assert r0[1].risk_level == RISK_UNCERTAIN
    assert r0[1].active_feature_count == 1

    # Frame 1: approach + proximity + ground → 3 features, raw=HIGH.
    r1 = ra.update(
        [obj], 1, 0.033, 640, 480,
        ground_motion_result=ground_result({1: ground}),
    )
    assert r1[1].risk_level == RISK_UNCERTAIN  # only up_counter=1
    assert r1[1].active_feature_count == 3

    # Frame 2: no ground → active_count=2 < 3 → raw=UNCERTAIN (resets).
    r2 = ra.update([obj], 2, 0.066, 640, 480)
    assert r2[1].risk_level == RISK_UNCERTAIN
    assert r2[1].active_feature_count == 2

    # Frame 3: ground back → raw=HIGH. If reset failed, up_counter would
    # be 2 here and promote. With reset, up_counter=1.
    r3 = ra.update(
        [obj], 3, 0.099, 640, 480,
        ground_motion_result=ground_result({1: ground}),
    )
    assert r3[1].risk_level == RISK_UNCERTAIN, (
        "UNCERTAIN observation failed to reset pending promotion"
    )

    # Frame 4: second HIGH raw → promote.
    r4 = ra.update(
        [obj], 4, 0.132, 640, 480,
        ground_motion_result=ground_result({1: ground}),
    )
    assert r4[1].risk_level == RISK_HIGH


def test_changing_target_severity_resets_streak():
    """MEDIUM→HIGH target change resets the promotion counter."""
    ra = RiskAssessor(
        promote_to_medium_frames=2,
        promote_to_high_frames=3,
    )
    # Small bbox → proximity < high_proximity_gate; no foot_y (no ped).
    obj = make_person(1, (300, 300, 400, 400))
    ground = make_ground(
        1, width_change=0.015, height_change=0.015,  # approach ≈ 0.5
    )
    ped = make_ped(1, disp=10.0, fp_x=350, fp_y=400)

    # Frame 0: raw=MEDIUM (approach 0.5, no motion, no strong prox).
    r0 = ra.update(
        [obj], 0, 0.0, 640, 480,
        ground_motion_result=ground_result({1: ground}),
    )
    assert r0[1].risk_level == RISK_UNCERTAIN  # is_first

    # Frames 1..3: HIGH raw (ped adds has_motion).
    r1 = ra.update(
        [obj], 1, 0.033, 640, 480,
        ground_motion_result=ground_result({1: ground}),
        pedestrian_motion_results={1: ped},
    )
    assert r1[1].risk_level == RISK_UNCERTAIN  # up_counter=1 for HIGH

    r2 = ra.update(
        [obj], 2, 0.066, 640, 480,
        ground_motion_result=ground_result({1: ground}),
        pedestrian_motion_results={1: ped},
    )
    # If target change did NOT reset: up_counter=3 → promote at frame 2.
    # If it DID reset: up_counter=2 → no promote yet.
    assert r2[1].risk_level != RISK_HIGH, (
        "Target severity change failed to reset promotion counter"
    )

    r3 = ra.update(
        [obj], 3, 0.099, 640, 480,
        ground_motion_result=ground_result({1: ground}),
        pedestrian_motion_results={1: ped},
    )
    assert r3[1].risk_level == RISK_HIGH


def test_demotion_follows_configured_thresholds():
    ra = RiskAssessor(demote_from_high_frames=2)
    obj = make_person(1, (300, 300, 400, 400))
    ground_strong = make_ground(
        1, width_change=0.10, height_change=0.10, norm_res=0.20,
    )
    ground_weak = make_ground(1, width_change=0.10, height_change=0.10)
    ped = make_ped(1, disp=15.0, fp_x=350, fp_y=400)

    # Promote to HIGH (3 frames).
    for i in range(3):
        r = ra.update(
            [obj], i, i * 0.033, 640, 480,
            ground_motion_result=ground_result({1: ground_strong}),
            pedestrian_motion_results={1: ped},
        )
    assert r[1].risk_level == RISK_HIGH

    # Frame 3: motion evidence removed → raw=MEDIUM, demotion_counter=1.
    r3 = ra.update(
        [obj], 3, 0.099, 640, 480,
        ground_motion_result=ground_result({1: ground_weak}),
    )
    assert r3[1].risk_level == RISK_HIGH, (
        "Demotion fired after only 1 consecutive lower-severity frame"
    )

    # Frame 4: still MEDIUM → demote after 2 consecutive.
    r4 = ra.update(
        [obj], 4, 0.132, 640, 480,
        ground_motion_result=ground_result({1: ground_weak}),
    )
    assert r4[1].risk_level == RISK_MEDIUM


def test_missing_frame_gap_resets_pending_promotion():
    ra = RiskAssessor()  # promote_to_high=3
    obj = make_person(1, (300, 300, 400, 400))
    ground, ped = _high_evidence()

    # Frames 0, 1: HIGH raw, up_counter=1, 2.
    for i in (0, 1):
        ra.update(
            [obj], i, i * 0.033, 640, 480,
            ground_motion_result=ground_result({1: ground}),
            pedestrian_motion_results={1: ped},
        )

    # Frame 2: track absent → gap next time.
    ra.update([], 2, 0.066, 640, 480)

    # Frame 3: gap detected → counters reset → up_counter=1.
    r3 = ra.update(
        [obj], 3, 0.099, 640, 480,
        ground_motion_result=ground_result({1: ground}),
        pedestrian_motion_results={1: ped},
    )
    assert r3[1].risk_level == RISK_UNCERTAIN, (
        "Missing-frame gap failed to reset promotion counter"
    )

    r4 = ra.update(
        [obj], 4, 0.132, 640, 480,
        ground_motion_result=ground_result({1: ground}),
        pedestrian_motion_results={1: ped},
    )
    assert r4[1].risk_level == RISK_UNCERTAIN  # up_counter=2

    r5 = ra.update(
        [obj], 5, 0.165, 640, 480,
        ground_motion_result=ground_result({1: ground}),
        pedestrian_motion_results={1: ped},
    )
    assert r5[1].risk_level == RISK_HIGH  # up_counter=3 → promote


def test_invalid_bbox_resets_pending_counters():
    ra = RiskAssessor()
    obj_valid = make_person(1, (300, 300, 400, 400))
    obj_invalid = make_person(1, (float("nan"), 300, 400, 400))
    ground, ped = _high_evidence()

    # Frames 0, 1: HIGH raw, up_counter=1, 2.
    for i in (0, 1):
        ra.update(
            [obj_valid], i, i * 0.033, 640, 480,
            ground_motion_result=ground_result({1: ground}),
            pedestrian_motion_results={1: ped},
        )

    # Frame 2: invalid bbox → early return with UNCERTAIN, resets counters.
    r2 = ra.update([obj_invalid], 2, 0.066, 640, 480)
    assert r2[1].risk_level == RISK_UNCERTAIN

    # Frame 3: valid bbox, HIGH raw. If reset worked, up_counter=1.
    r3 = ra.update(
        [obj_valid], 3, 0.099, 640, 480,
        ground_motion_result=ground_result({1: ground}),
        pedestrian_motion_results={1: ped},
    )
    assert r3[1].risk_level != RISK_HIGH, (
        "Invalid bbox failed to reset pending promotion counter"
    )


def test_confirmed_level_survives_missing_frame_gap():
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    ground, ped = _high_evidence()

    # Promote to HIGH over 3 frames.
    for i in range(3):
        r = ra.update(
            [obj], i, i * 0.033, 640, 480,
            ground_motion_result=ground_result({1: ground}),
            pedestrian_motion_results={1: ped},
        )
    assert r[1].risk_level == RISK_HIGH

    # Skip 1 frame.
    ra.update([], 3, 0.099, 640, 480)

    # Frame 4: back with HIGH evidence. Confirmed level stays HIGH;
    # only pending counters are reset by the gap.
    r4 = ra.update(
        [obj], 4, 0.132, 640, 480,
        ground_motion_result=ground_result({1: ground}),
        pedestrian_motion_results={1: ped},
    )
    assert r4[1].risk_level == RISK_HIGH, (
        "Confirmed risk level was erased by a missing-frame gap"
    )


# --------------------------------------------------------------------------- #
# 4. Bounding-box growth history
# --------------------------------------------------------------------------- #
def test_growth_calculated_between_consecutive_observations():
    ra = RiskAssessor()
    obj0 = make_person(1, (300, 300, 400, 400))  # side 100, diag 141.42
    ra.update([obj0], 0, 0.0, 640, 480)

    obj1 = make_person(1, (300, 300, 420, 420))  # side 120, diag 169.71
    r1 = ra.update([obj1], 1, 0.033, 640, 480)

    # ratio = 169.71 / 141.42 = 1.20, gap=1, per_frame = 0.20.
    # approach = min(1, 0.20/0.03) = 1.0.
    assert r1[1].approach_score == 1.0


def test_growth_across_permitted_gap_normalized_per_frame():
    ra = RiskAssessor()  # max_frame_gap_for_growth=3
    obj0 = make_person(1, (300, 300, 400, 400))  # diag 141.42
    ra.update([obj0], 0, 0.0, 640, 480)

    # Skip frame 1 (gap remains <= 3).
    ra.update([], 1, 0.033, 640, 480)

    # Frame 2: bbox diag grows by ratio 1.0201 over 2 frames.
    # side * sqrt(2) is diag → side = 100 * 1.0201 = 102.01.
    obj2 = make_person(1, (300, 300, 402.01, 402.01))
    r2 = ra.update([obj2], 2, 0.066, 640, 480)

    # Normalized per-frame growth = 1.0201^(1/2) - 1 ≈ 0.01.
    # approach = 0.01 / 0.03 ≈ 0.333.
    # If not normalized per-frame: 0.0201/0.03 ≈ 0.67.
    assert 0.28 < r2[1].approach_score < 0.38, (
        "Growth across a 2-frame gap is not normalized per frame"
    )


def test_growth_history_cleared_after_gap_exceeding_max():
    ra = RiskAssessor()  # max_frame_gap_for_growth=3
    obj = make_person(1, (300, 300, 400, 400))
    ground = make_ground(1, width_change=0.10, height_change=0.10)

    # Frame 0: EMA set via GroundMotion.
    ra.update(
        [obj], 0, 0.0, 640, 480,
        ground_motion_result=ground_result({1: ground}),
    )

    # Skip 4 frames → gap=5 > max_frame_gap_for_growth.
    for i in (1, 2, 3, 4):
        ra.update([], i, i * 0.033, 640, 480)

    # Frame 5: same obj, NO GroundMotion. EMA must have been cleared
    # and fallback skipped (gap > 3), so approach is None.
    r5 = ra.update([obj], 5, 0.165, 640, 480)
    assert r5[1].approach_score is None, (
        "Growth EMA survived a gap > max_frame_gap_for_growth"
    )
    assert r5[1].active_feature_count == 1


def test_fresh_growth_not_blended_with_stale_ema_after_long_gap():
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    ground_old = make_ground(1, width_change=0.10, height_change=0.10)
    ground_new = make_ground(1, width_change=0.02, height_change=0.02)

    # Frame 0: EMA ← 0.10.
    ra.update(
        [obj], 0, 0.0, 640, 480,
        ground_motion_result=ground_result({1: ground_old}),
    )

    # Skip 4 frames → gap=5 > max_frame_gap_for_growth.
    for i in (1, 2, 3, 4):
        ra.update([], i, i * 0.033, 640, 480)

    # Frame 5: GroundMotion gives 0.02. EMA must have been cleared
    # BEFORE this measurement is applied, so growth_ema == 0.02.
    # approach = 0.02 / 0.03 ≈ 0.667.
    # If stale EMA (0.10) was blended: growth_ema = 0.068 → approach=1.0.
    r5 = ra.update(
        [obj], 5, 0.165, 640, 480,
        ground_motion_result=ground_result({1: ground_new}),
    )
    assert 0.55 < r5[1].approach_score < 0.80, (
        "Fresh GroundMotion after a long gap was blended with stale EMA"
    )


def test_invalid_bbox_clears_growth_history():
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    bad_obj = make_person(1, (float("nan"), 300, 400, 400))
    ground = make_ground(1, width_change=0.10, height_change=0.10)

    ra.update(
        [obj], 0, 0.0, 640, 480,
        ground_motion_result=ground_result({1: ground}),
    )

    # Invalid bbox clears growth_ema AND prev_bbox_diag_px.
    ra.update([bad_obj], 1, 0.033, 640, 480)

    # Frame 2: valid bbox, no GroundMotion. prev_bbox_diag was cleared,
    # so the fallback cannot compute growth. approach must be None.
    r2 = ra.update([obj], 2, 0.066, 640, 480)
    assert r2[1].approach_score is None, (
        "Invalid bbox did not clear growth history"
    )


# --------------------------------------------------------------------------- #
# 5. Input robustness
# --------------------------------------------------------------------------- #
def test_missing_motion_classifications_handled():
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    r = ra.update(
        [obj], 0, 0.0, 640, 480,
        motion_classifications=None,
    )
    assert r[1].risk_level == RISK_UNCERTAIN
    assert r[1].motion_classification_valid is False


def test_missing_ground_motion_handled():
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    r = ra.update(
        [obj], 0, 0.0, 640, 480,
        ground_motion_result=None,
    )
    assert r[1].ground_motion_valid is False


def test_missing_pedestrian_motion_handled():
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    r = ra.update(
        [obj], 0, 0.0, 640, 480,
        pedestrian_motion_results=None,
    )
    assert r[1].pedestrian_motion_valid is False


@pytest.mark.parametrize("bad_bbox", [
    (float("nan"), 100, 200, 300),
    (float("inf"), 100, 200, 300),
    (float("-inf"), 100, 200, 300),
    (100, float("nan"), 200, 300),
    (100, 100, float("nan"), 300),
    (100, 100, 200, float("nan")),
])
def test_nan_and_inf_bbox_rejected(bad_bbox):
    ra = RiskAssessor()
    obj = make_person(1, bad_bbox)
    r = ra.update([obj], 0, 0.0, 640, 480)
    assert r[1].risk_level == RISK_UNCERTAIN
    assert r[1].bbox_valid is False


@pytest.mark.parametrize("malformed_bbox", [
    (100, 100),               # too short
    (100, 100, 200, 300, 400),  # too long
    (200, 100, 100, 300),     # x2 <= x1
    (100, 300, 200, 100),     # y2 <= y1
    (100, 100, 100, 300),     # zero width
    (100, 100, 200, 100),     # zero height
    ("not", "a", "bbox", "!"),  # non-numeric
])
def test_malformed_bbox_rejected(malformed_bbox):
    ra = RiskAssessor()
    obj = make_person(1, malformed_bbox)
    r = ra.update([obj], 0, 0.0, 640, 480)
    assert r[1].risk_level == RISK_UNCERTAIN
    assert r[1].bbox_valid is False


def test_missing_measurements_are_not_treated_as_zero():
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    r = ra.update([obj], 0, 0.0, 640, 480)

    # No GroundMotion, no ped, no prev bbox:
    # approach, ped_motion, ground are all truly missing → None.
    assert r[1].approach_score is None
    assert r[1].pedestrian_motion_score is None
    assert r[1].ground_motion_score is None

    # Proximity IS available (bbox is valid).
    assert r[1].proximity_score is not None

    # Only one feature contributed → UNCERTAIN, not LOW.
    assert r[1].active_feature_count == 1
    assert r[1].risk_level == RISK_UNCERTAIN


def test_negative_normalized_residual_uses_absolute_value():
    """GroundMotion may report negative residuals; score uses |norm_res|."""
    ra = RiskAssessor()
    obj = make_person(1, (300, 300, 400, 400))
    ground = make_ground(1, norm_res=-0.30)

    r = ra.update(
        [obj], 0, 0.0, 640, 480,
        ground_motion_result=ground_result({1: ground}),
    )
    # -0.30 → |−0.30| = 0.30. score = min(1, 0.30/0.10) = 1.0.
    assert r[1].ground_motion_score == 1.0