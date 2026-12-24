"""
Focused tests for MotionPredictor and the Step 1 position diagnostic.
"""

import math
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
_TOOLS = _BACKEND / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from predict_motion import (  # noqa: E402
    MotionPredictor,
    PREDICTION_MOVING,
    PREDICTION_STATIC,
    PREDICTION_UNCERTAIN,
    _PositionCueState,
    _compute_position_diagnostic,
    _evict_position_states,
)


def _make_motion_result(track_id, frame_index, compensated_speed, valid=True):
    from motion.object_motion import ObjectMotionResult
    dx = float(compensated_speed)
    return ObjectMotionResult(
        track_id=int(track_id),
        class_name="chair",
        frame_index=int(frame_index),
        timestamp=frame_index / 30.0,
        previous_centroid=(0.0, 0.0),
        current_centroid=(dx, 0.0),
        observed_dx=dx, observed_dy=0.0, observed_speed=abs(dx),
        camera_dx=0.0 if valid else None,
        camera_dy=0.0 if valid else None,
        compensated_dx=dx if valid else None,
        compensated_dy=0.0 if valid else None,
        compensated_speed=abs(dx) if valid else None,
        camera_compensation_valid=bool(valid),
    )


def _make_motion_result_xy(
    track_id, frame_index,
    prev_cx, prev_cy, curr_cx, curr_cy,
    comp_dx, comp_dy, valid=True,
):
    from motion.object_motion import ObjectMotionResult
    return ObjectMotionResult(
        track_id=int(track_id),
        class_name="chair",
        frame_index=int(frame_index),
        timestamp=frame_index / 30.0,
        previous_centroid=(float(prev_cx), float(prev_cy)),
        current_centroid=(float(curr_cx), float(curr_cy)),
        observed_dx=curr_cx - prev_cx,
        observed_dy=curr_cy - prev_cy,
        observed_speed=math.hypot(curr_cx - prev_cx, curr_cy - prev_cy),
        camera_dx=0.0 if valid else None,
        camera_dy=0.0 if valid else None,
        compensated_dx=float(comp_dx) if valid else None,
        compensated_dy=float(comp_dy) if valid else None,
        compensated_speed=math.hypot(comp_dx, comp_dy) if valid else None,
        camera_compensation_valid=bool(valid),
    )


def _make_motion_result_with_anchor(
    track_id, frame_index,
    prev_cx, prev_cy, curr_cx, curr_cy,
    comp_dx, comp_dy, valid=True,
):
    from motion.object_motion import ObjectMotionResult
    return ObjectMotionResult(
        track_id=int(track_id),
        class_name="chair",
        frame_index=int(frame_index),
        timestamp=frame_index / 30.0,
        previous_centroid=(prev_cx, prev_cy),
        current_centroid=(float(curr_cx), float(curr_cy)),
        observed_dx=0.0, observed_dy=0.0, observed_speed=0.0,
        camera_dx=0.0 if valid else None,
        camera_dy=0.0 if valid else None,
        compensated_dx=float(comp_dx) if valid else None,
        compensated_dy=float(comp_dy) if valid else None,
        compensated_speed=math.hypot(comp_dx, comp_dy) if valid else None,
        camera_compensation_valid=bool(valid),
    )


# =========================================================================== #
# Predictor tests (unchanged)
# =========================================================================== #
def test_first_observation_is_uncertain():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    pred, reason, c = p.update(1, 0, True, None, False)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "first_observation"
    assert c == 0


def test_unknown_track_id_returns_none():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    assert p.get_state(999) is None


def test_below_threshold_confirms_static():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 1.0, False)
    p.update(1, 2, True, 1.0, False)
    p.update(1, 3, True, 1.0, True)
    p.update(1, 4, True, 1.0, True)
    pred, reason, c = p.update(1, 5, True, 1.0, True)
    assert pred == PREDICTION_STATIC
    assert reason == "confirmed_static"
    assert c == 3


def test_above_threshold_confirms_moving():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    pred, reason, c = p.update(1, 3, True, 5.0, True)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "confirming_moving"
    assert c == 1
    p.update(1, 4, True, 5.0, True)
    pred, reason, c = p.update(1, 5, True, 5.0, True)
    assert pred == PREDICTION_MOVING
    assert reason == "confirmed_moving"
    assert c == 3


def test_threshold_boundary_is_inclusive():
    p = MotionPredictor(threshold=3.0, min_consecutive=1)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 3.0, False)
    pred, _, _ = p.update(1, 2, True, 3.0, True)
    assert pred == PREDICTION_MOVING


def test_hysteresis_holds_moving():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    p.update(1, 3, True, 5.0, True)
    p.update(1, 4, True, 5.0, True)
    p.update(1, 5, True, 5.0, True)
    pred, reason, _ = p.update(1, 6, True, 1.0, True)
    assert pred == PREDICTION_MOVING
    assert reason == "confirming_static"
    pred, _, _ = p.update(1, 7, True, 1.0, True)
    assert pred == PREDICTION_MOVING
    pred, reason, _ = p.update(1, 8, True, 1.0, True)
    assert pred == PREDICTION_STATIC
    assert reason == "confirmed_static"


def test_hysteresis_holds_static():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 1.0, False)
    p.update(1, 2, True, 1.0, False)
    p.update(1, 3, True, 1.0, True)
    p.update(1, 4, True, 1.0, True)
    p.update(1, 5, True, 1.0, True)
    pred, reason, _ = p.update(1, 6, True, 5.0, True)
    assert pred == PREDICTION_STATIC
    assert reason == "confirming_moving"
    pred, _, _ = p.update(1, 7, True, 5.0, True)
    assert pred == PREDICTION_STATIC
    pred, reason, _ = p.update(1, 8, True, 5.0, True)
    assert pred == PREDICTION_MOVING
    assert reason == "confirmed_moving"


def test_camera_invalid_is_uncertain():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    p.update(1, 3, True, 5.0, True)
    p.update(1, 4, True, 5.0, True)
    p.update(1, 5, True, 5.0, True)
    pred, reason, _ = p.update(1, 6, False, None, False)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "camera_invalid"


def test_missing_measurement_is_uncertain():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    p.update(1, 3, True, 5.0, True)
    p.update(1, 4, True, None, False)
    pred, reason, _ = p.update(1, 5, True, None, False)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "no_motion_measurement"


def test_insufficient_history_is_uncertain():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    pred, reason, _ = p.update(1, 1, True, 5.0, False)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "insufficient_history"


def test_nan_filtered_speed_is_treated_as_missing():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    pred, reason, _ = p.update(1, 3, True, float("nan"), True)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "no_motion_measurement"


def test_above_threshold_then_camera_invalid_then_above_threshold():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    pred, reason, c = p.update(1, 3, True, 5.0, True)
    assert reason == "confirming_moving" and c == 1
    pred, reason, c = p.update(1, 4, True, 5.0, True)
    assert reason == "confirming_moving" and c == 2

    pred, reason, c = p.update(1, 5, False, None, False)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "camera_invalid"
    assert c == 0
    st = p.get_state(1)
    assert st.moving_streak == 0
    assert st.static_streak == 0

    pred, reason, c = p.update(1, 6, True, 5.0, True)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "confirming_moving"
    assert c == 1
    assert p.get_state(1).moving_streak == 1

    p.update(1, 7, True, 5.0, True)
    pred, reason, c = p.update(1, 8, True, 5.0, True)
    assert pred == PREDICTION_MOVING
    assert reason == "confirmed_moving"
    assert c == 3


def test_above_threshold_then_missing_then_above_threshold():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    p.update(1, 3, True, 5.0, True)
    p.update(1, 4, True, 5.0, True)

    pred, reason, c = p.update(1, 5, True, None, False)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "no_motion_measurement"
    assert p.get_state(1).moving_streak == 0

    pred, reason, c = p.update(1, 6, True, 5.0, True)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "confirming_moving"
    assert c == 1


def test_insufficient_history_resets_streaks():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, True)
    p.update(1, 2, True, 5.0, True)
    pred, reason, _ = p.update(1, 3, True, 5.0, False)
    assert reason == "insufficient_history"
    assert p.get_state(1).moving_streak == 0
    assert p.get_state(1).static_streak == 0


def test_moving_becomes_uncertain_on_camera_invalid():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    p.update(1, 3, True, 5.0, True)
    p.update(1, 4, True, 5.0, True)
    pred, _, _ = p.update(1, 5, True, 5.0, True)
    assert pred == PREDICTION_MOVING
    assert p.get_state(1).current_prediction == PREDICTION_MOVING

    pred, reason, _ = p.update(1, 6, False, None, False)
    assert pred == PREDICTION_UNCERTAIN
    assert reason == "camera_invalid"
    assert p.get_state(1).current_prediction == PREDICTION_UNCERTAIN


def test_track_gap_resets_streaks():
    p = MotionPredictor(
        threshold=3.0, min_consecutive=3, post_gap_warmup=2,
    )
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    p.update(1, 3, True, 5.0, True)
    p.update(1, 4, True, 5.0, True)
    pred, _, _ = p.update(1, 5, True, 5.0, True)
    assert pred == PREDICTION_MOVING

    pred_val, reason, c = p.update(1, 10, True, None, False)
    assert pred_val == PREDICTION_UNCERTAIN
    assert reason == "track_gap"
    assert c == 0

    pred_val, reason, _ = p.update(1, 11, True, 5.0, True)
    assert pred_val == PREDICTION_UNCERTAIN
    assert reason == "post_gap_recovery"

    pred_val, reason, c = p.update(1, 12, True, 5.0, True)
    assert pred_val == PREDICTION_UNCERTAIN
    assert reason == "confirming_moving"
    assert c == 1


def test_track_gap_does_not_reuse_old_moving_state():
    p = MotionPredictor(
        threshold=3.0, min_consecutive=3, post_gap_warmup=1,
    )
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    p.update(1, 3, True, 5.0, True)
    p.update(1, 4, True, 5.0, True)
    pred, _, _ = p.update(1, 5, True, 5.0, True)
    assert pred == PREDICTION_MOVING

    p.update(1, 10, True, None, False)
    pred_val, reason, c = p.update(1, 11, True, 5.0, True)
    assert pred_val == PREDICTION_UNCERTAIN
    assert reason == "confirming_moving"
    assert c == 1


def test_gap_resets_stale_filter_history():
    from motion.motion_filter import TemporalMotionFilter

    filt = TemporalMotionFilter(
        window_size=5, minimum_history=3, max_missing_frames=10,
    )
    pred = MotionPredictor(
        threshold=3.0, min_consecutive=3, min_history=3,
        post_gap_warmup=1, max_missing_frames=10, motion_filter=filt,
    )

    for i in range(5):
        r = _make_motion_result(1, i, compensated_speed=10.0)
        filt.update([r])
        ready = filt.get_history_length(1) >= 3
        pred.update(1, i, True, r.compensated_speed, ready)

    assert filt.get_history_length(1) == 5

    r = _make_motion_result(1, 10, compensated_speed=0.5)
    filt.update([r])
    ready = filt.get_history_length(1) >= 3
    pred_val, reason, c = pred.update(1, 10, True, r.compensated_speed, ready)
    assert pred_val == PREDICTION_UNCERTAIN
    assert reason == "track_gap"
    assert c == 0
    assert filt.get_history_length(1) == 0


def test_gap_reset_only_affects_the_affected_track():
    from motion.motion_filter import TemporalMotionFilter

    filt = TemporalMotionFilter(
        window_size=5, minimum_history=3, max_missing_frames=20,
    )
    pred = MotionPredictor(
        threshold=3.0, min_consecutive=3, min_history=3,
        post_gap_warmup=1, max_missing_frames=20, motion_filter=filt,
    )

    for i in range(5):
        r1 = _make_motion_result(1, i, compensated_speed=5.0)
        r2 = _make_motion_result(2, i, compensated_speed=5.0)
        filt.update([r1, r2])
        ready = filt.get_history_length(1) >= 3
        pred.update(1, i, True, r1.compensated_speed, ready)
        pred.update(2, i, True, r2.compensated_speed, ready)

    for i in range(5, 10):
        r2 = _make_motion_result(2, i, compensated_speed=5.0)
        filt.update([r2])
        ready = filt.get_history_length(2) >= 3
        pred.update(2, i, True, r2.compensated_speed, ready)

    r1 = _make_motion_result(1, 10, compensated_speed=5.0)
    r2 = _make_motion_result(2, 10, compensated_speed=5.0)
    filt.update([r1, r2])
    ready1 = filt.get_history_length(1) >= 3
    ready2 = filt.get_history_length(2) >= 3
    pred.update(1, 10, True, r1.compensated_speed, ready1)
    pred.update(2, 10, True, r2.compensated_speed, ready2)

    assert filt.get_history_length(1) == 0
    assert filt.get_history_length(2) == 5


def test_stale_filter_samples_do_not_leak_post_gap():
    from motion.motion_filter import TemporalMotionFilter

    filt = TemporalMotionFilter(
        window_size=5, minimum_history=3, max_missing_frames=20,
    )
    predictor = MotionPredictor(
        threshold=3.0, min_consecutive=3, min_history=3,
        post_gap_warmup=1, max_missing_frames=20, motion_filter=filt,
    )

    for i in range(5):
        r = _make_motion_result(1, i, compensated_speed=10.0)
        filtered = filt.update([r])
        fs = filtered[0].filtered_speed if filtered else None
        ready = filtered[0].filter_ready if filtered else False
        predictor.update(1, i, True, fs, ready)

    assert predictor.get_state(1).current_prediction == PREDICTION_MOVING
    assert filt.get_history_length(1) == 5

    r = _make_motion_result(1, 10, compensated_speed=0.5)
    filtered = filt.update([r])
    fs = filtered[0].filtered_speed if filtered else None
    ready = filtered[0].filter_ready if filtered else False
    pred_val, reason, _ = predictor.update(1, 10, True, fs, ready)
    assert reason == "track_gap"
    assert pred_val == PREDICTION_UNCERTAIN
    assert filt.get_history_length(1) == 0

    for f in range(11, 18):
        r = _make_motion_result(1, f, compensated_speed=0.5)
        filtered = filt.update([r])
        fs = filtered[0].filtered_speed if filtered else None
        ready = filtered[0].filter_ready if filtered else False
        pred_val, reason, _ = predictor.update(1, f, True, fs, ready)
        assert pred_val != PREDICTION_MOVING


def test_track_evicted_and_reappears_fresh():
    p = MotionPredictor(
        threshold=3.0, min_consecutive=3, max_missing_frames=3,
    )
    p.update(1, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(1, 2, True, 5.0, False)
    p.update(1, 3, True, 5.0, True)
    p.update(1, 4, True, 5.0, True)
    p.update(1, 5, True, 5.0, True)
    p.update(2, 20, True, 0.0, True)
    assert p.get_state(1) is None

    pred_val, reason, c = p.update(1, 21, True, None, False)
    assert pred_val == PREDICTION_UNCERTAIN
    assert reason == "first_observation"
    assert c == 0


def test_multiple_tracks_are_independent():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(2, 0, True, None, False)
    p.update(1, 1, True, 5.0, False)
    p.update(2, 1, True, 1.0, False)
    p.update(1, 2, True, 5.0, False)
    p.update(2, 2, True, 1.0, False)
    p.update(1, 3, True, 5.0, True)
    p.update(2, 3, True, 1.0, True)
    p.update(1, 4, True, 5.0, True)
    p.update(2, 4, True, 1.0, True)
    p1, _, _ = p.update(1, 5, True, 5.0, True)
    p2, _, _ = p.update(2, 5, True, 1.0, True)
    assert p1 == PREDICTION_MOVING
    assert p2 == PREDICTION_STATIC


def test_invalid_constructor_arguments_rejected():
    with pytest.raises(ValueError):
        MotionPredictor(threshold=0.0, min_consecutive=3)
    with pytest.raises(ValueError):
        MotionPredictor(threshold=-1.0, min_consecutive=3)
    with pytest.raises(ValueError):
        MotionPredictor(threshold=3.0, min_consecutive=0)
    with pytest.raises(ValueError):
        MotionPredictor(threshold=3.0, min_consecutive=3, min_history=0)


def test_reset_clears_all_states():
    p = MotionPredictor(threshold=3.0, min_consecutive=3)
    p.update(1, 0, True, None, False)
    p.update(2, 0, True, None, False)
    p.reset()
    assert p.get_state(1) is None
    assert p.get_state(2) is None


# =========================================================================== #
# Step 1: position / centroid-movement diagnostic
# =========================================================================== #
def test_position_diagnostic_first_observation_is_unavailable():
    state = {}
    r = _compute_position_diagnostic(
        track_id=1, frame_index=0,
        motion_result=None,
        state_dict=state,
    )
    assert r["position_available"] == 0
    assert r["position_history_len"] == 0
    assert r["position_reason"] == "first_observation_no_valid_motion"


def test_position_diagnostic_stationary_centroid():
    state = {}
    r = _compute_position_diagnostic(
        1, 0,
        _make_motion_result_xy(1, 0, 100, 100, 100, 100, 0, 0),
        state,
    )
    assert r["position_available"] == 0
    assert r["position_reason"] == "insufficient_history"
    assert r["position_last_cx"] == pytest.approx(100.0)
    assert r["position_last_cy"] == pytest.approx(100.0)

    for f in range(1, 5):
        r = _compute_position_diagnostic(
            1, f,
            _make_motion_result_xy(1, f, 100, 100, 100, 100, 0, 0),
            state,
        )
        assert r["position_available"] == 1
        assert r["position_cumulative_displacement"] == pytest.approx(0.0)
        assert r["position_step_available"] == 1
        assert r["position_step_displacement"] == pytest.approx(0.0)


def test_position_diagnostic_consistent_movement():
    state = {}
    _compute_position_diagnostic(
        1, 0,
        _make_motion_result_xy(1, 0, 100, 100, 105, 103, 5, 3),
        state,
    )
    for f in (1, 2, 3):
        r = _compute_position_diagnostic(
            1, f,
            _make_motion_result_xy(1, f,
                                    105 + 5 * (f - 1), 103 + 3 * (f - 1),
                                    110 + 5 * (f - 1), 106 + 3 * (f - 1),
                                    5, 3),
            state,
        )
        assert r["position_available"] == 1
        assert r["position_cumulative_dx"] == pytest.approx(5.0 * f)
        assert r["position_cumulative_dy"] == pytest.approx(3.0 * f)
        assert r["position_cumulative_displacement"] == pytest.approx(
            math.hypot(5.0 * f, 3.0 * f)
        )
        assert r["position_step_available"] == 1
        assert r["position_step_displacement"] == pytest.approx(
            math.hypot(5.0, 3.0)
        )


def test_position_diagnostic_camera_invalid_resets_window():
    state = {}
    for f in range(3):
        _compute_position_diagnostic(
            1, f,
            _make_motion_result_xy(1, f,
                                    100 + 5 * f, 100,
                                    105 + 5 * f, 100,
                                    5, 0),
            state,
        )
    st = state.get(1)
    assert st.n_consecutive_valid == 3

    r3 = _compute_position_diagnostic(
        1, 3,
        _make_motion_result_xy(1, 3, 115, 100, 120, 100, 0, 0, valid=False),
        state,
    )
    assert r3["position_available"] == 0
    assert r3["position_history_len"] == 0
    assert r3["position_step_available"] == 0
    assert r3["position_cumulative_dx"] is None
    assert r3["position_reason"] == "not_valid_this_frame"
    st = state.get(1)
    assert st.n_consecutive_valid == 0
    assert st.anchor_cx is None
    assert st.comp_cx is None

    r4 = _compute_position_diagnostic(
        1, 4,
        _make_motion_result_xy(1, 4, 120, 100, 125, 100, 5, 0),
        state,
    )
    assert r4["position_available"] == 0
    assert r4["position_history_len"] == 1
    assert r4["position_cumulative_dx"] == pytest.approx(0.0)
    assert r4["position_step_available"] == 0
    assert r4["position_reason"] == "insufficient_history"

    r5 = _compute_position_diagnostic(
        1, 5,
        _make_motion_result_xy(1, 5, 125, 100, 130, 100, 5, 0),
        state,
    )
    assert r5["position_available"] == 1
    assert r5["position_history_len"] == 2
    assert r5["position_cumulative_dx"] == pytest.approx(5.0)


def test_position_diagnostic_invalid_first_then_valid_no_crash():
    state = {}
    mr0 = _make_motion_result_xy(1, 0, 100, 100, 100, 100, 0, 0, valid=False)
    r0 = _compute_position_diagnostic(1, 0, mr0, state)
    assert r0["position_available"] == 0
    assert r0["position_history_len"] == 0
    assert r0["position_reason"] == "first_observation_no_valid_motion"
    st = state.get(1)
    assert st is not None
    assert st.anchor_cx is None
    assert st.comp_cx is None

    mr1 = _make_motion_result_xy(1, 1, 100, 100, 105, 100, 5, 0)
    r1 = _compute_position_diagnostic(1, 1, mr1, state)
    assert r1["position_available"] == 0
    assert r1["position_history_len"] == 1
    assert r1["position_cumulative_dx"] == pytest.approx(0.0)
    assert r1["position_reason"] == "insufficient_history"
    st = state.get(1)
    assert st.anchor_cx == pytest.approx(100.0)
    assert st.comp_cx == pytest.approx(100.0)

    mr2 = _make_motion_result_xy(1, 2, 105, 100, 110, 100, 5, 0)
    r2 = _compute_position_diagnostic(1, 2, mr2, state)
    assert r2["position_available"] == 1
    assert r2["position_cumulative_dx"] == pytest.approx(5.0)


def test_position_diagnostic_gap_resets_anchor():
    state = {}
    for f in range(3):
        _compute_position_diagnostic(
            1, f,
            _make_motion_result_xy(1, f,
                                    100 + 5 * f, 100,
                                    105 + 5 * f, 100,
                                    5, 0),
            state,
        )

    r = _compute_position_diagnostic(
        1, 5,
        _make_motion_result_xy(1, 5, 130, 100, 135, 100, 5, 0),
        state,
    )
    assert r["position_available"] == 0
    assert r["position_reason"] == "insufficient_history"
    assert r["position_last_cx"] == pytest.approx(130.0)
    assert r["position_last_cy"] == pytest.approx(100.0)
    assert r["position_cumulative_dx"] == pytest.approx(0.0)

    r = _compute_position_diagnostic(
        1, 6,
        _make_motion_result_xy(1, 6, 135, 100, 140, 100, 5, 0),
        state,
    )
    assert r["position_available"] == 1
    assert r["position_cumulative_dx"] == pytest.approx(5.0)


def test_position_diagnostic_non_finite_delta_resets_window():
    state = {}
    for f in range(3):
        _compute_position_diagnostic(
            1, f,
            _make_motion_result_xy(1, f,
                                    100 + 5 * f, 100,
                                    105 + 5 * f, 100,
                                    5, 0),
            state,
        )

    r3 = _compute_position_diagnostic(
        1, 3,
        _make_motion_result_xy(1, 3, 115, 100, 120, 100,
                                float("nan"), 0, valid=True),
        state,
    )
    assert r3["position_step_available"] == 0
    assert r3["position_reason"] == "not_valid_this_frame"
    assert r3["position_cumulative_dx"] is None
    st = state.get(1)
    assert st.n_consecutive_valid == 0
    assert st.comp_cx is None

    r4 = _compute_position_diagnostic(
        1, 4,
        _make_motion_result_xy(1, 4, 120, 100, 125, 100, 5, 0),
        state,
    )
    assert r4["position_available"] == 0
    assert r4["position_history_len"] == 1
    assert r4["position_cumulative_dx"] == pytest.approx(0.0)
    assert r4["position_step_available"] == 0


def test_position_diagnostic_non_finite_anchor_is_invalid():
    state = {}
    mr = _make_motion_result_with_anchor(
        track_id=1, frame_index=0,
        prev_cx=float("nan"), prev_cy=100.0,
        curr_cx=105.0, curr_cy=100.0,
        comp_dx=5.0, comp_dy=0.0, valid=True,
    )
    r = _compute_position_diagnostic(1, 0, mr, state)
    assert r["position_available"] == 0
    assert r["position_reason"] == "first_observation_no_valid_motion"

    mr2 = _make_motion_result_xy(1, 1, 100, 100, 105, 100, 5, 0)
    r2 = _compute_position_diagnostic(1, 1, mr2, state)
    assert r2["position_history_len"] == 1
    assert r2["position_reason"] == "insufficient_history"


def test_position_diagnostic_consecutive_invalid_frames_no_crash():
    state = {}
    _compute_position_diagnostic(
        1, 0,
        _make_motion_result_xy(1, 0, 100, 100, 105, 100, 5, 0),
        state,
    )
    for f in (1, 2, 3):
        r = _compute_position_diagnostic(
            1, f,
            _make_motion_result_xy(1, f, 105, 100, 105, 100, 0, 0, valid=False),
            state,
        )
        assert r["position_available"] == 0
        assert r["position_reason"] == "not_valid_this_frame"
        assert r["position_cumulative_dx"] is None

    r = _compute_position_diagnostic(
        1, 4,
        _make_motion_result_xy(1, 4, 105, 100, 110, 100, 5, 0),
        state,
    )
    assert r["position_history_len"] == 1
    assert r["position_reason"] == "insufficient_history"
    assert r["position_cumulative_dx"] == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# Regression: post-accumulation finite checks
# --------------------------------------------------------------------------- #
def test_position_diagnostic_accumulation_overflow_resets():
    """
    Post-accumulation overflow regression.

    Seed the accumulator at a magnitude near the IEEE-754 maximum. The
    next delta of the same magnitude overflows on addition to +inf. The
    code must catch this AFTER addition (post-accumulation check), close
    the window, and report unavailable — not attempt to propagate +inf
    or reset silently without a reason.
    """
    state = {
        1: _PositionCueState(
            last_seen_frame=0,
            anchor_cx=0.0, anchor_cy=0.0,
            comp_cx=1e308, comp_cy=0.0,
            n_consecutive_valid=2,
        )
    }
    # previous_centroid is unused in Case D (accumulate path); set to any
    # finite values so _observation_is_valid passes.
    mr = _make_motion_result_xy(
        track_id=1, frame_index=1,
        prev_cx=0.0, prev_cy=0.0, curr_cx=1.0, curr_cy=0.0,
        comp_dx=1e308, comp_dy=0.0,
    )
    # Sanity: this addition actually overflows.
    assert math.isinf(1e308 + 1e308)

    r = _compute_position_diagnostic(1, 1, mr, state)

    assert r["position_available"] == 0
    assert r["position_step_available"] == 0
    assert r["position_cumulative_dx"] is None
    assert r["position_cumulative_dy"] is None
    assert r["position_cumulative_displacement"] is None
    assert r["position_reason"] == "accumulation_non_finite"

    st = state.get(1)
    assert st.n_consecutive_valid == 0
    assert st.anchor_cx is None
    assert st.comp_cx is None

    # A subsequent valid frame must start fresh, not resume the broken window.
    mr2 = _make_motion_result_xy(1, 2, 50, 50, 55, 50, 5.0, 0.0)
    r2 = _compute_position_diagnostic(1, 2, mr2, state)
    assert r2["position_history_len"] == 1
    assert r2["position_reason"] == "insufficient_history"
    assert r2["position_cumulative_dx"] == pytest.approx(0.0)
    st = state.get(1)
    assert st.anchor_cx == pytest.approx(50.0)
    assert st.comp_cx == pytest.approx(50.0)


def test_position_diagnostic_cumulative_overflow_resets():
    """
    Post-subtraction (cumulative) overflow regression.

    Seed anchor and comp at opposite extreme finite magnitudes. Each is
    finite, and a small delta leaves comp finite — so the post-ADDITION
    check passes. But cum = comp - anchor overflows to +inf. The
    cumulative check must catch this and close the window.
    """
    state = {
        1: _PositionCueState(
            last_seen_frame=0,
            anchor_cx=-1e308, anchor_cy=0.0,
            comp_cx=1e308, comp_cy=0.0,
            n_consecutive_valid=3,
        )
    }
    mr = _make_motion_result_xy(
        track_id=1, frame_index=1,
        prev_cx=0.0, prev_cy=0.0, curr_cx=1.0, curr_cy=0.0,
        comp_dx=1.0, comp_dy=0.0,
    )
    # Sanity: post-add stays finite, post-sub overflows.
    assert math.isfinite(1e308 + 1.0)
    assert math.isinf(1e308 - (-1e308))

    r = _compute_position_diagnostic(1, 1, mr, state)

    assert r["position_available"] == 0
    assert r["position_cumulative_dx"] is None
    assert r["position_cumulative_dy"] is None
    assert r["position_cumulative_displacement"] is None
    assert r["position_reason"] == "cumulative_non_finite"

    st = state.get(1)
    assert st.n_consecutive_valid == 0
    assert st.anchor_cx is None
    assert st.comp_cx is None


def test_position_diagnostic_eviction():
    state = {}
    _compute_position_diagnostic(
        1, 0,
        _make_motion_result_xy(1, 0, 100, 100, 105, 100, 5, 0),
        state,
    )
    assert 1 in state
    _evict_position_states(state, current_frame=20, max_missing=10)
    assert 1 not in state


def test_position_diagnostic_does_not_affect_predictor():
    predictor = MotionPredictor(threshold=3.0, min_consecutive=3)
    state = {}
    p_returns = []
    for f in range(8):
        mr = _make_motion_result_xy(1, f, 100, 100, 105, 100, 5, 0)
        _compute_position_diagnostic(1, f, mr, state)
        p_returns.append(
            predictor.update(1, f, True, 5.0, f >= 3)
        )
    assert p_returns[-1][0] == PREDICTION_MOVING
    assert p_returns[-1][1] == "confirmed_moving"