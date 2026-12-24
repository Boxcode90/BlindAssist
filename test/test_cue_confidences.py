"""
Tests for `motion.cue_confidences`.

Covers flow confidence (Equation 1) and position confidence
(Equations 2 and 3).
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

try:
    from motion.cue_confidences import (
        FlowConfidenceResult,
        PositionConfidenceResult,
        compute_consistency_factor,
        compute_flow_confidence,
        compute_flow_confidence_from_flow,
        compute_position_confidence,
        flow_consistency_threshold,
        flow_magnitude_threshold,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from motion.cue_confidences import (
        FlowConfidenceResult,
        PositionConfidenceResult,
        compute_consistency_factor,
        compute_flow_confidence,
        compute_flow_confidence_from_flow,
        compute_position_confidence,
        flow_consistency_threshold,
        flow_magnitude_threshold,
    )


def _dom_right(_fx, _fy):
    """Dominant direction = +x."""
    return (1.0, 0.0)


# =========================================================================== #
# Flow confidence (Equation 1)
# =========================================================================== #
# --------------------------------------------------------------------------- #
# Table 3 lookups
# --------------------------------------------------------------------------- #
def test_magnitude_threshold_all_bands():
    assert flow_magnitude_threshold(0.05) == pytest.approx(1.5)
    assert flow_magnitude_threshold(0.20) == pytest.approx(1.1)
    assert flow_magnitude_threshold(0.45) == pytest.approx(0.7)
    assert flow_magnitude_threshold(0.80) == pytest.approx(0.5)


def test_magnitude_threshold_boundaries():
    assert flow_magnitude_threshold(0.1) == pytest.approx(1.1)
    assert flow_magnitude_threshold(0.3) == pytest.approx(0.7)
    assert flow_magnitude_threshold(0.6) == pytest.approx(0.7)
    assert flow_magnitude_threshold(0.60001) == pytest.approx(0.5)


def test_magnitude_threshold_invalid_depth():
    assert flow_magnitude_threshold(None) is None
    assert flow_magnitude_threshold(float("nan")) is None
    assert flow_magnitude_threshold(float("inf")) is None
    assert flow_magnitude_threshold("abc") is None


def test_consistency_threshold_all_bands():
    assert flow_consistency_threshold(0.05) == pytest.approx(0.6)
    assert flow_consistency_threshold(0.20) == pytest.approx(0.5)
    assert flow_consistency_threshold(0.45) == pytest.approx(0.35)
    assert flow_consistency_threshold(0.80) == pytest.approx(0.3)


def test_consistency_threshold_invalid_depth():
    assert flow_consistency_threshold(None) is None
    assert flow_consistency_threshold(float("nan")) is None


# --------------------------------------------------------------------------- #
# Formula
# --------------------------------------------------------------------------- #
def test_formula_basic():
    r = compute_flow_confidence(1.0, 0.5, 0.05)
    assert r.valid is True
    expected = 0.7 * (1.0 / 1.5) + 0.3 * 0.5
    assert r.flow_confidence == pytest.approx(expected)
    assert r.magnitude_threshold == pytest.approx(1.5)
    assert r.consistency_threshold == pytest.approx(0.6)
    assert r.depth_band == "extremely_close"
    assert r.magnitude_term == pytest.approx(0.7 * (1.0 / 1.5))
    assert r.consistency_term == pytest.approx(0.15)


def test_formula_magnitude_saturates():
    r = compute_flow_confidence(100.0, 1.0, 0.45)
    assert r.flow_confidence == pytest.approx(1.0)


def test_formula_zero_inputs():
    r = compute_flow_confidence(0.0, 0.0, 0.45)
    assert r.valid is True
    assert r.flow_confidence == pytest.approx(0.0)


def test_formula_at_threshold_gives_0_7():
    for depth, thresh in [(0.05, 1.5), (0.20, 1.1), (0.45, 0.7), (0.80, 0.5)]:
        r = compute_flow_confidence(thresh, 0.0, depth)
        assert r.valid is True
        assert r.flow_confidence == pytest.approx(0.7)


def test_formula_only_magnitude_matches_weight():
    r = compute_flow_confidence(100.0, 0.0, 0.45)
    assert r.flow_confidence == pytest.approx(0.7)


def test_formula_only_consistency_matches_weight():
    r = compute_flow_confidence(0.0, 1.0, 0.45)
    assert r.flow_confidence == pytest.approx(0.3)


def test_formula_invalid_mean_magnitude():
    for bad in (None, float("nan"), float("inf"), -1.0):
        r = compute_flow_confidence(bad, 0.5, 0.1)
        assert r.valid is False
        assert r.flow_confidence is None


def test_formula_invalid_consistency_factor():
    for bad in (None, float("nan"), -0.1, 1.1):
        r = compute_flow_confidence(1.0, bad, 0.1)
        assert r.valid is False
        assert r.flow_confidence is None


def test_formula_invalid_depth():
    r = compute_flow_confidence(1.0, 0.5, None)
    assert r.valid is False
    r = compute_flow_confidence(1.0, 0.5, float("nan"))
    assert r.valid is False
    r = compute_flow_confidence(1.0, 0.5, "abc")
    assert r.valid is False


def test_formula_reason_invalid_is_populated():
    assert compute_flow_confidence(None, 0.5, 0.1).reason_invalid == "mean_magnitude_invalid"
    assert compute_flow_confidence(1.0, 2.0, 0.1).reason_invalid == "consistency_factor_invalid"
    assert compute_flow_confidence(1.0, 0.5, None).reason_invalid == "depth_invalid"


# --------------------------------------------------------------------------- #
# Consistency factor
# --------------------------------------------------------------------------- #
def test_consistency_factor_perfectly_aligned():
    fx = np.array([1.0, 2.0, 3.0])
    fy = np.array([0.0, 0.0, 0.0])
    assert compute_consistency_factor(fx, fy, _dom_right) == pytest.approx(1.0)


def test_consistency_factor_29_degrees_matches():
    a = math.radians(29.0)
    fx = np.array([math.cos(a)])
    fy = np.array([math.sin(a)])
    assert compute_consistency_factor(fx, fy, _dom_right) == pytest.approx(1.0)


def test_consistency_factor_31_degrees_does_not_match():
    a = math.radians(31.0)
    fx = np.array([math.cos(a)])
    fy = np.array([math.sin(a)])
    assert compute_consistency_factor(fx, fy, _dom_right) == pytest.approx(0.0)


def test_consistency_factor_all_opposite_does_not_match():
    fx = np.array([-1.0, -2.0])
    fy = np.array([0.0, 0.0])
    assert compute_consistency_factor(fx, fy, _dom_right) == pytest.approx(0.0)


def test_consistency_factor_mixed():
    fx = np.array([1.0, 1.0, -1.0, 0.0])
    fy = np.array([0.0, 0.0, 0.0, 1.0])
    assert compute_consistency_factor(fx, fy, _dom_right) == pytest.approx(0.5)


def test_consistency_factor_zero_vectors_in_denominator():
    fx = np.array([1.0, 0.0])
    fy = np.array([0.0, 0.0])
    assert compute_consistency_factor(fx, fy, _dom_right) == pytest.approx(0.5)


def test_consistency_factor_empty_returns_none():
    assert compute_consistency_factor(np.array([]), np.array([]), _dom_right) is None


def test_consistency_factor_shape_mismatch_returns_none():
    assert compute_consistency_factor(
        np.array([1.0, 2.0]), np.array([0.0]), _dom_right
    ) is None


def test_consistency_factor_non_finite_returns_none():
    fx = np.array([1.0, float("nan")])
    fy = np.array([0.0, 0.0])
    assert compute_consistency_factor(fx, fy, _dom_right) is None


def test_consistency_factor_dominant_zero_returns_none():
    def dom(_fx, _fy):
        return (0.0, 0.0)
    assert compute_consistency_factor(
        np.array([1.0]), np.array([0.0]), dom
    ) is None


def test_consistency_factor_dominant_raises_returns_none():
    def dom(_fx, _fy):
        raise RuntimeError("boom")
    assert compute_consistency_factor(
        np.array([1.0]), np.array([0.0]), dom
    ) is None


def test_consistency_factor_dominant_non_finite_returns_none():
    def dom(_fx, _fy):
        return (float("nan"), 0.0)
    assert compute_consistency_factor(
        np.array([1.0]), np.array([0.0]), dom
    ) is None


def test_consistency_factor_custom_tolerance():
    a = math.radians(45.0)
    fx = np.array([math.cos(a)])
    fy = np.array([math.sin(a)])
    assert compute_consistency_factor(
        fx, fy, _dom_right, angle_tolerance_deg=50.0
    ) == pytest.approx(1.0)
    assert compute_consistency_factor(
        fx, fy, _dom_right, angle_tolerance_deg=30.0
    ) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# From-flow integration
# --------------------------------------------------------------------------- #
def test_from_flow_basic():
    fx = np.ones(10, dtype=np.float64)
    fy = np.zeros(10, dtype=np.float64)
    r = compute_flow_confidence_from_flow(fx, fy, 0.05, _dom_right)
    assert r.valid is True
    assert r.flow_confidence == pytest.approx(0.7 * (1.0 / 1.5) + 0.3)
    assert r.consistency_factor == pytest.approx(1.0)


def test_from_flow_zero_field_yields_zero_fc():
    fx = np.zeros(10, dtype=np.float64)
    fy = np.zeros(10, dtype=np.float64)
    r = compute_flow_confidence_from_flow(fx, fy, 0.45, _dom_right)
    assert r.valid is True
    assert r.flow_confidence == pytest.approx(0.0)


def test_from_flow_empty_is_invalid():
    r = compute_flow_confidence_from_flow(
        np.array([]), np.array([]), 0.1, _dom_right
    )
    assert r.valid is False
    assert r.reason_invalid == "flow_shape_invalid"


def test_from_flow_non_finite_is_invalid():
    fx = np.array([1.0, float("nan")])
    fy = np.array([0.0, 0.0])
    r = compute_flow_confidence_from_flow(fx, fy, 0.1, _dom_right)
    assert r.valid is False
    assert r.reason_invalid == "flow_non_finite"


def test_from_flow_dominant_injection_affects_result():
    fx = np.array([1.0, 1.0])
    fy = np.array([0.0, 0.0])

    def dom_plus(_fx, _fy):
        return (1.0, 0.0)

    def dom_orthogonal(_fx, _fy):
        return (0.0, 1.0)

    r_plus = compute_flow_confidence_from_flow(fx, fy, 0.45, dom_plus)
    r_orth = compute_flow_confidence_from_flow(fx, fy, 0.45, dom_orthogonal)

    assert r_plus.consistency_factor == pytest.approx(1.0)
    assert r_orth.consistency_factor == pytest.approx(0.0)
    assert (r_plus.flow_confidence - r_orth.flow_confidence) == pytest.approx(0.3)


def test_from_flow_invalid_dominant_fn_result_is_invalid():
    def dom(_fx, _fy):
        return None
    fx = np.array([1.0])
    fy = np.array([0.0])
    r = compute_flow_confidence_from_flow(fx, fy, 0.1, dom)
    assert r.valid is False
    assert r.reason_invalid == "consistency_factor_unavailable"


def test_from_flow_invalid_depth_is_invalid():
    fx = np.array([1.0])
    fy = np.array([0.0])
    r = compute_flow_confidence_from_flow(fx, fy, None, _dom_right)
    assert r.valid is False
    assert r.reason_invalid == "depth_invalid"


def test_from_flow_respects_depth_band():
    fx = np.ones(10, dtype=np.float64)
    fy = np.zeros(10, dtype=np.float64)
    r_near = compute_flow_confidence_from_flow(fx, fy, 0.05, _dom_right)
    r_far = compute_flow_confidence_from_flow(fx, fy, 0.80, _dom_right)
    assert r_near.magnitude_threshold == pytest.approx(1.5)
    assert r_far.magnitude_threshold == pytest.approx(0.5)
    assert r_far.flow_confidence > r_near.flow_confidence


# =========================================================================== #
# Position confidence (Equations 2 and 3)
# =========================================================================== #
def _sens_const(c):
    """Inject a constant sensitivity factor for tests."""
    def fn(_depth):
        return c
    return fn


def _sens_linear(a, b):
    """Inject a linear sensitivity factor for tests."""
    def fn(d):
        return a * d + b
    return fn


# --------------------------------------------------------------------------- #
# PT formula and floor
# --------------------------------------------------------------------------- #
def test_pt_formula_diagonal_times_sensitivity():
    r = compute_position_confidence(
        movement=2.5, bbox_diagonal=100.0, depth=0.45,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert r.valid is True
    assert r.position_threshold == pytest.approx(5.0)
    assert r.position_confidence == pytest.approx(0.5)


def test_pt_floor_when_product_below_one():
    r = compute_position_confidence(
        movement=0.4, bbox_diagonal=1.0, depth=0.5,
        sensitivity_factor_fn=_sens_const(0.1),
    )
    assert r.valid is True
    assert r.position_threshold == pytest.approx(1.0)
    assert r.position_confidence == pytest.approx(0.4)


def test_pt_zero_diagonal_uses_floor():
    r = compute_position_confidence(
        movement=0.5, bbox_diagonal=0.0, depth=0.5,
        sensitivity_factor_fn=_sens_const(5.0),
    )
    assert r.valid is True
    assert r.position_threshold == pytest.approx(1.0)
    assert r.position_confidence == pytest.approx(0.5)


def test_pt_zero_sensitivity_uses_floor():
    r = compute_position_confidence(
        movement=0.5, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=_sens_const(0.0),
    )
    assert r.valid is True
    assert r.position_threshold == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Saturation
# --------------------------------------------------------------------------- #
def test_confidence_saturates_at_one():
    r = compute_position_confidence(
        movement=10.0, bbox_diagonal=100.0, depth=0.45,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert r.valid is True
    assert r.position_confidence == pytest.approx(1.0)


def test_confidence_at_exact_one_when_matches_pt():
    r = compute_position_confidence(
        movement=5.0, bbox_diagonal=100.0, depth=0.45,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert r.position_confidence == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Zero movement outside the special case
# --------------------------------------------------------------------------- #
def test_zero_movement_above_close_range_gives_zero():
    r = compute_position_confidence(
        movement=0.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert r.valid is True
    assert r.position_confidence == pytest.approx(0.0)
    assert r.close_range_floor_applied is False


# --------------------------------------------------------------------------- #
# Extremely-close special case
# --------------------------------------------------------------------------- #
def test_close_range_floor_applied():
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.05,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert r.valid is True
    assert r.close_range_floor_applied is True
    assert r.position_confidence == pytest.approx(0.1)


def test_close_range_floor_applied_at_zero_movement():
    r = compute_position_confidence(
        movement=0.0, bbox_diagonal=100.0, depth=0.05,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert r.valid is True
    assert r.close_range_floor_applied is True
    assert r.position_confidence == pytest.approx(0.1)


def test_close_range_floor_overrides_formula():
    r = compute_position_confidence(
        movement=3.0, bbox_diagonal=100.0, depth=0.05,
        sensitivity_factor_fn=_sens_const(1.0),
    )
    assert r.position_confidence == pytest.approx(0.1)
    assert r.close_range_floor_applied is True


def test_boundary_movement_at_3_5_uses_formula():
    r = compute_position_confidence(
        movement=3.5, bbox_diagonal=100.0, depth=0.05,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert r.close_range_floor_applied is False
    assert r.position_confidence == pytest.approx(0.7)


def test_boundary_movement_just_below_3_5_uses_floor():
    r = compute_position_confidence(
        movement=3.4999, bbox_diagonal=100.0, depth=0.05,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert r.close_range_floor_applied is True
    assert r.position_confidence == pytest.approx(0.1)


def test_boundary_depth_at_0_1_uses_formula():
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.1,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert r.close_range_floor_applied is False
    assert r.position_confidence == pytest.approx(0.2)


def test_boundary_depth_just_below_0_1_uses_floor():
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.09999,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert r.close_range_floor_applied is True
    assert r.position_confidence == pytest.approx(0.1)


# --------------------------------------------------------------------------- #
# Sensitivity factor injection
# --------------------------------------------------------------------------- #
def test_sensitivity_fn_none_is_invalid():
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=None,
    )
    assert r.valid is False
    assert r.position_confidence is None
    assert r.reason_invalid == "sensitivity_factor_fn_missing"


def test_sensitivity_fn_returns_none_is_invalid():
    def fn(_depth):
        return None
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=fn,
    )
    assert r.valid is False
    assert r.reason_invalid == "sensitivity_factor_invalid"


def test_sensitivity_fn_returns_nan_is_invalid():
    def fn(_depth):
        return float("nan")
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=fn,
    )
    assert r.valid is False
    assert r.reason_invalid == "sensitivity_factor_invalid"


def test_sensitivity_fn_returns_inf_is_invalid():
    def fn(_depth):
        return float("inf")
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=fn,
    )
    assert r.valid is False


def test_sensitivity_fn_returns_negative_is_invalid():
    def fn(_depth):
        return -0.5
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=fn,
    )
    assert r.valid is False
    assert r.reason_invalid == "sensitivity_factor_invalid"


def test_sensitivity_fn_returns_non_numeric_is_invalid():
    def fn(_depth):
        return "abc"
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=fn,
    )
    assert r.valid is False


def test_sensitivity_fn_raises_is_invalid():
    def fn(_depth):
        raise RuntimeError("boom")
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=fn,
    )
    assert r.valid is False
    assert r.reason_invalid == "sensitivity_factor_invalid"


def test_sensitivity_fn_receives_depth_value():
    received = {}

    def fn(d):
        received["depth"] = d
        return 0.1

    compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.42,
        sensitivity_factor_fn=fn,
    )
    assert received["depth"] == pytest.approx(0.42)


def test_sensitivity_fn_linear_changes_with_depth():
    fn = _sens_linear(0.5, 0.05)  # sens = 0.5*d + 0.05
    r_low = compute_position_confidence(
        movement=1.0, bbox_diagonal=10.0, depth=0.2,
        sensitivity_factor_fn=fn,
    )
    r_high = compute_position_confidence(
        movement=1.0, bbox_diagonal=10.0, depth=0.8,
        sensitivity_factor_fn=fn,
    )
    assert r_low.position_threshold < r_high.position_threshold
    assert r_low.position_confidence > r_high.position_confidence


# --------------------------------------------------------------------------- #
# Invalid scalar inputs
# --------------------------------------------------------------------------- #
def test_invalid_movement():
    for bad in (None, float("nan"), float("inf"), -0.1, "abc"):
        r = compute_position_confidence(
            movement=bad, bbox_diagonal=100.0, depth=0.5,
            sensitivity_factor_fn=_sens_const(0.05),
        )
        assert r.valid is False, f"movement={bad!r}"
        assert r.reason_invalid == "movement_invalid"


def test_invalid_diagonal():
    for bad in (None, float("nan"), float("inf"), -1.0, "abc"):
        r = compute_position_confidence(
            movement=1.0, bbox_diagonal=bad, depth=0.5,
            sensitivity_factor_fn=_sens_const(0.05),
        )
        assert r.valid is False, f"diagonal={bad!r}"
        assert r.reason_invalid == "bbox_diagonal_invalid"


def test_invalid_depth():
    for bad in (None, float("nan"), float("inf"), "abc"):
        r = compute_position_confidence(
            movement=1.0, bbox_diagonal=100.0, depth=bad,
            sensitivity_factor_fn=_sens_const(0.05),
        )
        assert r.valid is False, f"depth={bad!r}"
        assert r.reason_invalid == "depth_invalid"


# --------------------------------------------------------------------------- #
# Result shape and integration with the existing cue result convention
# --------------------------------------------------------------------------- #
def test_result_has_all_expected_fields():
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=_sens_const(0.05),
    )
    assert isinstance(r, PositionConfidenceResult)
    for attr in (
        "valid", "position_confidence", "movement",
        "position_threshold", "bbox_diagonal", "sensitivity_factor",
        "depth", "depth_band", "close_range_floor_applied",
        "reason_invalid",
    ):
        assert hasattr(r, attr), f"missing attr: {attr}"


def test_result_reports_depth_band():
    for d, expected in [
        (0.05, "extremely_close"),
        (0.20, "close"),
        (0.45, "medium"),
        (0.80, "distant"),
    ]:
        r = compute_position_confidence(
            movement=1.0, bbox_diagonal=100.0, depth=d,
            sensitivity_factor_fn=_sens_const(0.05),
        )
        assert r.depth_band == expected, f"depth={d}"


def test_invalid_result_preserves_present_values():
    r = compute_position_confidence(
        movement=1.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=None,
    )
    assert r.movement == pytest.approx(1.0)
    assert r.bbox_diagonal == pytest.approx(100.0)
    assert r.depth == pytest.approx(0.5)
    assert r.depth_band == "medium"


def test_invalid_movement_does_not_reach_sensitivity_fn():
    called = {"n": 0}

    def fn(_depth):
        called["n"] += 1
        return 0.1

    compute_position_confidence(
        movement=-1.0, bbox_diagonal=100.0, depth=0.5,
        sensitivity_factor_fn=fn,
    )
    assert called["n"] == 0