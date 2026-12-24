import math
import sys
from pathlib import Path

import pytest

try:
    from motion.adaptive_fusion import (
        CUE_NAMES,
        TABLE_4_WEIGHTS,
        depth_bin,
        fuse_confidences,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from motion.adaptive_fusion import (
        CUE_NAMES,
        TABLE_4_WEIGHTS,
        depth_bin,
        fuse_confidences,
    )


# --------------------------------------------------------------------------- #
# Table 4 — paper-specified weights and their invariants
# --------------------------------------------------------------------------- #
def test_table4_rows_sum_to_one():
    # Paper page 99743.
    for bin_name, weights in TABLE_4_WEIGHTS.items():
        assert set(weights.keys()) == set(CUE_NAMES)
        total = sum(weights.values())
        assert total == pytest.approx(1.0, abs=1e-9), f"{bin_name} sum={total}"


def test_table4_values_are_exact():
    # Values transcribed from Table 4. Guard against silent edits.
    assert TABLE_4_WEIGHTS["extremely_close"] == {
        "flow": 0.40, "position": 0.25, "trajectory": 0.20,
        "appearance": 0.10, "size": 0.05,
    }
    assert TABLE_4_WEIGHTS["close"] == {
        "flow": 0.35, "position": 0.30, "trajectory": 0.20,
        "appearance": 0.10, "size": 0.05,
    }
    assert TABLE_4_WEIGHTS["medium"] == {
        "flow": 0.30, "position": 0.25, "trajectory": 0.30,
        "appearance": 0.10, "size": 0.05,
    }
    assert TABLE_4_WEIGHTS["distant"] == {
        "flow": 0.25, "position": 0.20, "trajectory": 0.35,
        "appearance": 0.10, "size": 0.10,
    }


# --------------------------------------------------------------------------- #
# depth_bin boundaries (paper-specified via Tables 3/4/6)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("depth,expected", [
    (0.0,   "extremely_close"),
    (0.05,  "extremely_close"),
    (0.099, "extremely_close"),
    (0.1,   "close"),
    (0.2,   "close"),
    (0.299, "close"),
    (0.3,   "medium"),
    (0.45,  "medium"),
    (0.6,   "medium"),
    (0.6001, "distant"),
    (0.8,   "distant"),
    (1.0,   "distant"),
])
def test_depth_bin_boundaries(depth, expected):
    assert depth_bin(depth) == expected


def test_depth_bin_exact_boundary_at_0_6_is_medium():
    # Explicitly lock d == 0.6 into medium (Tables 3/4/6 use 0.3 <= d <= 0.6).
    assert depth_bin(0.6) == "medium"


def test_depth_bin_invalid_returns_none():
    assert depth_bin(float("nan")) is None
    assert depth_bin(float("inf")) is None
    assert depth_bin(None) is None
    assert depth_bin("abc") is None


# --------------------------------------------------------------------------- #
# Correct bin selection and correct Table 4 weights applied per bin
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("depth,expected_bin", [
    (0.05, "extremely_close"),
    (0.2,  "close"),
    (0.45, "medium"),
    (0.8,  "distant"),
])
def test_fusion_uses_correct_bin(depth, expected_bin):
    cues = {cue: 1.0 for cue in CUE_NAMES}
    r = fuse_confidences(cues, depth)
    assert r.depth_bin == expected_bin
    assert r.fusion_available is True


@pytest.mark.parametrize("depth,bin_name", [
    (0.05, "extremely_close"),
    (0.2,  "close"),
    (0.45, "medium"),
    (0.8,  "distant"),
])
def test_effective_weights_match_table4_per_bin(depth, bin_name):
    cues = {cue: 1.0 for cue in CUE_NAMES}
    r = fuse_confidences(cues, depth)
    for cue in CUE_NAMES:
        assert r.effective_weights[cue] == pytest.approx(
            TABLE_4_WEIGHTS[bin_name][cue], abs=1e-12
        )


# --------------------------------------------------------------------------- #
# Close-range penalty (paper-specified: x0.7 when depth < 0.1)
# --------------------------------------------------------------------------- #
def test_close_range_penalty_applied_below_0_1():
    cues = {cue: 1.0 for cue in CUE_NAMES}
    r = fuse_confidences(cues, 0.05)
    assert r.close_range_penalty_applied is True
    assert r.fused_confidence == pytest.approx(0.7, abs=1e-9)


def test_close_range_penalty_not_applied_at_0_1():
    cues = {cue: 1.0 for cue in CUE_NAMES}
    r = fuse_confidences(cues, 0.1)
    assert r.close_range_penalty_applied is False
    assert r.fused_confidence == pytest.approx(1.0, abs=1e-9)


def test_close_range_penalty_not_applied_above_0_1():
    cues = {cue: 1.0 for cue in CUE_NAMES}
    r = fuse_confidences(cues, 0.5)
    assert r.close_range_penalty_applied is False
    assert r.fused_confidence == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# Valid zero vs missing vs non-finite
# --------------------------------------------------------------------------- #
def test_all_zero_cues_is_valid_measurement():
    # Zero is a real measurement, not absence.
    cues = {cue: 0.0 for cue in CUE_NAMES}
    r = fuse_confidences(cues, 0.45)
    assert r.fusion_available is True
    assert r.fused_confidence == pytest.approx(0.0)


def test_all_nan_cues_is_unavailable():
    cues = {cue: float("nan") for cue in CUE_NAMES}
    r = fuse_confidences(cues, 0.45)
    assert r.fusion_available is False
    assert math.isnan(r.fused_confidence)
    assert set(r.unavailable_cues) == set(CUE_NAMES)


def test_all_inf_cues_is_unavailable():
    # Non-finite is treated the same as NaN: measurement not usable.
    cues = {cue: float("inf") for cue in CUE_NAMES}
    r = fuse_confidences(cues, 0.45)
    assert r.fusion_available is False
    assert math.isnan(r.fused_confidence)


def test_missing_mapping_keys_are_unavailable():
    r = fuse_confidences({}, 0.45)
    assert r.fusion_available is False
    assert math.isnan(r.fused_confidence)


def test_non_numeric_cue_treated_as_unavailable():
    cues = {"flow": "abc", "position": 0.5, "trajectory": 0.5,
            "appearance": 0.5, "size": 0.5}
    r = fuse_confidences(cues, 0.45)
    assert "flow" in r.unavailable_cues
    # Missing required cue -> unavailable.
    assert r.fusion_available is False


def test_nan_depth_marks_unavailable():
    cues = {cue: 0.5 for cue in CUE_NAMES}
    r = fuse_confidences(cues, float("nan"))
    assert r.fusion_available is False
    assert r.depth_bin is None
    assert math.isnan(r.fused_confidence)


# --------------------------------------------------------------------------- #
# Required-cue behaviour (engineering decision: default ("flow", "position"))
# --------------------------------------------------------------------------- #
def test_missing_flow_marks_unavailable():
    cues = {"flow": float("nan"), "position": 0.5, "trajectory": 0.5,
            "appearance": 0.5, "size": 0.5}
    r = fuse_confidences(cues, 0.45)
    assert r.fusion_available is False
    assert math.isnan(r.fused_confidence)


def test_missing_position_marks_unavailable():
    cues = {"flow": 0.5, "position": float("nan"), "trajectory": 0.5,
            "appearance": 0.5, "size": 0.5}
    r = fuse_confidences(cues, 0.45)
    assert r.fusion_available is False


def test_missing_non_required_cue_still_available():
    # trajectory missing, all else present. Should still fuse.
    cues = {"flow": 0.5, "position": 0.5, "trajectory": float("nan"),
            "appearance": 0.5, "size": 0.5}
    r = fuse_confidences(cues, 0.45)
    assert r.fusion_available is True
    assert "trajectory" in r.unavailable_cues


def test_required_cues_override():
    # With required_cues=("trajectory",), the default requirement on flow
    # and position is replaced.
    cues = {"flow": float("nan"), "position": float("nan"),
            "trajectory": 0.8, "appearance": 0.5, "size": 0.5}
    r = fuse_confidences(cues, 0.45, required_cues=("trajectory",))
    assert r.fusion_available is True


# --------------------------------------------------------------------------- #
# Minimum-cue behaviour (engineering decision: default 3 of 5)
# --------------------------------------------------------------------------- #
def test_below_min_available_marks_unavailable():
    cues = {"flow": 0.5, "position": 0.5, "trajectory": float("nan"),
            "appearance": float("nan"), "size": float("nan")}
    # 2 available, default min = 3.
    r = fuse_confidences(cues, 0.45)
    assert r.fusion_available is False
    assert math.isnan(r.fused_confidence)


def test_exactly_min_available_is_available():
    cues = {"flow": 0.5, "position": 0.5, "trajectory": 0.5,
            "appearance": float("nan"), "size": float("nan")}
    # 3 available, exactly at min.
    r = fuse_confidences(cues, 0.45)
    assert r.fusion_available is True


def test_min_available_cues_configurable():
    cues = {"flow": 0.5, "position": 0.5, "trajectory": float("nan"),
            "appearance": float("nan"), "size": float("nan")}
    # 2 available; with min=2, fusion should proceed.
    r = fuse_confidences(cues, 0.45, min_available_cues=2)
    assert r.fusion_available is True


# --------------------------------------------------------------------------- #
# Weight renormalization (engineering decision: over available cues)
# --------------------------------------------------------------------------- #
def test_renormalization_over_available_cues():
    # Extreme-close weights: flow 0.40, position 0.25, trajectory 0.20,
    # appearance 0.10, size 0.05. Available total = 0.80 (no trajectory).
    cues = {"flow": 1.0, "position": 1.0, "trajectory": float("nan"),
            "appearance": 0.0, "size": 0.0}
    r = fuse_confidences(cues, 0.05)
    assert r.fusion_available is True
    # Effective weights (renormalized to sum to 1): flow 0.5, position 0.3125,
    # appearance 0.125, size 0.0625.
    expected_pre_penalty = (
        0.5 * 1.0 + 0.3125 * 1.0 + 0.125 * 0.0 + 0.0625 * 0.0
    )
    expected = expected_pre_penalty * 0.7  # extreme-close penalty
    assert r.fused_confidence == pytest.approx(expected, abs=1e-9)


def test_effective_weights_sum_to_one_when_renormalized():
    cues = {"flow": 0.5, "position": 0.5, "trajectory": float("nan"),
            "appearance": 0.5, "size": 0.5}
    r = fuse_confidences(cues, 0.45)
    total = sum(r.effective_weights.values())
    assert total == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Clamping of out-of-range inputs
# --------------------------------------------------------------------------- #
def test_out_of_range_values_are_clamped():
    cues = {"flow": 2.0, "position": -1.0,
            "trajectory": 0.5, "appearance": 0.5, "size": 0.5}
    r = fuse_confidences(cues, 0.45)
    assert 0.0 <= r.fused_confidence <= 1.0


def test_fused_confidence_within_unit_range():
    # Sweep across bins and random cues.
    import random
    random.seed(0)
    for depth in (0.05, 0.2, 0.45, 0.8):
        for _ in range(20):
            cues = {cue: random.random() for cue in CUE_NAMES}
            r = fuse_confidences(cues, depth)
            assert r.fusion_available is True
            assert 0.0 <= r.fused_confidence <= 1.0