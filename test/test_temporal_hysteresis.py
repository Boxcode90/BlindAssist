import math
import sys
from pathlib import Path

import pytest

try:
    from motion.temporal_hysteresis import (
        TABLE_6_THRESHOLDS,
        TemporalHysteresis,
        depth_bin,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from motion.temporal_hysteresis import (
        TABLE_6_THRESHOLDS,
        TemporalHysteresis,
        depth_bin,
    )


# --------------------------------------------------------------------------- #
# Table 6 values
# --------------------------------------------------------------------------- #
def test_table6_values_are_exact():
    assert TABLE_6_THRESHOLDS["extremely_close"] == (0.90, 0.15)
    assert TABLE_6_THRESHOLDS["close"] == (0.85, 0.20)
    assert TABLE_6_THRESHOLDS["medium"] == (0.70, 0.25)
    assert TABLE_6_THRESHOLDS["distant"] == (0.80, 0.20)


def test_distant_is_not_medium():
    # The distant static->moving threshold (0.80) differs from medium (0.70).
    s2m_medium, _ = TABLE_6_THRESHOLDS["medium"]
    s2m_distant, _ = TABLE_6_THRESHOLDS["distant"]
    assert s2m_distant != s2m_medium


# --------------------------------------------------------------------------- #
# Initial state
# --------------------------------------------------------------------------- #
def test_initial_state_is_static():
    h = TemporalHysteresis(smoothing_window=3)
    assert h.get_state(1) == "static"


def test_state_does_not_flip_below_threshold():
    h = TemporalHysteresis(smoothing_window=3)
    # Medium bin: s2m = 0.70. Repeated 0.5 never reaches.
    for i in range(10):
        r = h.update(1, i, fused_confidence=0.5, depth=0.45)
    assert r.state == "static"


def test_state_flips_to_moving_when_smoothed_crosses_threshold():
    h = TemporalHysteresis(smoothing_window=3)
    # First frame: smoothed = 0.9 -> crosses 0.70 immediately.
    r = h.update(1, 0, fused_confidence=0.9, depth=0.45)
    assert r.state == "moving"
    assert r.static_to_moving_threshold == 0.70


def test_state_flips_back_to_static_only_below_moving_to_static():
    h = TemporalHysteresis(smoothing_window=1)
    # Push to moving.
    h.update(1, 0, fused_confidence=0.9, depth=0.45)
    assert h.get_state(1) == "moving"
    # 0.6 is above m2s (0.25) but below s2m (0.70): should stay moving.
    r = h.update(1, 1, fused_confidence=0.6, depth=0.45)
    assert r.state == "moving"
    # 0.2 is below m2s (0.25): flips to static.
    r = h.update(1, 2, fused_confidence=0.2, depth=0.45)
    assert r.state == "static"


def test_hysteresis_is_asymmetric():
    h = TemporalHysteresis(smoothing_window=1)
    # Establish moving.
    h.update(1, 0, fused_confidence=0.9, depth=0.45)
    # Try a value between m2s and s2m.
    r = h.update(1, 1, fused_confidence=0.5, depth=0.45)
    assert r.state == "moving"  # did not flip back
    # Boundary check: exactly at m2s keeps moving (<= flips).
    r = h.update(1, 2, fused_confidence=0.25, depth=0.45)
    assert r.state == "static"


# --------------------------------------------------------------------------- #
# Boundary depth bins
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("depth,expected", [
    (0.05, "extremely_close"),
    (0.1, "close"),
    (0.29, "close"),
    (0.3, "medium"),
    (0.6, "medium"),
    (0.61, "distant"),
])
def test_depth_bin_boundaries(depth, expected):
    assert depth_bin(depth) == expected


def test_thresholds_selected_per_depth_bin():
    h = TemporalHysteresis(smoothing_window=1)
    cases = [
        (0.05, 0.90, 0.15),
        (0.2, 0.85, 0.20),
        (0.45, 0.70, 0.25),
        (0.8, 0.80, 0.20),
    ]
    for i, (d, s2m, m2s) in enumerate(cases):
        r = h.update(100 + i, 0, fused_confidence=0.5, depth=d)
        assert r.static_to_moving_threshold == pytest.approx(s2m)
        assert r.moving_to_static_threshold == pytest.approx(m2s)


# --------------------------------------------------------------------------- #
# NaN handling
# --------------------------------------------------------------------------- #
def test_nan_depth_preserves_state_and_returns_nan_smoothed():
    h = TemporalHysteresis(smoothing_window=1)
    h.update(1, 0, fused_confidence=0.9, depth=0.45)
    assert h.get_state(1) == "moving"

    r = h.update(1, 1, fused_confidence=0.5, depth=float("nan"))
    assert r.state == "moving"
    assert math.isnan(r.smoothed_confidence)
    assert r.depth_bin is None


def test_nan_fused_confidence_does_not_append_to_window():
    h = TemporalHysteresis(smoothing_window=3)
    h.update(1, 0, fused_confidence=0.5, depth=0.45)
    r = h.update(1, 1, fused_confidence=float("nan"), depth=0.45)
    # window should still contain just one entry
    assert r.window_fill == 1


# --------------------------------------------------------------------------- #
# Eviction
# --------------------------------------------------------------------------- #
def test_state_survives_within_max_missing_frames():
    h = TemporalHysteresis(smoothing_window=2, max_missing_frames=5)
    h.update(1, 0, fused_confidence=0.9, depth=0.45)
    assert h.get_state(1) == "moving"
    # Advance without touching track 1.
    for i in range(1, 5):
        h.update(2, i, fused_confidence=0.0, depth=0.45)
    assert h.get_state(1) == "moving"


def test_state_evicted_after_max_missing_frames():
    h = TemporalHysteresis(smoothing_window=2, max_missing_frames=3)
    h.update(1, 0, fused_confidence=0.9, depth=0.45)
    # Advance without touching track 1 for > max_missing_frames.
    for i in range(1, 6):
        h.update(2, i, fused_confidence=0.0, depth=0.45)
    # Track 1 state was evicted; get_state returns the default.
    assert h.get_state(1) == "static"


def test_reappearing_track_id_starts_fresh():
    h = TemporalHysteresis(smoothing_window=2, max_missing_frames=2)
    h.update(1, 0, fused_confidence=0.9, depth=0.45)
    assert h.get_state(1) == "moving"
    # Evict.
    for i in range(1, 5):
        h.update(2, i, fused_confidence=0.0, depth=0.45)
    # Track 1 reappears.
    r = h.update(1, 10, fused_confidence=0.0, depth=0.45)
    assert r.state == "static"
    assert r.window_fill == 1


# --------------------------------------------------------------------------- #
# Recency weights
# --------------------------------------------------------------------------- #
def test_custom_recency_weights_normalize():
    h = TemporalHysteresis(smoothing_window=3, recency_weights=[1.0, 1.0, 2.0])
    total = sum(h.recency_weights)
    assert total == pytest.approx(1.0)


def test_recency_weights_shift_smoothed_value_towards_newest():
    h_equal = TemporalHysteresis(smoothing_window=3)
    h_recent = TemporalHysteresis(smoothing_window=3, recency_weights=[1, 1, 8])
    seq = [0.0, 0.0, 1.0]
    r_e = None
    r_r = None
    for i, v in enumerate(seq):
        r_e = h_equal.update(1, i, fused_confidence=v, depth=0.45)
        r_r = h_recent.update(2, i, fused_confidence=v, depth=0.45)
    assert r_r.smoothed_confidence > r_e.smoothed_confidence


def test_invalid_recency_weights_rejected():
    with pytest.raises(ValueError):
        TemporalHysteresis(smoothing_window=3, recency_weights=[1.0, 1.0])


def test_reset_track_clears_state():
    h = TemporalHysteresis(smoothing_window=2)
    h.update(1, 0, fused_confidence=0.9, depth=0.45)
    h.reset(1)
    assert h.get_state(1) == "static"