import math
import sys
from pathlib import Path

import pytest

try:
    from motion.depth_estimation import estimate_depth
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from motion.depth_estimation import estimate_depth


def test_full_frame_bbox_returns_zero_depth():
    depth = estimate_depth((0, 0, 1920, 1080), 1920, 1080)
    # size_cue = 0 (whole frame), position_cue = 1 - 1080/1080 = 0
    # depth = 0.6*0 + 0.4*0 = 0
    assert depth == pytest.approx(0.0)


def test_zero_area_bbox_returns_max_depth():
    depth = estimate_depth((100, 100, 100, 100), 1920, 1080)
    # size_cue = 1, position_cue = 1 - 100/1080
    # depth = 0.6 + 0.4 * (1 - 100/1080)
    expected = 0.6 + 0.4 * (1.0 - 100.0 / 1080.0)
    assert depth == pytest.approx(expected, abs=1e-9)


def test_bbox_at_top_has_higher_position_cue_than_bottom():
    top = estimate_depth((100, 0, 200, 50), 1920, 1080)
    bottom = estimate_depth((100, 1030, 200, 1080), 1920, 1080)
    # Same area, so size_cue is identical. Only position differs.
    assert top > bottom


def test_small_bbox_at_origin_matches_formula():
    """
    Corrected: the previous version of this test asserted depth == 1.0,
    but the paper's formula does not produce exactly 1.0 for bbox=(0,0,1,1)
    because y2 = 1 > 0, so position_cue < 1. Verify against the formula
    itself instead of hard-coding a value the formula cannot produce.
    """
    depth = estimate_depth((0, 0, 1, 1), 1920, 1080)

    bbox_area = 1.0 * 1.0
    frame_area = 1920.0 * 1080.0
    area_ratio = bbox_area / frame_area
    size_cue = 1.0 - min(1.0, area_ratio * 30.0)
    position_cue = 1.0 - (1.0 / 1080.0)
    expected = 0.6 * size_cue + 0.4 * position_cue

    assert depth == pytest.approx(expected, abs=1e-12)
    assert 0.0 <= depth <= 1.0
    # The value is just below 1.0; assert that precisely, not 1.0.
    assert depth < 1.0
    assert depth > 0.999


def test_zero_size_bbox_at_origin_hits_exact_upper_clamp():
    """
    (0, 0, 0, 0) is the only case in which BOTH cues reach their maximum:
      size_cue = 1 - min(1, 0 * 30) = 1
      position_cue = 1 - 0 / frame_height = 1
      depth = 0.6 * 1 + 0.4 * 1 = 1.0
    """
    depth = estimate_depth((0, 0, 0, 0), 1920, 1080)
    assert depth == pytest.approx(1.0)


def test_clamp_below_zero_is_clamped():
    # y2 greater than frame height -> position_cue negative.
    depth = estimate_depth((0, 0, 1920, 2000), 1920, 1080)
    assert 0.0 <= depth <= 1.0


def test_zero_frame_dimensions_returns_nan():
    assert math.isnan(estimate_depth((0, 0, 100, 100), 0, 1080))
    assert math.isnan(estimate_depth((0, 0, 100, 100), 1920, 0))


def test_nan_in_bbox_returns_nan():
    assert math.isnan(estimate_depth((0, 0, float("nan"), 100), 1920, 1080))
    assert math.isnan(estimate_depth((0, 0, 100, float("inf")), 1920, 1080))


def test_none_inputs_return_nan():
    assert math.isnan(estimate_depth(None, 1920, 1080))
    assert math.isnan(estimate_depth((0, 0, 100, 100), None, 1080))
    assert math.isnan(estimate_depth((0, 0, 100, 100), 1920, None))


def test_wrong_length_bbox_returns_nan():
    assert math.isnan(estimate_depth((0, 0, 100), 1920, 1080))
    assert math.isnan(estimate_depth((0, 0, 100, 100, 100), 1920, 1080))


def test_negative_x_bbox_does_not_crash():
    # x2 < x1 yields negative width; area is clamped to 0 via max().
    depth = estimate_depth((500, 500, 100, 100), 1920, 1080)
    assert 0.0 <= depth <= 1.0