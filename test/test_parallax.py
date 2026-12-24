"""
Focused unit tests for the parallax-compensation module (Algorithm 2).

Covers:
  - parallax-factor bands and exact boundaries,
  - homography-based compensation with a known transform,
  - translation fallback when the homography is missing or degenerate,
  - homography precedence over translation,
  - invalid camera motion producing an explicitly invalid result,
  - stationary and moving objects with camera motion,
  - malformed, missing, or non-finite inputs,
  - homography direction (previous frame -> current frame).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

try:
    from motion.camera_motion import CameraMotionResult
    from motion.parallax import (
        ParallaxResult,
        compensate,
        parallax_factor,
        project_previous_centroid,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from motion.camera_motion import CameraMotionResult
    from motion.parallax import (
        ParallaxResult,
        compensate,
        parallax_factor,
        project_previous_centroid,
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _cmr(valid=True, H=None, translation=None):
    """Construct a real CameraMotionResult with the requested fields."""
    return CameraMotionResult(
        valid=valid,
        homography=H,
        camera_translation=translation,
    )


H_TRANSLATION = np.array([[1.0, 0.0, 3.0],
                          [0.0, 1.0, 2.0],
                          [0.0, 0.0, 1.0]])

H_IDENTITY = np.eye(3, dtype=np.float64)


# --------------------------------------------------------------------------- #
# 1. Parallax-factor bands and boundaries
# --------------------------------------------------------------------------- #
def test_parallax_factor_extremely_close_band():
    for d in (0.0, 0.05, 0.099):
        assert parallax_factor(d) == pytest.approx(0.95)


def test_parallax_factor_close_band():
    for d in (0.1, 0.2, 0.299):
        assert parallax_factor(d) == pytest.approx(0.85)


def test_parallax_factor_medium_band():
    for d in (0.3, 0.45, 0.6):
        assert parallax_factor(d) == pytest.approx(0.75)


def test_parallax_factor_distant_band():
    for d in (0.61, 0.8, 1.0):
        assert parallax_factor(d) == pytest.approx(1.0 - 0.3 * d)


def test_parallax_factor_boundary_at_0_1_is_close_band():
    # 0.1 is NOT < 0.1; it belongs to the close band.
    assert parallax_factor(0.1) == pytest.approx(0.85)


def test_parallax_factor_boundary_at_0_3_is_medium_band():
    assert parallax_factor(0.3) == pytest.approx(0.75)


def test_parallax_factor_boundary_at_0_6_is_medium_band_inclusive():
    assert parallax_factor(0.6) == pytest.approx(0.75)
    # Just above 0.6 switches to the linear formula.
    assert parallax_factor(0.60001) == pytest.approx(1.0 - 0.3 * 0.60001)


def test_parallax_factor_invalid_depth_returns_none():
    assert parallax_factor(None) is None
    assert parallax_factor(float("nan")) is None
    assert parallax_factor(float("inf")) is None
    assert parallax_factor("abc") is None


# --------------------------------------------------------------------------- #
# 2. Homography projection direction
# --------------------------------------------------------------------------- #
def test_project_previous_centroid_uses_prev_to_curr_convention():
    projected = project_previous_centroid(H_TRANSLATION, (100.0, 100.0))
    assert projected is not None
    # H_TRANSLATION maps (100, 100) -> (103, 102).
    assert projected[0] == pytest.approx(103.0)
    assert projected[1] == pytest.approx(102.0)


def test_project_returns_none_for_missing_or_malformed_homography():
    assert project_previous_centroid(None, (1.0, 1.0)) is None
    assert project_previous_centroid(np.eye(2), (1.0, 1.0)) is None
    assert project_previous_centroid("abc", (1.0, 1.0)) is None


def test_project_returns_none_for_degenerate_homography():
    # The third row makes w = 0 for any input.
    H = np.array([[1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0]])
    assert project_previous_centroid(H, (10.0, 10.0)) is None


def test_project_returns_none_for_non_finite_homography():
    H = np.array([[1.0, 0.0, float("nan")],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]])
    assert project_previous_centroid(H, (10.0, 10.0)) is None


def test_project_returns_none_for_invalid_centroid():
    assert project_previous_centroid(H_IDENTITY, None) is None
    assert project_previous_centroid(H_IDENTITY, (float("nan"), 0.0)) is None
    assert project_previous_centroid(H_IDENTITY, (1.0,)) is None


# --------------------------------------------------------------------------- #
# 3. Homography-based compensation with known transform
# --------------------------------------------------------------------------- #
def test_identity_homography_produces_zero_camera_part():
    res = compensate(
        previous_centroid=(100.0, 100.0),
        current_centroid=(110.0, 103.0),
        depth=0.05,
        camera_motion_result=_cmr(
            valid=True, H=H_IDENTITY, translation=(999.0, 999.0)
        ),
    )
    assert res.valid is True
    assert res.method == "homography"
    assert res.camera_dx == pytest.approx(0.0)
    assert res.camera_dy == pytest.approx(0.0)
    assert res.scaled_camera_dx == pytest.approx(0.0)
    assert res.scaled_camera_dy == pytest.approx(0.0)
    assert res.compensated_dx == pytest.approx(10.0)
    assert res.compensated_dy == pytest.approx(3.0)


def test_homography_translation_applied_with_factor():
    res = compensate(
        previous_centroid=(100.0, 100.0),
        current_centroid=(110.0, 103.0),
        depth=0.05,                       # factor 0.95
        camera_motion_result=_cmr(valid=True, H=H_TRANSLATION),
    )
    assert res.valid is True
    assert res.method == "homography"
    assert res.parallax_factor == pytest.approx(0.95)
    assert res.camera_dx == pytest.approx(3.0)
    assert res.camera_dy == pytest.approx(2.0)
    assert res.scaled_camera_dx == pytest.approx(2.85)
    assert res.scaled_camera_dy == pytest.approx(1.9)
    assert res.compensated_dx == pytest.approx(10.0 - 2.85)
    assert res.compensated_dy == pytest.approx(3.0 - 1.9)


def test_homography_takes_precedence_over_translation():
    # If translation were used, camera_dx would be 500.
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(10.0, 10.0),
        depth=0.05,
        camera_motion_result=_cmr(
            valid=True, H=H_TRANSLATION, translation=(500.0, 500.0)
        ),
    )
    assert res.method == "homography"
    assert res.camera_dx == pytest.approx(3.0)
    assert res.camera_dy == pytest.approx(2.0)
    # The translation value must not appear anywhere.
    assert res.scaled_camera_dx == pytest.approx(0.95 * 3.0)
    assert res.scaled_camera_dy == pytest.approx(0.95 * 2.0)


# --------------------------------------------------------------------------- #
# 4. Translation fallback
# --------------------------------------------------------------------------- #
def test_translation_fallback_when_homography_missing():
    res = compensate(
        previous_centroid=(100.0, 100.0),
        current_centroid=(110.0, 103.0),
        depth=0.05,                       # factor 0.95
        camera_motion_result=_cmr(
            valid=True, H=None, translation=(3.0, 2.0)
        ),
    )
    assert res.valid is True
    assert res.method == "translation"
    assert res.camera_dx == pytest.approx(3.0)
    assert res.camera_dy == pytest.approx(2.0)
    assert res.compensated_dx == pytest.approx(10.0 - 2.85)
    assert res.compensated_dy == pytest.approx(3.0 - 1.9)


def test_degenerate_homography_falls_back_to_translation():
    H = np.array([[1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0]])  # w = 0
    res = compensate(
        previous_centroid=(100.0, 100.0),
        current_centroid=(110.0, 105.0),
        depth=0.05,
        camera_motion_result=_cmr(
            valid=True, H=H, translation=(3.0, 2.0)
        ),
    )
    assert res.valid is True
    assert res.method == "translation"


def test_malformed_homography_falls_back_to_translation():
    H = np.eye(2)  # wrong shape
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(10.0, 10.0),
        depth=0.05,
        camera_motion_result=_cmr(
            valid=True, H=H, translation=(3.0, 2.0)
        ),
    )
    assert res.method == "translation"


def test_nan_homography_falls_back_to_translation():
    H = np.array([[1.0, 0.0, float("nan")],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0]])
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(10.0, 10.0),
        depth=0.05,
        camera_motion_result=_cmr(
            valid=True, H=H, translation=(3.0, 2.0)
        ),
    )
    assert res.method == "translation"


# --------------------------------------------------------------------------- #
# 5. Invalid camera motion
# --------------------------------------------------------------------------- #
def test_invalid_camera_motion_yields_invalid_result():
    res = compensate(
        previous_centroid=(100.0, 100.0),
        current_centroid=(110.0, 103.0),
        depth=0.05,
        camera_motion_result=_cmr(
            valid=False, H=None, translation=None
        ),
    )
    assert res.valid is False
    assert res.method == "invalid"
    assert res.parallax_factor == pytest.approx(0.95)
    # Observed values are still reported.
    assert res.observed_dx == pytest.approx(10.0)
    assert res.observed_dy == pytest.approx(3.0)
    # No compensation is computed.
    assert res.compensated_dx is None
    assert res.compensated_dy is None
    assert res.camera_dx is None


def test_valid_camera_motion_without_any_displacement_is_invalid():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(1.0, 1.0),
        depth=0.2,
        camera_motion_result=_cmr(valid=True, H=None, translation=None),
    )
    assert res.valid is False
    assert res.method == "invalid"


def test_none_camera_motion_result_is_invalid():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(1.0, 1.0),
        depth=0.2,
        camera_motion_result=None,
    )
    assert res.valid is False


# --------------------------------------------------------------------------- #
# 6. Factor boundaries applied to compensation
# --------------------------------------------------------------------------- #
def test_factor_applied_at_0_1_boundary():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(2.0, 0.0),
        depth=0.1,                       # factor 0.85
        camera_motion_result=_cmr(valid=True, translation=(2.0, 0.0)),
    )
    assert res.parallax_factor == pytest.approx(0.85)
    assert res.compensated_dx == pytest.approx(2.0 - 0.85 * 2.0)
    assert res.compensated_dy == pytest.approx(0.0)


def test_factor_applied_at_0_3_boundary():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(2.0, 0.0),
        depth=0.3,                       # factor 0.75
        camera_motion_result=_cmr(valid=True, translation=(2.0, 0.0)),
    )
    assert res.parallax_factor == pytest.approx(0.75)
    assert res.compensated_dx == pytest.approx(2.0 - 0.75 * 2.0)


def test_factor_applied_at_0_6_inclusive_boundary():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(2.0, 0.0),
        depth=0.6,                       # factor 0.75 (inclusive upper)
        camera_motion_result=_cmr(valid=True, translation=(2.0, 0.0)),
    )
    assert res.parallax_factor == pytest.approx(0.75)


def test_factor_distant_branch_applied():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(2.0, 0.0),
        depth=0.8,                       # factor 0.76
        camera_motion_result=_cmr(valid=True, translation=(2.0, 0.0)),
    )
    assert res.parallax_factor == pytest.approx(1.0 - 0.3 * 0.8)
    assert res.compensated_dx == pytest.approx(2.0 - (1.0 - 0.3 * 0.8) * 2.0)


# --------------------------------------------------------------------------- #
# 7. Stationary and moving objects
# --------------------------------------------------------------------------- #
def test_stationary_object_with_camera_motion():
    # Object centroid unchanged in image; camera translates by (5, 5).
    res = compensate(
        previous_centroid=(100.0, 100.0),
        current_centroid=(100.0, 100.0),
        depth=0.05,                      # factor 0.95
        camera_motion_result=_cmr(valid=True, translation=(5.0, 5.0)),
    )
    assert res.valid is True
    assert res.observed_dx == pytest.approx(0.0)
    assert res.observed_dy == pytest.approx(0.0)
    # Compensated equals -(scaled camera part).
    assert res.compensated_dx == pytest.approx(-4.75)
    assert res.compensated_dy == pytest.approx(-4.75)


def test_moving_object_same_direction_as_camera():
    res = compensate(
        previous_centroid=(100.0, 100.0),
        current_centroid=(110.0, 110.0),
        depth=0.05,
        camera_motion_result=_cmr(valid=True, translation=(5.0, 5.0)),
    )
    assert res.compensated_dx == pytest.approx(10.0 - 4.75)
    assert res.compensated_dy == pytest.approx(10.0 - 4.75)


def test_moving_object_opposite_direction_from_camera():
    res = compensate(
        previous_centroid=(100.0, 100.0),
        current_centroid=(90.0, 95.0),
        depth=0.05,
        camera_motion_result=_cmr(valid=True, translation=(5.0, 5.0)),
    )
    assert res.observed_dx == pytest.approx(-10.0)
    assert res.observed_dy == pytest.approx(-5.0)
    assert res.compensated_dx == pytest.approx(-10.0 - 4.75)
    assert res.compensated_dy == pytest.approx(-5.0 - 4.75)


# --------------------------------------------------------------------------- #
# 8. Malformed / non-finite inputs
# --------------------------------------------------------------------------- #
def test_nan_previous_centroid_yields_invalid_result():
    res = compensate(
        previous_centroid=(float("nan"), 0.0),
        current_centroid=(1.0, 1.0),
        depth=0.1,
        camera_motion_result=_cmr(valid=True, translation=(1.0, 0.0)),
    )
    assert res.valid is False
    assert res.observed_dx is None


def test_inf_current_centroid_yields_invalid_result():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(float("inf"), 1.0),
        depth=0.1,
        camera_motion_result=_cmr(valid=True, translation=(1.0, 0.0)),
    )
    assert res.valid is False


def test_none_centroid_yields_invalid_result():
    res = compensate(
        previous_centroid=None,
        current_centroid=(1.0, 1.0),
        depth=0.1,
        camera_motion_result=_cmr(valid=True, translation=(1.0, 0.0)),
    )
    assert res.valid is False


def test_malformed_centroid_yields_invalid_result():
    res = compensate(
        previous_centroid=(1.0,),
        current_centroid=(1.0, 1.0),
        depth=0.1,
        camera_motion_result=_cmr(valid=True, translation=(1.0, 0.0)),
    )
    assert res.valid is False


def test_nan_depth_yields_invalid_result():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(1.0, 1.0),
        depth=float("nan"),
        camera_motion_result=_cmr(valid=True, translation=(1.0, 0.0)),
    )
    assert res.valid is False
    assert res.parallax_factor is None


def test_none_depth_yields_invalid_result():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(1.0, 1.0),
        depth=None,
        camera_motion_result=_cmr(valid=True, translation=(1.0, 0.0)),
    )
    assert res.valid is False
    assert res.parallax_factor is None


def test_nan_translation_with_no_homography_is_invalid():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(1.0, 1.0),
        depth=0.05,
        camera_motion_result=_cmr(
            valid=True, H=None, translation=(float("nan"), 1.0)
        ),
    )
    assert res.valid is False


# --------------------------------------------------------------------------- #
# 9. Optional max_warp_px guard
# --------------------------------------------------------------------------- #
def test_max_warp_guard_rejects_oversized_projection():
    # H projects (0,0) to (1000, 0): absurd displacement.
    H_big = np.array([[1.0, 0.0, 1000.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(10.0, 10.0),
        depth=0.05,
        camera_motion_result=_cmr(
            valid=True, H=H_big, translation=(3.0, 2.0)
        ),
        max_warp_px=100.0,
    )
    # Fell back to translation.
    assert res.valid is True
    assert res.method == "translation"


def test_max_warp_guard_accepts_small_projection():
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(10.0, 10.0),
        depth=0.05,
        camera_motion_result=_cmr(
            valid=True, H=H_TRANSLATION, translation=(999.0, 999.0)
        ),
        max_warp_px=100.0,
    )
    assert res.method == "homography"


def test_max_warp_guard_none_is_no_guard():
    H_big = np.array([[1.0, 0.0, 1000.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
    res = compensate(
        previous_centroid=(0.0, 0.0),
        current_centroid=(10.0, 10.0),
        depth=0.05,
        camera_motion_result=_cmr(valid=True, H=H_big),
        max_warp_px=None,
    )
    assert res.method == "homography"