"""
Parallax compensation for tracked objects (paper Algorithm 2, page 99744).

For one object on one frame:

    1. observed         = current_centroid - previous_centroid
    2. camera_part      = H @ previous_centroid - previous_centroid  (if H valid)
                          or CameraMotionResult.camera_translation    (fallback)
    3. scaled_camera    = parallax_factor(depth) * camera_part
    4. compensated      = observed - scaled_camera

Homography is used when available and takes precedence over the translation
fallback. The two are NEVER added together. If neither yields a usable
camera displacement, the result is marked valid=False and compensated_* is
None.

Paper parallax factor (Algorithm 2):
    d < 0.1            -> 0.95
    0.1 <= d < 0.3     -> 0.85
    0.3 <= d <= 0.6    -> 0.75
    d > 0.6            -> 1.0 - 0.3*d

Verified from the actual CameraMotionEstimator implementation:
    - cv2.findHomography(prev_pts, curr_pts) returns H such that
      H @ previous_point ≈ current_point. This module projects the
      previous centroid through H in that direction.
    - CameraMotionResult.camera_translation is the image-space displacement
      (current_background - previous_background), the same convention
      ObjectMotionEstimator already uses for its compensation formula.

This module is standalone. It does not integrate with main.py, does not
modify MotionCueTracker, does not import cv2, and does not compute any cue
confidence, fusion, or hysteresis.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import math

import numpy as np


__all__ = [
    "ParallaxResult",
    "parallax_factor",
    "project_previous_centroid",
    "compensate",
]


# --------------------------------------------------------------------------- #
# Paper-specified parallax factors (Algorithm 2)
# --------------------------------------------------------------------------- #
_FACTOR_EXTREMELY_CLOSE = 0.95   # d < 0.1
_FACTOR_CLOSE = 0.85             # 0.1 <= d < 0.3
_FACTOR_MEDIUM = 0.75            # 0.3 <= d <= 0.6
# d > 0.6: 1.0 - 0.3 * d


def parallax_factor(depth: Optional[float]) -> Optional[float]:
    """
    Depth-adaptive parallax factor per Algorithm 2.

    Returns None when depth is None, non-numeric, or non-finite.
    Otherwise returns the factor for the depth's band, using the paper's
    boundaries exactly (medium band upper bound is inclusive at d = 0.6).
    """
    if depth is None:
        return None
    try:
        d = float(depth)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(d):
        return None
    if d < 0.1:
        return _FACTOR_EXTREMELY_CLOSE
    if d < 0.3:
        return _FACTOR_CLOSE
    if d <= 0.6:
        return _FACTOR_MEDIUM
    return 1.0 - 0.3 * d


# --------------------------------------------------------------------------- #
# Result type
# --------------------------------------------------------------------------- #
@dataclass
class ParallaxResult:
    valid: bool
    method: str                            # "homography" | "translation" | "invalid"
    parallax_factor: Optional[float]
    observed_dx: Optional[float]
    observed_dy: Optional[float]
    camera_dx: Optional[float]             # camera part, before scaling
    camera_dy: Optional[float]
    scaled_camera_dx: Optional[float]      # factor * camera part
    scaled_camera_dy: Optional[float]
    compensated_dx: Optional[float]        # observed - scaled camera part
    compensated_dy: Optional[float]


# --------------------------------------------------------------------------- #
# Homography projection
# --------------------------------------------------------------------------- #
def project_previous_centroid(
    homography,
    previous_centroid: Tuple[float, float],
) -> Optional[Tuple[float, float]]:
    """
    Project a previous-frame centroid through H to its camera-predicted
    current-frame position.

    Direction: H is assumed to map previous-frame points to current-frame
    points, per cv2.findHomography(prev_pts, curr_pts).

    Returns None on non-finite inputs, malformed H, or a degenerate
    projection (w near 0 or non-finite result).
    """
    if homography is None or previous_centroid is None:
        return None

    try:
        px, py = previous_centroid
        px = float(px)
        py = float(py)
    except (TypeError, ValueError):
        return None

    if not (math.isfinite(px) and math.isfinite(py)):
        return None

    try:
        H = np.asarray(homography, dtype=np.float64)
    except (TypeError, ValueError):
        return None

    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None

    try:
        q = H @ np.array([px, py, 1.0], dtype=np.float64)
    except (ValueError, np.linalg.LinAlgError):
        return None

    w = float(q[2])
    if not math.isfinite(w) or abs(w) < 1e-12:
        return None

    x = float(q[0] / w)
    y = float(q[1] / w)
    if not (math.isfinite(x) and math.isfinite(y)):
        return None

    return (x, y)


# --------------------------------------------------------------------------- #
# Compensation entry point
# --------------------------------------------------------------------------- #
def compensate(
    previous_centroid,
    current_centroid,
    depth,
    camera_motion_result,
    max_warp_px: Optional[float] = None,
) -> ParallaxResult:
    """
    Parallax-compensated centroid displacement for one object.

    Parameters
    ----------
    previous_centroid : (px, py)
    current_centroid  : (cx, cy)
    depth             : float in [0, 1] per the project's depth convention
    camera_motion_result : CameraMotionResult with .valid, .homography,
                           .camera_translation (may be None)
    max_warp_px : optional engineering guard (NOT a paper parameter).
        If set to a non-negative finite number and the homography-projected
        displacement magnitude exceeds it, the projection is discarded and
        the translation fallback is used. Default None (no guard).

    Returns
    -------
    ParallaxResult
    """
    # -------- Sanitize centroids --------
    prev = _sanitize_point(previous_centroid)
    curr = _sanitize_point(current_centroid)

    if prev is None or curr is None:
        return _invalid_result(
            parallax_factor=None,
            observed_dx=None, observed_dy=None,
        )

    observed_dx = curr[0] - prev[0]
    observed_dy = curr[1] - prev[1]

    # -------- Parallax factor --------
    factor = parallax_factor(depth)
    if factor is None:
        return _invalid_result(
            parallax_factor=None,
            observed_dx=observed_dx, observed_dy=observed_dy,
        )

    # -------- Camera motion gate --------
    if camera_motion_result is None or not bool(
        getattr(camera_motion_result, "valid", False)
    ):
        return _invalid_result(
            parallax_factor=factor,
            observed_dx=observed_dx, observed_dy=observed_dy,
        )

    # -------- Camera-induced displacement --------
    camera_dx = None
    camera_dy = None
    method = "invalid"

    # 1. Homography (takes precedence)
    H = getattr(camera_motion_result, "homography", None)
    if H is not None:
        projected = project_previous_centroid(H, prev)
        if projected is not None:
            dx = projected[0] - prev[0]
            dy = projected[1] - prev[1]
            accept = True
            if (
                max_warp_px is not None
                and isinstance(max_warp_px, (int, float))
                and math.isfinite(max_warp_px)
                and max_warp_px >= 0
                and math.hypot(dx, dy) > max_warp_px
            ):
                accept = False
            if accept:
                camera_dx = dx
                camera_dy = dy
                method = "homography"

    # 2. Translation fallback (only when homography did not produce a result)
    if camera_dx is None:
        translation = getattr(camera_motion_result, "camera_translation", None)
        if translation is not None:
            try:
                tx, ty = translation
                tx = float(tx)
                ty = float(ty)
                if math.isfinite(tx) and math.isfinite(ty):
                    camera_dx = tx
                    camera_dy = ty
                    method = "translation"
            except (TypeError, ValueError):
                pass

    if camera_dx is None or camera_dy is None:
        return _invalid_result(
            parallax_factor=factor,
            observed_dx=observed_dx, observed_dy=observed_dy,
        )

    scaled_dx = factor * camera_dx
    scaled_dy = factor * camera_dy

    return ParallaxResult(
        valid=True,
        method=method,
        parallax_factor=factor,
        observed_dx=observed_dx,
        observed_dy=observed_dy,
        camera_dx=camera_dx,
        camera_dy=camera_dy,
        scaled_camera_dx=scaled_dx,
        scaled_camera_dy=scaled_dy,
        compensated_dx=observed_dx - scaled_dx,
        compensated_dy=observed_dy - scaled_dy,
    )


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #
def _sanitize_point(point) -> Optional[Tuple[float, float]]:
    if point is None:
        return None
    try:
        x, y = point
    except (TypeError, ValueError):
        return None
    try:
        xf = float(x)
        yf = float(y)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(xf) and math.isfinite(yf)):
        return None
    return (xf, yf)


def _invalid_result(parallax_factor, observed_dx, observed_dy) -> ParallaxResult:
    return ParallaxResult(
        valid=False,
        method="invalid",
        parallax_factor=parallax_factor,
        observed_dx=observed_dx,
        observed_dy=observed_dy,
        camera_dx=None,
        camera_dy=None,
        scaled_camera_dx=None,
        scaled_camera_dy=None,
        compensated_dx=None,
        compensated_dy=None,
    )