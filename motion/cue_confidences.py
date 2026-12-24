"""
Motion-cue confidences for Phase 2.

Implemented cues
----------------

Flow confidence (paper Equation 1, PDF page 6 / printed page 99742):

    FC = 0.7 * min(1, mean_magnitude / magnitude_threshold(depth))
       + 0.3 * consistency_factor

where:
  - mean_magnitude is the spatial mean of optical-flow vector magnitudes
    over the object's bounding-box ROI,
  - magnitude_threshold(depth) is the depth-adaptive threshold from Table 3,
  - consistency_factor is the fraction of flow vectors whose orientation
    lies within 30 degrees of the dominant flow direction.

The paper does not specify how the "dominant flow direction" is computed.
This module keeps that computation injectable via a `dominant_direction_fn`
argument. The caller supplies a function that returns the dominant
direction as a 2-tuple (dx, dy) given the flattened flow arrays.

Position confidence (paper Equations 2 and 3, PDF page 6 / printed 99742):

    PT = max(1.0, diagonal * sensitivity_factor(d))                (Eq. 2)

    PC = 0.1                                if M < 3.5 and d < 0.1
       = min(1.0, M / PT)                  otherwise                (Eq. 3)

where:
  - M is the movement magnitude (ego-motion-compensated centroid
    displacement, in original-image pixels per frame),
  - diagonal is the Euclidean length of the bounding-box diagonal in
    original-image pixels,
  - sensitivity_factor(d) is a depth-dependent scaling coefficient.

The paper does NOT specify sensitivity_factor(d). This module does not
invent one. The function is injectable via `sensitivity_factor_fn`:
a callable with signature (depth: float) -> float | None, returning a
finite, non-negative float for a valid depth, or None to signal that no
factor is available. Exceptions are caught and treated as unavailable.

Table 3 (paper page 99742) — thresholds used by flow confidence:
    Depth band              Magnitude threshold   Consistency threshold
    d < 0.1                 1.5                   0.6
    0.1 <= d < 0.3          1.1                   0.5
    0.3 <= d <= 0.6         0.7                   0.35
    d > 0.6                 0.5                   0.3

The paper's Equation 1 uses `consistency_factor` directly; no text links
the consistency threshold into the formula. This module returns the
threshold via a helper for diagnostic logging but does NOT gate or scale
the consistency factor with it. This is a deliberate, documented choice.

Engineering decisions (NOT paper-specified):
  - Zero-magnitude flow vectors are counted in the denominator (total
    vectors) but never in the numerator (matching vectors). They have no
    orientation and cannot lie within any angular tolerance of a
    dominant direction.
  - Invalid inputs (None, NaN, Inf, wrong shapes, zero-size arrays,
    negative mean_magnitude, consistency_factor outside [0, 1]) produce
    a result with valid=False and the primary confidence field None.
    Missing values are never replaced with zero.
  - If the injected dominant_direction_fn returns a zero-magnitude
    vector, returns a non-2-tuple, or raises, the consistency factor is
    unavailable and flow confidence is marked invalid.
  - For position confidence: movement < 0, diagonal < 0, non-finite
    values, and any invalid sensitivity-factor return are marked invalid
    via valid=False with a populated reason_invalid.
  - The extremely-close special case for position confidence applies
    when d < 0.1 AND M < 3.5 (both strict). M == 3.5 or d == 0.1 falls
    through to min(1.0, M / PT).

This module does NOT:
  - compute the dominant flow direction itself,
  - estimate depth,
  - fuse cues, apply hysteresis, or classify,
  - read from or write to any CSV.

No import of cv2. No dependency on the pipeline.
"""

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


__all__ = [
    # Flow confidence
    "FlowConfidenceResult",
    "flow_magnitude_threshold",
    "flow_consistency_threshold",
    "compute_consistency_factor",
    "compute_flow_confidence",
    "compute_flow_confidence_from_flow",
    # Position confidence
    "PositionConfidenceResult",
    "compute_position_confidence",
]


# --------------------------------------------------------------------------- #
# Table 3 (paper page 99742)
# --------------------------------------------------------------------------- #
TABLE_3_MAGNITUDE_THRESHOLD = {
    "extremely_close": 1.5,
    "close": 1.1,
    "medium": 0.7,
    "distant": 0.5,
}

TABLE_3_CONSISTENCY_THRESHOLD = {
    "extremely_close": 0.6,
    "close": 0.5,
    "medium": 0.35,
    "distant": 0.3,
}

# Paper Eq. 1 weights (PDF page 6 / printed 99742).
_W_MAGNITUDE = 0.7
_W_CONSISTENCY = 0.3

# Paper: "within 30 degrees of the dominant flow direction".
_DEFAULT_ANGLE_TOLERANCE_DEG = 30.0


# --------------------------------------------------------------------------- #
# Depth band (matches the project's shared convention; see adaptive_fusion).
# --------------------------------------------------------------------------- #
def _depth_band(depth):
    if depth is None:
        return None
    try:
        d = float(depth)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(d):
        return None
    if d < 0.1:
        return "extremely_close"
    if d < 0.3:
        return "close"
    if d <= 0.6:
        return "medium"
    return "distant"


def flow_magnitude_threshold(depth) -> Optional[float]:
    """Table 3 magnitude threshold for the depth band, or None if invalid."""
    band = _depth_band(depth)
    if band is None:
        return None
    return TABLE_3_MAGNITUDE_THRESHOLD[band]


def flow_consistency_threshold(depth) -> Optional[float]:
    """
    Table 3 consistency threshold for the depth band, or None if invalid.

    Diagnostic only. The paper's Equation 1 does not use this value.
    """
    band = _depth_band(depth)
    if band is None:
        return None
    return TABLE_3_CONSISTENCY_THRESHOLD[band]


# --------------------------------------------------------------------------- #
# Shared sanitisation helper
# --------------------------------------------------------------------------- #
def _finite_float(v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


# =========================================================================== #
# Flow confidence (Equation 1)
# =========================================================================== #
@dataclass
class FlowConfidenceResult:
    valid: bool
    flow_confidence: Optional[float]
    mean_magnitude: Optional[float]
    magnitude_threshold: Optional[float]
    consistency_factor: Optional[float]
    consistency_threshold: Optional[float]  # diagnostic only
    magnitude_term: Optional[float]         # 0.7 * min(1, mean/thresh)
    consistency_term: Optional[float]       # 0.3 * consistency_factor
    depth_band: Optional[str]
    reason_invalid: Optional[str]


def _flow_invalid(
    mean_magnitude,
    magnitude_threshold,
    consistency_factor,
    consistency_threshold,
    depth_band,
    reason: str,
) -> FlowConfidenceResult:
    return FlowConfidenceResult(
        valid=False,
        flow_confidence=None,
        mean_magnitude=mean_magnitude,
        magnitude_threshold=magnitude_threshold,
        consistency_factor=consistency_factor,
        consistency_threshold=consistency_threshold,
        magnitude_term=None,
        consistency_term=None,
        depth_band=depth_band,
        reason_invalid=reason,
    )


def compute_consistency_factor(
    flow_x,
    flow_y,
    dominant_direction_fn: Callable,
    angle_tolerance_deg: float = _DEFAULT_ANGLE_TOLERANCE_DEG,
) -> Optional[float]:
    """
    Fraction of flow vectors whose orientation lies within
    `angle_tolerance_deg` of the dominant flow direction.

    flow_x, flow_y
        Sequences or numpy arrays of identical shape. They are flattened
        before use; the caller is expected to pass the ROI flow field.

    dominant_direction_fn
        Callable (flow_x_flat, flow_y_flat) -> (dx, dy). It must return a
        finite 2-tuple. This module never computes the dominant direction
        itself; the definition is the caller's responsibility.

    Returns
    -------
    float in [0, 1], or None if inputs are invalid or the dominant
    direction cannot be determined.
    """
    try:
        fx = np.asarray(flow_x, dtype=np.float64).ravel()
        fy = np.asarray(flow_y, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None

    if fx.shape != fy.shape or fx.size == 0:
        return None

    if not (np.all(np.isfinite(fx)) and np.all(np.isfinite(fy))):
        return None

    try:
        dom = dominant_direction_fn(fx, fy)
    except Exception:
        return None

    if dom is None:
        return None
    try:
        dx_d, dy_d = dom
        dx_d = float(dx_d)
        dy_d = float(dy_d)
    except (TypeError, ValueError):
        return None

    if not (math.isfinite(dx_d) and math.isfinite(dy_d)):
        return None

    dom_norm = math.hypot(dx_d, dy_d)
    if dom_norm < 1e-12:
        return None

    mags = np.hypot(fx, fy)
    nonzero = mags > 1e-12

    cos_tol = math.cos(math.radians(float(angle_tolerance_deg)))

    # Cosine similarity per vector; zero-magnitude vectors never match.
    dot = fx * dx_d + fy * dy_d
    cos_sim = np.zeros_like(fx)
    if nonzero.any():
        cos_sim[nonzero] = dot[nonzero] / (mags[nonzero] * dom_norm)

    matches = nonzero & (cos_sim >= cos_tol)
    return float(matches.sum()) / float(fx.size)


def compute_flow_confidence(
    mean_magnitude,
    consistency_factor,
    depth,
) -> FlowConfidenceResult:
    """
    Compute FC given pre-computed mean magnitude and consistency factor.

    Use `compute_flow_confidence_from_flow` if you would rather derive
    both from a flow field.
    """
    mean = _finite_float(mean_magnitude)
    cons = _finite_float(consistency_factor)
    band = _depth_band(depth)

    # Resolve diagnostic values as far as possible even when invalid,
    # so the caller can log what was present and what was missing.
    thresh = TABLE_3_MAGNITUDE_THRESHOLD[band] if band else None
    cons_thresh = TABLE_3_CONSISTENCY_THRESHOLD[band] if band else None

    if mean is None or mean < 0.0:
        return _flow_invalid(mean, thresh, cons, cons_thresh, band,
                             "mean_magnitude_invalid")
    if cons is None or cons < 0.0 or cons > 1.0:
        return _flow_invalid(mean, thresh, cons, cons_thresh, band,
                             "consistency_factor_invalid")
    if band is None:
        return _flow_invalid(mean, thresh, cons, cons_thresh, band,
                             "depth_invalid")

    magnitude_term = _W_MAGNITUDE * min(1.0, mean / thresh)
    consistency_term = _W_CONSISTENCY * cons
    fc = magnitude_term + consistency_term

    return FlowConfidenceResult(
        valid=True,
        flow_confidence=float(fc),
        mean_magnitude=mean,
        magnitude_threshold=thresh,
        consistency_factor=cons,
        consistency_threshold=cons_thresh,
        magnitude_term=float(magnitude_term),
        consistency_term=float(consistency_term),
        depth_band=band,
        reason_invalid=None,
    )


def compute_flow_confidence_from_flow(
    flow_x,
    flow_y,
    depth,
    dominant_direction_fn: Callable,
    angle_tolerance_deg: float = _DEFAULT_ANGLE_TOLERANCE_DEG,
) -> FlowConfidenceResult:
    """
    Convenience wrapper: derive mean magnitude and consistency factor
    from a flow field, then compute FC.

    See `compute_flow_confidence` for the formula and
    `compute_consistency_factor` for the flow-field requirements.
    """
    try:
        fx = np.asarray(flow_x, dtype=np.float64).ravel()
        fy = np.asarray(flow_y, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return _flow_invalid(None, None, None, None, _depth_band(depth),
                             "flow_invalid")

    if fx.shape != fy.shape or fx.size == 0:
        return _flow_invalid(None, None, None, None, _depth_band(depth),
                             "flow_shape_invalid")

    if not (np.all(np.isfinite(fx)) and np.all(np.isfinite(fy))):
        return _flow_invalid(None, None, None, None, _depth_band(depth),
                             "flow_non_finite")

    mean_mag = float(np.mean(np.hypot(fx, fy)))
    cons = compute_consistency_factor(
        fx, fy, dominant_direction_fn, angle_tolerance_deg
    )
    if cons is None:
        return _flow_invalid(mean_mag, None, None, None, _depth_band(depth),
                             "consistency_factor_unavailable")

    return compute_flow_confidence(mean_mag, cons, depth)


# =========================================================================== #
# Position confidence (Equations 2 and 3)
# =========================================================================== #
_PC_CLOSE_RANGE_DEPTH = 0.1
_PC_CLOSE_RANGE_MOVEMENT = 3.5
_PC_CLOSE_RANGE_FLOOR = 0.1
_PC_THRESHOLD_FLOOR = 1.0


@dataclass
class PositionConfidenceResult:
    valid: bool
    position_confidence: Optional[float]
    movement: Optional[float]
    position_threshold: Optional[float]
    bbox_diagonal: Optional[float]
    sensitivity_factor: Optional[float]
    depth: Optional[float]
    depth_band: Optional[str]
    close_range_floor_applied: bool
    reason_invalid: Optional[str]


def _pc_invalid(
    movement,
    position_threshold,
    bbox_diagonal,
    sensitivity_factor,
    depth,
    reason: str,
) -> PositionConfidenceResult:
    return PositionConfidenceResult(
        valid=False,
        position_confidence=None,
        movement=movement,
        position_threshold=position_threshold,
        bbox_diagonal=bbox_diagonal,
        sensitivity_factor=sensitivity_factor,
        depth=depth,
        depth_band=_depth_band(depth) if depth is not None else None,
        close_range_floor_applied=False,
        reason_invalid=reason,
    )


def _call_sensitivity_factor(sensitivity_factor_fn, depth):
    """
    Invoke the injected sensitivity factor under the documented contract.

    Returns
    -------
    (value, error_reason)
        value is a non-negative finite float, or None on failure.
        error_reason is one of:
            None                                (success)
            "sensitivity_factor_fn_missing"
            "sensitivity_factor_invalid"
    """
    if sensitivity_factor_fn is None:
        return None, "sensitivity_factor_fn_missing"
    try:
        raw = sensitivity_factor_fn(depth)
    except Exception:
        return None, "sensitivity_factor_invalid"

    if raw is None:
        return None, "sensitivity_factor_invalid"
    try:
        f = float(raw)
    except (TypeError, ValueError):
        return None, "sensitivity_factor_invalid"
    if not math.isfinite(f) or f < 0.0:
        return None, "sensitivity_factor_invalid"
    return f, None


def compute_position_confidence(
    movement,
    bbox_diagonal,
    depth,
    sensitivity_factor_fn: Optional[Callable] = None,
) -> PositionConfidenceResult:
    """
    Position confidence per the paper's Equations 2 and 3.

    Parameters
    ----------
    movement : float >= 0
        Movement magnitude M, in original-image pixels. This is the
        ego-motion-compensated centroid displacement magnitude.
    bbox_diagonal : float >= 0
        Euclidean length of the object's bounding-box diagonal, in
        original-image pixels.
    depth : float in [0, 1]
        Estimated object depth, per the project's depth convention.
    sensitivity_factor_fn : callable, optional
        Callable with signature (depth: float) -> float | None. See module
        docstring for the full contract.

    Returns
    -------
    PositionConfidenceResult
    """
    # ---- Sanitise numeric inputs -----------------------------------------
    mv = _finite_float(movement)
    if mv is None or mv < 0.0:
        return _pc_invalid(mv, None, None, None, _finite_float(depth),
                           "movement_invalid")

    diag = _finite_float(bbox_diagonal)
    if diag is None or diag < 0.0:
        return _pc_invalid(mv, None, diag, None, _finite_float(depth),
                           "bbox_diagonal_invalid")

    depth_val = _finite_float(depth)
    if depth_val is None:
        return _pc_invalid(mv, None, diag, None, None, "depth_invalid")

    # ---- Sensitivity factor (injected) -----------------------------------
    sens, reason = _call_sensitivity_factor(sensitivity_factor_fn, depth_val)
    if reason is not None:
        return _pc_invalid(mv, None, diag, sens, depth_val, reason)

    # ---- Eq. 2: position threshold ---------------------------------------
    pt_raw = diag * sens
    pt = max(_PC_THRESHOLD_FLOOR, pt_raw)

    # ---- Eq. 3: position confidence --------------------------------------
    close_range = (
        depth_val < _PC_CLOSE_RANGE_DEPTH
        and mv < _PC_CLOSE_RANGE_MOVEMENT
    )

    if close_range:
        pc = _PC_CLOSE_RANGE_FLOOR
        floor_applied = True
    else:
        pc = min(1.0, mv / pt)
        floor_applied = False

    # Clamp to [0, 1] (mathematically already in range, but explicit).
    pc = max(0.0, min(1.0, pc))

    return PositionConfidenceResult(
        valid=True,
        position_confidence=float(pc),
        movement=mv,
        position_threshold=float(pt),
        bbox_diagonal=float(diag),
        sensitivity_factor=float(sens),
        depth=float(depth_val),
        depth_band=_depth_band(depth_val),
        close_range_floor_applied=bool(floor_applied),
        reason_invalid=None,
    )