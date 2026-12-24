"""
Depth-adaptive weighted fusion of motion cue confidences.

Weights: Table 4 (paper page 99743).
Close-range penalty: fused confidence x 0.7 when depth < 0.1.

Fusion policy (engineering decision, NOT paper-specified):
  - At least `min_available_cues` cues must be available (default 3).
  - Cues listed in `required_cues` must be present (default: flow, position).
  - Available-cue weights are renormalized to sum to 1 before fusion.
  - Otherwise fusion_available=False and fused_confidence=NaN.

A cue is "available" iff its value is a finite float. Zero is a valid
measurement and is NOT treated as missing. Missing values are NaN and are
never replaced with zero.
"""

import math
from dataclasses import dataclass, field


__all__ = [
    "CUE_NAMES",
    "TABLE_4_WEIGHTS",
    "depth_bin",
    "fuse_confidences",
    "FusionResult",
]


CUE_NAMES = ("flow", "position", "trajectory", "appearance", "size")

TABLE_4_WEIGHTS = {
    "extremely_close": {"flow": 0.40, "position": 0.25, "trajectory": 0.20, "appearance": 0.10, "size": 0.05},
    "close":           {"flow": 0.35, "position": 0.30, "trajectory": 0.20, "appearance": 0.10, "size": 0.05},
    "medium":          {"flow": 0.30, "position": 0.25, "trajectory": 0.30, "appearance": 0.10, "size": 0.05},
    "distant":         {"flow": 0.25, "position": 0.20, "trajectory": 0.35, "appearance": 0.10, "size": 0.10},
}

CLOSE_RANGE_PENALTY = 0.7
CLOSE_RANGE_DEPTH = 0.1


def depth_bin(depth):
    """
    Return the depth-bin name, or None if depth is NaN/Inf.

    Bin rules (Tables 3, 4, 6):
        d <  0.1        -> "extremely_close"
        0.1 <= d < 0.3  -> "close"
        0.3 <= d <= 0.6 -> "medium"
        d >  0.6        -> "distant"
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
        return "extremely_close"
    if d < 0.3:
        return "close"
    if d <= 0.6:
        return "medium"
    return "distant"


@dataclass
class FusionResult:
    fused_confidence: float
    fusion_available: bool
    close_range_penalty_applied: bool
    depth_bin: str
    effective_weights: dict = field(default_factory=dict)
    unavailable_cues: list = field(default_factory=list)


def _finite_or_nan(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(f):
        return float("nan")
    return f


def fuse_confidences(
    cue_confidences,
    depth,
    min_available_cues=3,
    required_cues=("flow", "position"),
):
    """
    Parameters
    ----------
    cue_confidences : mapping cue_name -> float. Missing cues may be absent
        from the mapping or set to NaN. Values in [0,1] are clamped to [0,1].
    depth : float in [0,1]; NaN makes fusion unavailable.
    min_available_cues : int >= 1
    required_cues : tuple of cue names that must be present

    Returns
    -------
    FusionResult
    """
    bin_name = depth_bin(depth)

    # Depth unavailable -> fusion unavailable, but report the depth bin as None.
    if bin_name is None:
        unavailable_all = list(CUE_NAMES)
        return FusionResult(
            fused_confidence=float("nan"),
            fusion_available=False,
            close_range_penalty_applied=False,
            depth_bin=None,
            effective_weights={},
            unavailable_cues=unavailable_all,
        )

    weights = TABLE_4_WEIGHTS[bin_name]

    # Classify cues into available / unavailable.
    available = {}
    unavailable = []
    for cue in CUE_NAMES:
        raw = cue_confidences.get(cue, float("nan")) if cue_confidences else float("nan")
        v = _finite_or_nan(raw)
        if math.isfinite(v):
            available[cue] = max(0.0, min(1.0, v))
        else:
            unavailable.append(cue)

    def _unavailable_result():
        return FusionResult(
            fused_confidence=float("nan"),
            fusion_available=False,
            close_range_penalty_applied=False,
            depth_bin=bin_name,
            effective_weights={},
            unavailable_cues=unavailable,
        )

    if len(available) < int(min_available_cues):
        return _unavailable_result()

    for req in required_cues:
        if req not in available:
            return _unavailable_result()

    raw_weights = {cue: weights[cue] for cue in available}
    total_w = sum(raw_weights.values())
    if total_w <= 0:
        return _unavailable_result()

    effective = {cue: w / total_w for cue, w in raw_weights.items()}

    fused = sum(effective[cue] * available[cue] for cue in available)

    close_range = bin_name == "extremely_close"
    if close_range:
        fused *= CLOSE_RANGE_PENALTY

    fused = max(0.0, min(1.0, fused))

    return FusionResult(
        fused_confidence=float(fused),
        fusion_available=True,
        close_range_penalty_applied=bool(close_range),
        depth_bin=bin_name,
        effective_weights=effective,
        unavailable_cues=unavailable,
    )