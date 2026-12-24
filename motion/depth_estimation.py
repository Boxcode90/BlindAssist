"""
Heuristic depth estimation from bounding-box size and vertical position.

Formula (paper-specified):
    area_ratio = bbox_area / frame_area
    size_cue = 1 - min(1, area_ratio * 30)
    position_cue = 1 - (y2 / frame_height)
    depth = clamp(0.6 * size_cue + 0.4 * position_cue, 0, 1)

Returns a float in [0, 1], or NaN if inputs are invalid.
"""

import math


__all__ = ["estimate_depth"]


def estimate_depth(bbox, frame_width, frame_height):
    """
    Parameters
    ----------
    bbox : sequence of 4 numbers (x1, y1, x2, y2)
    frame_width, frame_height : positive integers

    Returns
    -------
    float in [0, 1], or NaN if the inputs cannot produce a valid depth.
    """
    if frame_width is None or frame_height is None:
        return float("nan")
    try:
        fw = float(frame_width)
        fh = float(frame_height)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(fw) or not math.isfinite(fh) or fw <= 0 or fh <= 0:
        return float("nan")

    if bbox is None:
        return float("nan")
    try:
        x1, y1, x2, y2 = bbox
    except (TypeError, ValueError):
        return float("nan")

    for v in (x1, y1, x2, y2):
        try:
            if not math.isfinite(float(v)):
                return float("nan")
        except (TypeError, ValueError):
            return float("nan")

    bbox_w = max(0.0, float(x2) - float(x1))
    bbox_h = max(0.0, float(y2) - float(y1))
    bbox_area = bbox_w * bbox_h
    frame_area = fw * fh

    area_ratio = bbox_area / frame_area
    size_cue = 1.0 - min(1.0, area_ratio * 30.0)
    position_cue = 1.0 - (float(y2) / fh)

    depth = 0.6 * size_cue + 0.4 * position_cue
    return float(min(1.0, max(0.0, depth)))