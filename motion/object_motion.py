from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math

import numpy as np


@dataclass
class ObjectMotionResult:
    track_id: int
    class_name: str
    frame_index: int
    timestamp: float
    previous_centroid: Tuple[float, float]
    current_centroid: Tuple[float, float]
    observed_dx: float
    observed_dy: float
    observed_speed: float
    camera_dx: Optional[float]
    camera_dy: Optional[float]
    compensated_dx: Optional[float]
    compensated_dy: Optional[float]
    compensated_speed: Optional[float]
    camera_compensation_valid: bool


class ObjectMotionEstimator:
    """
    Estimate per-track image displacement after camera-motion compensation.

    If a valid homography is available, project the previous centroid into
    the current frame and measure the residual. This handles global
    perspective changes better than subtracting one global translation.
    It still cannot remove depth-dependent parallax for a translating camera.

    Falls back to translation-only compensation when a valid camera result
    has no usable homography. Invalid camera estimates produce None values;
    they are never converted to zero motion.
    """

    def __init__(self, max_age_frames: int = 30):
        self.max_age_frames = int(max_age_frames)
        self._previous: Dict[int, Tuple[float, float, int]] = {}

    @staticmethod
    def _project_point(homography, point):
        try:
            H = np.asarray(homography, dtype=np.float64)
            if H.shape != (3, 3) or not np.isfinite(H).all():
                return None
            x, y = float(point[0]), float(point[1])
            p = H @ np.array([x, y, 1.0], dtype=np.float64)
            if not np.isfinite(p).all() or abs(float(p[2])) < 1e-9:
                return None
            projected = (float(p[0] / p[2]), float(p[1] / p[2]))
            if not all(math.isfinite(v) for v in projected):
                return None
            return projected
        except (TypeError, ValueError, IndexError):
            return None

    def update(self, tracked_objects, camera_motion_result) -> List[ObjectMotionResult]:
        results: List[ObjectMotionResult] = []

        for obj in tracked_objects:
            tid = int(obj.track_id)
            cx, cy = map(float, obj.centroid)

            previous = self._previous.get(tid)
            if previous is not None:
                prev_cx, prev_cy, prev_frame = previous
                if prev_frame == int(obj.frame_index) - 1:
                    observed_dx = cx - prev_cx
                    observed_dy = cy - prev_cy
                    observed_speed = math.hypot(observed_dx, observed_dy)

                    valid = bool(
                        getattr(camera_motion_result, "valid", False)
                        and getattr(camera_motion_result, "camera_translation", None) is not None
                    )
                    cam_dx = cam_dy = comp_dx = comp_dy = comp_speed = None

                    if valid:
                        try:
                            cam_dx, cam_dy = map(
                                float, camera_motion_result.camera_translation
                            )
                            H = getattr(camera_motion_result, "homography", None)
                            projected = self._project_point(H, (prev_cx, prev_cy))
                            if projected is not None:
                                # Residual relative to the projective camera transform.
                                comp_dx = cx - projected[0]
                                comp_dy = cy - projected[1]
                            else:
                                # Backward-compatible fallback for results without H.
                                comp_dx = observed_dx - cam_dx
                                comp_dy = observed_dy - cam_dy
                            comp_speed = math.hypot(comp_dx, comp_dy)
                            if not all(math.isfinite(v) for v in
                                       (cam_dx, cam_dy, comp_dx, comp_dy, comp_speed)):
                                valid = False
                                cam_dx = cam_dy = comp_dx = comp_dy = comp_speed = None
                        except (TypeError, ValueError):
                            valid = False
                            cam_dx = cam_dy = comp_dx = comp_dy = comp_speed = None

                    results.append(ObjectMotionResult(
                        track_id=tid,
                        class_name=obj.class_name,
                        frame_index=int(obj.frame_index),
                        timestamp=float(obj.timestamp),
                        previous_centroid=(prev_cx, prev_cy),
                        current_centroid=(cx, cy),
                        observed_dx=observed_dx,
                        observed_dy=observed_dy,
                        observed_speed=observed_speed,
                        camera_dx=cam_dx,
                        camera_dy=cam_dy,
                        compensated_dx=comp_dx,
                        compensated_dy=comp_dy,
                        compensated_speed=comp_speed,
                        camera_compensation_valid=valid,
                    ))

            self._previous[tid] = (cx, cy, int(obj.frame_index))

        frame_index = getattr(camera_motion_result, "frame_index", None)
        if frame_index is not None and frame_index >= 0:
            cutoff = int(frame_index) - self.max_age_frames
            stale = [
                tid for tid, (_, _, last_frame) in self._previous.items()
                if last_frame < cutoff
            ]
            for tid in stale:
                del self._previous[tid]

        return results
