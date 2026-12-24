"""
Ground-referenced object motion estimation.

Estimates whether tracked objects move relative to stationary scene surfaces
(ground/road, sidewalk, building) by computing per-region homographies from
sparse feature correspondences and comparing each object's observed
bottom-center against its motion-predicted position.

Homography direction: all reference homographies and all residuals in this
module are **previous frame → current frame**. `cv2.findHomography(prev_pts,
curr_pts, ...)` returns H satisfying `p_curr ≈ H @ p_prev` in homogeneous
coordinates.

Ground-contact policy:
* Classes in `ground_contact_classes` (car, truck, bicycle, pedestrian, …)
  only use references with `applies_to_ground_contact=True`. Building
  references are never a fallback for these classes.
* Classes in `overhead_contact_classes` (empty by default) may use non-ground
  references.
* When no valid reference is available for an object, `motion_label` is
  always UNCERTAIN with an explicit `reason` — a stale MOVING/STATIC label
  is never surfaced as if the current frame had a valid measurement.
"""
from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


MOTION_LABEL_MOVING = "MOVING"
MOTION_LABEL_STATIC = "STATIC"
MOTION_LABEL_UNCERTAIN = "UNCERTAIN"


# --- Reference reasons ---------------------------------------------------
REF_REASON_OK = "ok"
REF_REASON_FIRST_FRAME = "first_frame"
REF_REASON_SCENE_CUT = "scene_cut"
REF_REASON_FRAME_SIZE_CHANGED = "frame_size_changed"
REF_REASON_BAD_REFERENCE_CONFIG = "bad_reference_config"
REF_REASON_EMPTY_REGION = "empty_region"
REF_REASON_TOO_FEW_FEATURES = "too_few_features"
REF_REASON_LK_FAILED = "lk_failed"
REF_REASON_TOO_FEW_LK_INLIERS = "too_few_lk_inliers"
REF_REASON_RANSAC_FAILED = "ransac_failed"
REF_REASON_TOO_FEW_INLIERS = "too_few_inliers"
REF_REASON_LOW_INLIER_RATIO = "low_inlier_ratio"
REF_REASON_HIGH_REPROJ_ERROR = "high_reprojection_error"
REF_REASON_LOW_COVERAGE = "low_spatial_coverage"
REF_REASON_INVALID_H = "invalid_homography"


# --- Track reasons -------------------------------------------------------
TRACK_REASON_OK = "ok"
TRACK_REASON_FIRST_FRAME = "first_frame"
TRACK_REASON_SCENE_CUT = "scene_cut"
TRACK_REASON_FRAME_SIZE_CHANGED = "frame_size_changed"
TRACK_REASON_NO_PREV_BC = "no_previous_bottom_center"
TRACK_REASON_BAD_BBOX = "invalid_bbox"
TRACK_REASON_CLASS_NOT_CONFIGURED = "class_not_configured_for_reference"
TRACK_REASON_NO_GROUND_REF = "no_valid_ground_reference"
TRACK_REASON_NO_OVERHEAD_REF = "no_valid_overhead_reference"
TRACK_REASON_PREV_BC_OUTSIDE = "previous_bottom_center_outside_reference"
TRACK_REASON_CURR_BC_OUTSIDE = "current_bottom_center_outside_reference"
TRACK_REASON_PROJECTION_FAILED = "projection_failed"
TRACK_REASON_MISSING_DIAGONAL = "missing_bbox_diagonal"
TRACK_REASON_FRAME_GAP = "frame_gap_exceeded"


DEFAULT_GROUND_CONTACT_CLASSES = frozenset({
    "car", "truck", "bus", "motorcycle", "motorbike", "bicycle", "bike",
    "pedestrian", "person", "cyclist", "vehicle", "van", "suv", "taxi",
})


@dataclass
class ReferenceRegionConfig:
    """
    Reference region defined by a polygon in normalized image coordinates
    (x, y in [0, 1]).

    `applies_to_ground_contact` marks whether this region describes the
    ground plane. Non-ground regions are only used for classes in
    `overhead_contact_classes`.
    """
    name: str
    polygon_norm: Sequence[Tuple[float, float]]
    applies_to_ground_contact: bool = True


@dataclass
class ReferenceEstimate:
    """
    Per-frame estimate for one reference region.

    `homography` maps downscaled previous-frame coordinates to downscaled
    current-frame coordinates (H_prev_to_curr).
    All point arrays are in downscaled processing coordinates; multiply by
    `proc_scale` to reach original-image coordinates.
    """
    name: str
    valid: bool
    reason: str
    applies_to_ground_contact: bool
    tracked_count: int
    inlier_count: int
    inlier_ratio: float
    reprojection_error: float
    spatial_coverage: float
    homography: Optional[np.ndarray] = None
    previous_points: Optional[np.ndarray] = None
    current_points: Optional[np.ndarray] = None
    inlier_previous_points: Optional[np.ndarray] = None
    inlier_current_points: Optional[np.ndarray] = None
    proc_scale: float = 1.0
    lk_rejected_count: int = 0

    def quality(self) -> float:
        if not self.valid:
            return 0.0
        return max(0.0, min(1.0, self.inlier_ratio * self.spatial_coverage))


@dataclass
class TrackGroundMotion:
    """
    Per-object ground-referenced motion for one frame.

    `residual_dx/dy` are in **original image pixels, current-frame
    coordinates**: difference between the observed bottom-centre and the
    projection of the previous bottom-centre under the selected reference's
    H_prev_to_curr.

    `motion_label` reflects the current frame. When the current frame has
    no valid measurement, `motion_label` is UNCERTAIN and `reason` names
    the failure.

    Diagnostic fields (`residual_history`, `valid_observations_in_history`,
    `mean_normalized_residual`, `classification_diagnostic`,
    `last_frame_gap`) expose the internal state driving the classifier.
    **Default thresholds are conservative heuristics, not calibrated.**
    """
    track_id: int
    class_name: str
    frame_index: int
    timestamp: float
    ground_contact: bool
    selected_reference: str
    reference_valid: bool
    residual_dx: Optional[float]
    residual_dy: Optional[float]
    residual_magnitude: Optional[float]
    bbox_diag: Optional[float]
    normalized_residual: Optional[float]
    bbox_width_change: Optional[float]
    bbox_height_change: Optional[float]
    history_length: int
    motion_label: str
    confidence: float
    reason: str
    residual_history: Tuple[float, ...] = ()
    valid_observations_in_history: int = 0
    mean_normalized_residual: Optional[float] = None
    classification_diagnostic: str = ""
    last_frame_gap: Optional[int] = None


@dataclass
class GroundMotionResult:
    """
    Result of one call to GroundMotionEstimator.update().

    `reference_disagreement` is retained for API compatibility but is
    **always None**: pairwise homography comparisons across different scene
    planes are not a meaningful quality metric (parallax). Per-reference
    diagnostics are the intended quality signals.
    """
    frame_index: int
    timestamp: float
    references: Dict[str, ReferenceEstimate]
    tracks: Dict[int, TrackGroundMotion]
    reference_disagreement: Optional[float] = None
    scene_cut_detected: bool = False
    first_frame: bool = False
    reset_reason: str = ""


class GroundMotionEstimator:
    """
    Stateful, per-video ground-referenced motion estimator.
    """

    def __init__(
        self,
        reference_regions: Optional[Sequence[ReferenceRegionConfig]] = None,
        proc_scale: float = 0.5,
        max_features_per_region: int = 300,
        feature_quality_level: float = 0.02,
        feature_min_distance: float = 7.0,
        feature_block_size: int = 7,
        lk_win_size: Tuple[int, int] = (21, 21),
        lk_max_level: int = 3,
        ransac_reproj_thresh: float = 3.0,
        ransac_max_iters: int = 2000,
        ransac_confidence: float = 0.995,
        min_features_per_region: int = 12,
        min_inlier_count: int = 10,
        min_inlier_ratio: float = 0.5,
        max_reprojection_error: float = 3.0,
        min_spatial_coverage: float = 0.03,
        bbox_exclusion_padding: int = 8,
        moving_threshold: float = 0.08,
        static_threshold: float = 0.02,
        history_size: int = 8,
        moving_min_count: int = 3,
        static_min_count: int = 4,
        hysteresis_frames: int = 3,
        scene_cut_thresh: float = 45.0,
        ground_contact_classes: Optional[Sequence[str]] = None,
        overhead_contact_classes: Optional[Sequence[str]] = None,
        max_lk_displacement_norm: float = 0.30,
        stale_after_invalid_frames: int = 8,
        max_consecutive_frame_gap: int = 2,
        scene_cut_logger: Optional[Callable[[str], None]] = None,
    ):
        if proc_scale <= 0.0 or proc_scale > 1.0:
            raise ValueError(f"proc_scale must be in (0, 1]. Got {proc_scale}")
        if static_threshold >= moving_threshold:
            raise ValueError(
                "static_threshold must be strictly less than moving_threshold"
            )
        if history_size < max(moving_min_count, static_min_count):
            raise ValueError(
                "history_size must be >= moving_min_count and static_min_count"
            )
        if max_lk_displacement_norm <= 0.0 or max_lk_displacement_norm >= 1.0:
            raise ValueError(
                "max_lk_displacement_norm must be in (0, 1). "
                f"Got {max_lk_displacement_norm}"
            )
        if scene_cut_thresh <= 0.0:
            raise ValueError("scene_cut_thresh must be > 0")
        if stale_after_invalid_frames < 1:
            raise ValueError("stale_after_invalid_frames must be >= 1")
        if max_consecutive_frame_gap < 1:
            raise ValueError("max_consecutive_frame_gap must be >= 1")

        self.proc_scale = float(proc_scale)
        self.max_features_per_region = int(max_features_per_region)
        self.feature_quality_level = float(feature_quality_level)
        self.feature_min_distance = float(feature_min_distance)
        self.feature_block_size = int(feature_block_size)
        self.lk_win_size = tuple(lk_win_size)
        self.lk_max_level = int(lk_max_level)
        self.ransac_reproj_thresh = float(ransac_reproj_thresh)
        self.ransac_max_iters = int(ransac_max_iters)
        self.ransac_confidence = float(ransac_confidence)
        self.min_features_per_region = int(min_features_per_region)
        self.min_inlier_count = int(min_inlier_count)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.max_reprojection_error = float(max_reprojection_error)
        self.min_spatial_coverage = float(min_spatial_coverage)
        self.bbox_exclusion_padding = int(bbox_exclusion_padding)
        self.moving_threshold = float(moving_threshold)
        self.static_threshold = float(static_threshold)
        self.history_size = int(history_size)
        self.moving_min_count = int(moving_min_count)
        self.static_min_count = int(static_min_count)
        self.hysteresis_frames = int(hysteresis_frames)
        self.scene_cut_thresh = float(scene_cut_thresh)
        self.max_lk_displacement_norm = float(max_lk_displacement_norm)
        self.stale_after_invalid_frames = int(stale_after_invalid_frames)
        self.max_consecutive_frame_gap = int(max_consecutive_frame_gap)
        self.scene_cut_logger = scene_cut_logger

        ground = ground_contact_classes
        if ground is None:
            ground = DEFAULT_GROUND_CONTACT_CLASSES
        self.ground_contact_classes = frozenset(
            str(c).strip().lower() for c in ground
        )
        self.overhead_contact_classes = frozenset(
            str(c).strip().lower() for c in (overhead_contact_classes or [])
        )

        self._regions: List[ReferenceRegionConfig] = list(
            reference_regions or []
        )
        for r in self._regions:
            if not self._validate_polygon(r.polygon_norm):
                raise ValueError(
                    f"reference region {r.name!r} has an invalid polygon "
                    f"(need >= 3 finite distinct points in [0,1] with "
                    f"non-zero area): {r.polygon_norm!r}"
                )
        self._region_by_name: Dict[str, ReferenceRegionConfig] = {
            r.name: r for r in self._regions
        }
        if len(self._region_by_name) != len(self._regions):
            raise ValueError("reference_regions contains duplicate names")

        self._prev_gray_small: Optional[np.ndarray] = None
        self._prev_frame_shape: Optional[Tuple[int, int]] = None
        self._internal_frame: int = -1

        # Per-track state: (cx, cy, state_frame, prev_w, prev_h,
        #                   reported_frame) in original-image pixels.
        self._track_prev_bc: Dict[
            int, Tuple[float, float, int, float, float, int]
        ] = {}

        self._history: Dict[int, deque] = {}
        self._label: Dict[int, str] = {}
        self._pending: Dict[int, int] = {}
        self._invalid_run: Dict[int, int] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def update(
        self,
        frame: np.ndarray,
        tracked_objects,
        gray: Optional[np.ndarray] = None,
    ) -> GroundMotionResult:
        if not isinstance(frame, np.ndarray) or frame.ndim < 2:
            raise ValueError("frame must be a numpy array with ndim >= 2")
        orig_h, orig_w = frame.shape[:2]
        if orig_h < 2 or orig_w < 2:
            raise ValueError(f"frame too small: {frame.shape}")

        tracked_objects = list(tracked_objects or [])

        self._internal_frame += 1
        state_frame = self._internal_frame

        reported_frame, timestamp = self._infer_frame_metadata(
            tracked_objects, state_frame
        )
        gray_full = self._ensure_gray(frame, gray, orig_h, orig_w)

        if self.proc_scale < 1.0:
            proc_w = max(1, int(round(orig_w * self.proc_scale)))
            proc_h = max(1, int(round(orig_h * self.proc_scale)))
            gray_small = cv2.resize(
                gray_full, (proc_w, proc_h), interpolation=cv2.INTER_AREA
            )
        else:
            gray_small = gray_full
            proc_w, proc_h = orig_w, orig_h

        reset_reason = ""
        if self._prev_frame_shape is not None and \
                self._prev_frame_shape != (orig_w, orig_h):
            self._log(
                f"reset: frame size changed "
                f"{self._prev_frame_shape} -> {(orig_w, orig_h)}"
            )
            self._reset_state()
            reset_reason = REF_REASON_FRAME_SIZE_CHANGED

        if self._prev_gray_small is None:
            self._prev_gray_small = gray_small
            self._prev_frame_shape = (orig_w, orig_h)
            if not reset_reason:
                reset_reason = REF_REASON_FIRST_FRAME
            refs = {
                r.name: self._invalid_estimate(r, reset_reason)
                for r in self._regions
            }
            tracks: Dict[int, TrackGroundMotion] = {}
            for obj in tracked_objects:
                tracks[obj.track_id] = self._unavailable_track_result(
                    obj, state_frame, timestamp, reset_reason
                )
                self._update_track_prev(obj, state_frame)
            return GroundMotionResult(
                frame_index=reported_frame,
                timestamp=timestamp,
                references=refs,
                tracks=tracks,
                reference_disagreement=None,
                scene_cut_detected=False,
                first_frame=True,
                reset_reason=reset_reason,
            )

        is_cut, cut_detail = self._detect_scene_cut(
            self._prev_gray_small, gray_small
        )
        if is_cut:
            self._log(f"reset: scene cut ({cut_detail})")
            self._reset_state()
            self._prev_gray_small = gray_small
            self._prev_frame_shape = (orig_w, orig_h)
            refs = {
                r.name: self._invalid_estimate(r, REF_REASON_SCENE_CUT)
                for r in self._regions
            }
            tracks = {}
            for obj in tracked_objects:
                tracks[obj.track_id] = self._unavailable_track_result(
                    obj, state_frame, timestamp, TRACK_REASON_SCENE_CUT
                )
                self._update_track_prev(obj, state_frame)
            return GroundMotionResult(
                frame_index=reported_frame,
                timestamp=timestamp,
                references=refs,
                tracks=tracks,
                reference_disagreement=None,
                scene_cut_detected=True,
                first_frame=False,
                reset_reason=REF_REASON_SCENE_CUT,
            )

        prev_bboxes = self._collect_prev_bboxes(state_frame)

        references: Dict[str, ReferenceEstimate] = {}
        for region in self._regions:
            references[region.name] = self._estimate_reference(
                region,
                self._prev_gray_small,
                gray_small,
                tracked_objects,
                prev_bboxes,
            )

        tracks = {}
        for obj in tracked_objects:
            tracks[obj.track_id] = self._measure_track(
                obj, references, state_frame, timestamp, orig_w, orig_h
            )

        self._prev_gray_small = gray_small
        self._prev_frame_shape = (orig_w, orig_h)
        for obj in tracked_objects:
            self._update_track_prev(obj, state_frame)

        active_tids = {obj.track_id for obj in tracked_objects}
        for tid in list(self._track_prev_bc.keys()):
            if tid not in active_tids:
                del self._track_prev_bc[tid]
        for dict_ in (
            self._history, self._label, self._pending, self._invalid_run,
        ):
            for tid in list(dict_.keys()):
                if tid not in active_tids:
                    dict_.pop(tid, None)

        return GroundMotionResult(
            frame_index=reported_frame,
            timestamp=timestamp,
            references=references,
            tracks=tracks,
            reference_disagreement=None,
            scene_cut_detected=False,
            first_frame=False,
            reset_reason="",
        )

    # ------------------------------------------------------------------ #
    # Reference estimation
    # ------------------------------------------------------------------ #
    def _estimate_reference(
        self,
        region: ReferenceRegionConfig,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        tracked_objects,
        prev_bboxes: Dict[int, Tuple[float, float, float, float]],
    ) -> ReferenceEstimate:
        if not self._validate_polygon(region.polygon_norm):
            return self._invalid_estimate(
                region, REF_REASON_BAD_REFERENCE_CONFIG
            )

        # Fix 1: this mask is only for *previous-frame* feature detection.
        # Only previous-frame bboxes are excluded. Current-frame occlusion
        # is handled in _post_filter_lk().
        mask = self._build_region_mask(
            prev_gray.shape, region, prev_bboxes
        )
        if int((mask > 0).sum()) <= 0:
            return self._invalid_estimate(region, REF_REASON_EMPTY_REGION)

        pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.max_features_per_region,
            qualityLevel=self.feature_quality_level,
            minDistance=self.feature_min_distance,
            mask=mask,
            blockSize=self.feature_block_size,
        )
        if pts is None or len(pts) < self.min_features_per_region:
            return self._invalid_estimate(
                region,
                REF_REASON_TOO_FEW_FEATURES,
                tracked_count=0 if pts is None else len(pts),
            )

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts,
            None,
            winSize=self.lk_win_size,
            maxLevel=self.lk_max_level,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01
            ),
        )
        if curr_pts is None or status is None:
            return self._invalid_estimate(
                region, REF_REASON_LK_FAILED, tracked_count=len(pts)
            )

        good = status.reshape(-1).astype(bool)
        prev_ok = pts.reshape(-1, 2)[good]
        curr_ok = curr_pts.reshape(-1, 2)[good]

        prev_ok, curr_ok, lk_rejected = self._post_filter_lk(
            prev_ok, curr_ok, region, curr_gray.shape, tracked_objects
        )
        if len(prev_ok) < self.min_features_per_region:
            return self._invalid_estimate(
                region,
                REF_REASON_TOO_FEW_LK_INLIERS,
                tracked_count=len(prev_ok),
                lk_rejected_count=lk_rejected,
            )

        H, inlier_mask = cv2.findHomography(
            prev_ok,
            curr_ok,
            cv2.RANSAC,
            self.ransac_reproj_thresh,
            maxIters=self.ransac_max_iters,
            confidence=self.ransac_confidence,
        )
        if H is None or inlier_mask is None:
            return self._invalid_estimate(
                region,
                REF_REASON_RANSAC_FAILED,
                tracked_count=len(prev_ok),
                lk_rejected_count=lk_rejected,
            )
        if not np.all(np.isfinite(H)):
            return self._invalid_estimate(
                region,
                REF_REASON_INVALID_H,
                tracked_count=len(prev_ok),
                lk_rejected_count=lk_rejected,
            )

        inlier_mask = inlier_mask.reshape(-1).astype(bool)
        tracked_count = int(len(prev_ok))
        inlier_count = int(inlier_mask.sum())

        if inlier_count < self.min_inlier_count:
            return self._invalid_estimate(
                region,
                REF_REASON_TOO_FEW_INLIERS,
                tracked_count=tracked_count,
                inlier_count=inlier_count,
                lk_rejected_count=lk_rejected,
            )

        inlier_ratio = inlier_count / tracked_count if tracked_count else 0.0
        if inlier_ratio < self.min_inlier_ratio:
            return self._invalid_estimate(
                region,
                REF_REASON_LOW_INLIER_RATIO,
                tracked_count=tracked_count,
                inlier_count=inlier_count,
                inlier_ratio=inlier_ratio,
                lk_rejected_count=lk_rejected,
            )

        prev_in = prev_ok[inlier_mask]
        curr_in = curr_ok[inlier_mask]

        prev_h = np.hstack([prev_in, np.ones((len(prev_in), 1))])
        proj_h = (H @ prev_h.T).T
        w = proj_h[:, 2]
        safe_w = np.where(np.abs(w) > 1e-8, w, 1.0)
        proj = proj_h[:, :2] / safe_w[:, None]
        err = np.linalg.norm(proj - curr_in, axis=1)
        reproj_err = float(np.mean(err)) if err.size else 0.0
        if reproj_err > self.max_reprojection_error:
            return self._invalid_estimate(
                region,
                REF_REASON_HIGH_REPROJ_ERROR,
                tracked_count=tracked_count,
                inlier_count=inlier_count,
                inlier_ratio=inlier_ratio,
                reprojection_error=reproj_err,
                lk_rejected_count=lk_rejected,
            )

        coverage = self._compute_coverage(prev_in, mask)
        if coverage < self.min_spatial_coverage:
            return self._invalid_estimate(
                region,
                REF_REASON_LOW_COVERAGE,
                tracked_count=tracked_count,
                inlier_count=inlier_count,
                inlier_ratio=inlier_ratio,
                reprojection_error=reproj_err,
                spatial_coverage=coverage,
                lk_rejected_count=lk_rejected,
            )

        return ReferenceEstimate(
            name=region.name,
            valid=True,
            reason=REF_REASON_OK,
            applies_to_ground_contact=region.applies_to_ground_contact,
            tracked_count=tracked_count,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            reprojection_error=reproj_err,
            spatial_coverage=coverage,
            homography=H,
            previous_points=prev_ok,
            current_points=curr_ok,
            inlier_previous_points=prev_in,
            inlier_current_points=curr_in,
            proc_scale=self.proc_scale,
            lk_rejected_count=lk_rejected,
        )

    def _post_filter_lk(
        self,
        prev_pts: np.ndarray,
        curr_pts: np.ndarray,
        region: ReferenceRegionConfig,
        curr_shape: Tuple[int, ...],
        tracked_objects,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        n0 = len(prev_pts)
        if n0 == 0:
            return prev_pts, curr_pts, 0

        finite = (
            np.isfinite(prev_pts).all(axis=1)
            & np.isfinite(curr_pts).all(axis=1)
        )

        max_disp = self.max_lk_displacement_norm * float(
            math.hypot(curr_shape[0], curr_shape[1])
        )
        disp = np.linalg.norm(curr_pts - prev_pts, axis=1)
        plausible = disp <= max_disp

        keep = finite & plausible
        prev_pts = prev_pts[keep]
        curr_pts = curr_pts[keep]

        if len(curr_pts):
            poly_keep = np.fromiter(
                (
                    self._point_in_polygon_px(
                        pt, region.polygon_norm, curr_shape
                    )
                    for pt in curr_pts
                ),
                dtype=bool,
                count=len(curr_pts),
            )
            prev_pts = prev_pts[poly_keep]
            curr_pts = curr_pts[poly_keep]

        if len(curr_pts) and tracked_objects:
            bbox_keep = np.fromiter(
                (
                    not self._point_in_any_current_bbox(pt, tracked_objects)
                    for pt in curr_pts
                ),
                dtype=bool,
                count=len(curr_pts),
            )
            prev_pts = prev_pts[bbox_keep]
            curr_pts = curr_pts[bbox_keep]

        return prev_pts, curr_pts, n0 - len(prev_pts)

    def _invalid_estimate(
        self,
        region: ReferenceRegionConfig,
        reason: str,
        tracked_count: int = 0,
        inlier_count: int = 0,
        inlier_ratio: float = 0.0,
        reprojection_error: float = 0.0,
        spatial_coverage: float = 0.0,
        lk_rejected_count: int = 0,
    ) -> ReferenceEstimate:
        return ReferenceEstimate(
            name=region.name,
            valid=False,
            reason=reason,
            applies_to_ground_contact=region.applies_to_ground_contact,
            tracked_count=tracked_count,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            reprojection_error=reprojection_error,
            spatial_coverage=spatial_coverage,
            proc_scale=self.proc_scale,
            lk_rejected_count=lk_rejected_count,
        )

    def _build_region_mask(
        self,
        shape: Tuple[int, int],
        region: ReferenceRegionConfig,
        prev_bboxes: Dict[int, Tuple[float, float, float, float]],
    ) -> np.ndarray:
        """
        Previous-frame feature-detection mask for one region.

        Only *previous-frame* tracked-object bboxes are excluded here — the
        mask is applied to the previous grayscale frame for Shi-Tomasi
        feature detection, so current-frame occluders must not shrink it.
        Current-frame occlusion is handled in _post_filter_lk().
        """
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.array(
            [
                (int(round(x * w)), int(round(y * h)))
                for x, y in region.polygon_norm
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
        for bbox in prev_bboxes.values():
            self._draw_bbox_mask(mask, bbox)
        return mask

    def _draw_bbox_mask(
        self,
        mask: np.ndarray,
        bbox_orig: Tuple[float, float, float, float],
    ) -> None:
        h, w = mask.shape[:2]
        pad = self.bbox_exclusion_padding
        x1, y1, x2, y2 = bbox_orig
        x1s = int(round(x1 * self.proc_scale)) - pad
        y1s = int(round(y1 * self.proc_scale)) - pad
        x2s = int(round(x2 * self.proc_scale)) + pad
        y2s = int(round(y2 * self.proc_scale)) + pad
        x1s = max(0, min(w - 1, x1s))
        y1s = max(0, min(h - 1, y1s))
        x2s = max(0, min(w, x2s))
        y2s = max(0, min(h, y2s))
        if x2s > x1s and y2s > y1s:
            cv2.rectangle(mask, (x1s, y1s), (x2s, y2s), 0, -1)

    def _compute_coverage(
        self, inlier_pts: np.ndarray, region_mask: np.ndarray
    ) -> float:
        if inlier_pts is None or len(inlier_pts) < 3:
            return 0.0
        region_area = int((region_mask > 0).sum())
        if region_area <= 0:
            return 0.0
        try:
            hull = cv2.convexHull(
                inlier_pts.astype(np.float32).reshape(-1, 1, 2)
            )
            area = float(cv2.contourArea(hull))
        except cv2.error:
            return 0.0
        return max(0.0, min(1.0, area / region_area))

    # ------------------------------------------------------------------ #
    # Per-track measurement
    # ------------------------------------------------------------------ #
    def _measure_track(
        self,
        obj,
        references: Dict[str, ReferenceEstimate],
        state_frame: int,
        timestamp: float,
        orig_w: int,
        orig_h: int,
    ) -> TrackGroundMotion:
        tid = getattr(obj, "track_id", -1)
        cls_name = getattr(obj, "class_name", "") or ""
        reported_frame = int(getattr(obj, "frame_index", state_frame))

        bbox = self._safe_bbox(obj)
        if bbox is None:
            self._record_invalid(tid)
            return self._make_uncertain_result(
                tid, cls_name, reported_frame, timestamp,
                diag=None, ground_contact=False,
                selected_name="", reference_valid=False,
                reason=TRACK_REASON_BAD_BBOX,
                width_change=None, height_change=None,
                last_frame_gap=None,
            )
        bx1, by1, bx2, by2 = bbox
        bw = bx2 - bx1
        bh = by2 - by1
        diag = math.hypot(bw, bh)

        curr_bc = ((bx1 + bx2) / 2.0, by2)
        curr_bc_norm = (
            curr_bc[0] / max(1.0, float(orig_w)),
            curr_bc[1] / max(1.0, float(orig_h)),
        )

        prev_entry = self._track_prev_bc.get(tid)
        has_prev = (
            prev_entry is not None and prev_entry[2] == state_frame - 1
        )

        if not has_prev:
            self._reset_track_history(tid)
            return self._make_uncertain_result(
                tid, cls_name, reported_frame, timestamp,
                diag=diag, ground_contact=False,
                selected_name="", reference_valid=False,
                reason=TRACK_REASON_NO_PREV_BC,
                width_change=None, height_change=None,
                last_frame_gap=None,
            )

        prev_bc = (prev_entry[0], prev_entry[1])
        prev_bc_norm = (
            prev_bc[0] / max(1.0, float(orig_w)),
            prev_bc[1] / max(1.0, float(orig_h)),
        )
        prev_w, prev_h = prev_entry[3], prev_entry[4]
        prev_reported_frame = prev_entry[5]

        # Fix 5: reject measurements separated by an excessive frame gap.
        frame_gap = reported_frame - prev_reported_frame
        if frame_gap > self.max_consecutive_frame_gap:
            self._reset_track_history(tid)
            self._log(
                f"track {tid}: frame gap {frame_gap} > "
                f"max_consecutive_frame_gap={self.max_consecutive_frame_gap}; "
                f"history reset"
            )
            return self._make_uncertain_result(
                tid, cls_name, reported_frame, timestamp,
                diag=diag, ground_contact=False,
                selected_name="", reference_valid=False,
                reason=TRACK_REASON_FRAME_GAP,
                width_change=None, height_change=None,
                last_frame_gap=frame_gap,
            )

        width_change = (bw / prev_w - 1.0) if prev_w > 0 else None
        height_change = (bh / prev_h - 1.0) if prev_h > 0 else None

        selected, ground_contact, sel_reason = self._select_reference(
            cls_name, prev_bc_norm, curr_bc_norm, references
        )
        if selected is None:
            self._record_invalid(tid)
            return self._make_uncertain_result(
                tid, cls_name, reported_frame, timestamp,
                diag=diag, ground_contact=ground_contact,
                selected_name="", reference_valid=False,
                reason=sel_reason,
                width_change=width_change, height_change=height_change,
                last_frame_gap=frame_gap,
            )

        projected = self._project_prev_to_curr(
            prev_bc, selected.homography, self.proc_scale
        )
        if projected is None:
            self._record_invalid(tid)
            return self._make_uncertain_result(
                tid, cls_name, reported_frame, timestamp,
                diag=diag, ground_contact=ground_contact,
                selected_name=selected.name, reference_valid=True,
                reason=TRACK_REASON_PROJECTION_FAILED,
                width_change=width_change, height_change=height_change,
                last_frame_gap=frame_gap,
            )

        rdx = curr_bc[0] - projected[0]
        rdy = curr_bc[1] - projected[1]
        rmag = math.hypot(rdx, rdy)
        norm_res = (rmag / diag) if diag > 0 else None

        if norm_res is None or not math.isfinite(norm_res):
            self._record_invalid(tid)
            return self._make_uncertain_result(
                tid, cls_name, reported_frame, timestamp,
                diag=diag, ground_contact=ground_contact,
                selected_name=selected.name, reference_valid=True,
                reason=TRACK_REASON_MISSING_DIAGONAL,
                width_change=width_change, height_change=height_change,
                last_frame_gap=frame_gap,
            )

        history = self._history.setdefault(
            tid, deque(maxlen=self.history_size)
        )
        history.append(float(norm_res))
        self._invalid_run[tid] = 0
        label, class_diag = self._classify(tid)
        confidence = self._track_confidence(tid, selected)

        history_snapshot = tuple(history)
        mean_norm = (
            float(sum(history) / len(history)) if history else None
        )

        return TrackGroundMotion(
            track_id=tid,
            class_name=cls_name,
            frame_index=reported_frame,
            timestamp=timestamp,
            ground_contact=ground_contact,
            selected_reference=selected.name,
            reference_valid=True,
            residual_dx=rdx,
            residual_dy=rdy,
            residual_magnitude=rmag,
            bbox_diag=diag,
            normalized_residual=norm_res,
            bbox_width_change=width_change,
            bbox_height_change=height_change,
            history_length=len(history),
            motion_label=label,
            confidence=confidence,
            reason=TRACK_REASON_OK,
            residual_history=history_snapshot,
            valid_observations_in_history=len(history),
            mean_normalized_residual=mean_norm,
            classification_diagnostic=class_diag,
            last_frame_gap=frame_gap,
        )

    def _select_reference(
        self,
        class_name: str,
        prev_bc_norm: Tuple[float, float],
        curr_bc_norm: Tuple[float, float],
        references: Dict[str, ReferenceEstimate],
    ) -> Tuple[Optional[ReferenceEstimate], bool, str]:
        """
        Select the highest-quality valid reference whose polygon contains
        **both** the previous and current bottom-centre.

        Ground classes only see ground references; overhead classes only see
        non-ground references; other classes get no reference.
        """
        cls = (class_name or "").strip().lower()
        is_ground = cls in self.ground_contact_classes
        is_overhead = cls in self.overhead_contact_classes

        if not is_ground and not is_overhead:
            return None, False, TRACK_REASON_CLASS_NOT_CONFIGURED

        ground_candidates: List[ReferenceEstimate] = []
        overhead_candidates: List[ReferenceEstimate] = []

        for name, est in references.items():
            if not est.valid:
                continue
            cfg = self._region_by_name.get(name)
            if cfg is None:
                continue
            if not self._validate_polygon(cfg.polygon_norm):
                continue
            if not self._point_in_polygon(prev_bc_norm, cfg.polygon_norm):
                continue
            if not self._point_in_polygon(curr_bc_norm, cfg.polygon_norm):
                continue
            if cfg.applies_to_ground_contact:
                ground_candidates.append(est)
            else:
                overhead_candidates.append(est)

        if is_ground:
            if not ground_candidates:
                return None, True, TRACK_REASON_NO_GROUND_REF
            ground_candidates.sort(
                key=lambda e: e.quality(), reverse=True
            )
            return ground_candidates[0], True, TRACK_REASON_OK

        if not overhead_candidates:
            return None, False, TRACK_REASON_NO_OVERHEAD_REF
        overhead_candidates.sort(key=lambda e: e.quality(), reverse=True)
        return overhead_candidates[0], False, TRACK_REASON_OK

    # ------------------------------------------------------------------ #
    # Classification
    # ------------------------------------------------------------------ #
    def _classify(self, tid: int) -> Tuple[str, str]:
        history = self._history.get(tid)
        if not history:
            return MOTION_LABEL_UNCERTAIN, "empty_history"

        n = len(history)
        mean_res = float(sum(history) / n)

        if n >= self.moving_min_count and mean_res >= self.moving_threshold:
            raw = MOTION_LABEL_MOVING
            raw_reason = (
                f"moving: mean_residual={mean_res:.4f} >= "
                f"moving_threshold={self.moving_threshold} "
                f"(n={n}, min_count={self.moving_min_count})"
            )
        elif n >= self.static_min_count and mean_res <= self.static_threshold:
            raw = MOTION_LABEL_STATIC
            raw_reason = (
                f"static: mean_residual={mean_res:.4f} <= "
                f"static_threshold={self.static_threshold} "
                f"(n={n}, min_count={self.static_min_count})"
            )
        else:
            raw = MOTION_LABEL_UNCERTAIN
            raw_reason = (
                f"uncertain: mean_residual={mean_res:.4f} in "
                f"ambiguous band (static<{self.static_threshold}, "
                f"moving>={self.moving_threshold}) or n={n} too small"
            )

        current = self._label.get(tid)
        if current is None:
            self._label[tid] = raw
            self._pending[tid] = 0
            return raw, f"init: {raw_reason}"
        if current == raw:
            self._pending[tid] = 0
            return current, f"stable: {raw_reason}"

        self._pending[tid] = self._pending.get(tid, 0) + 1
        if self._pending[tid] >= self.hysteresis_frames:
            self._label[tid] = raw
            self._pending[tid] = 0
            return raw, f"hysteresis_met: {raw_reason}"
        return (
            current,
            f"hysteresis_pending({self._pending[tid]}/"
            f"{self.hysteresis_frames}): want {raw}; {raw_reason}",
        )

    def _track_confidence(
        self, tid: int, reference: ReferenceEstimate
    ) -> float:
        history = self._history.get(tid)
        if not history:
            return 0.0
        history_quality = min(1.0, len(history) / float(self.history_size))
        return max(0.0, min(1.0, history_quality * reference.quality()))

    # ------------------------------------------------------------------ #
    # Track state
    # ------------------------------------------------------------------ #
    def _reset_track_history(self, tid: int) -> None:
        self._history.pop(tid, None)
        self._label.pop(tid, None)
        self._pending.pop(tid, None)
        self._invalid_run.pop(tid, None)

    def _record_invalid(self, tid: int) -> None:
        self._pending[tid] = 0
        run = self._invalid_run.get(tid, 0) + 1
        self._invalid_run[tid] = run
        if run >= self.stale_after_invalid_frames:
            self._history.pop(tid, None)
            self._label.pop(tid, None)
            self._pending.pop(tid, None)

    def _make_uncertain_result(
        self,
        tid: int,
        cls_name: str,
        reported_frame: int,
        timestamp: float,
        diag: Optional[float],
        ground_contact: bool,
        selected_name: str,
        reference_valid: bool,
        reason: str,
        width_change: Optional[float],
        height_change: Optional[float],
        last_frame_gap: Optional[int],
    ) -> TrackGroundMotion:
        history = self._history.get(tid, deque())
        mean_norm = (
            float(sum(history) / len(history)) if history else None
        )
        return TrackGroundMotion(
            track_id=tid,
            class_name=cls_name,
            frame_index=reported_frame,
            timestamp=timestamp,
            ground_contact=ground_contact,
            selected_reference=selected_name,
            reference_valid=reference_valid,
            residual_dx=None,
            residual_dy=None,
            residual_magnitude=None,
            bbox_diag=diag,
            normalized_residual=None,
            bbox_width_change=width_change,
            bbox_height_change=height_change,
            history_length=len(history),
            motion_label=MOTION_LABEL_UNCERTAIN,
            confidence=0.0,
            reason=reason,
            residual_history=tuple(history),
            valid_observations_in_history=len(history),
            mean_normalized_residual=mean_norm,
            classification_diagnostic=f"uncertain_current_frame: {reason}",
            last_frame_gap=last_frame_gap,
        )

    def _update_track_prev(self, obj, state_frame: int) -> None:
        bbox = self._safe_bbox(obj)
        if bbox is None:
            return
        bx1, by1, bx2, by2 = bbox
        cx = (bx1 + bx2) / 2.0
        cy = by2
        w = bx2 - bx1
        h = by2 - by1
        try:
            tid = obj.track_id
        except AttributeError:
            return
        try:
            reported_frame = int(getattr(obj, "frame_index", state_frame))
        except (TypeError, ValueError):
            reported_frame = state_frame
        self._track_prev_bc[tid] = (
            cx, cy, state_frame, w, h, reported_frame
        )

    def _collect_prev_bboxes(
        self, state_frame: int
    ) -> Dict[int, Tuple[float, float, float, float]]:
        out: Dict[int, Tuple[float, float, float, float]] = {}
        for tid, entry in self._track_prev_bc.items():
            cx, cy, sf, w, h, _rf = entry
            if sf == state_frame - 1:
                out[tid] = (cx - w / 2.0, cy - h, cx + w / 2.0, cy)
        return out

    def _unavailable_track_result(
        self,
        obj,
        state_frame: int,
        timestamp: float,
        reason: str,
    ) -> TrackGroundMotion:
        bbox = self._safe_bbox(obj)
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            diag = math.hypot(x2 - x1, y2 - y1)
        else:
            diag = None
        reported_frame = int(getattr(obj, "frame_index", state_frame))
        return self._make_uncertain_result(
            getattr(obj, "track_id", -1),
            getattr(obj, "class_name", "") or "",
            reported_frame,
            timestamp,
            diag=diag,
            ground_contact=False,
            selected_name="",
            reference_valid=False,
            reason=reason,
            width_change=None,
            height_change=None,
            last_frame_gap=None,
        )

    # ------------------------------------------------------------------ #
    # Utility
    # ------------------------------------------------------------------ #
    def _safe_bbox(
        self, obj
    ) -> Optional[Tuple[float, float, float, float]]:
        try:
            bbox = getattr(obj, "bbox", None)
            if bbox is None or len(bbox) != 4:
                return None
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    def _validate_polygon(
        self, polygon_norm: Sequence[Tuple[float, float]]
    ) -> bool:
        """
        Strict validation:
          - at least 3 vertices;
          - every vertex is a finite (x, y) with x, y in [0, 1];
          - at least 3 *distinct* vertices;
          - normalized polygon area is not effectively zero.
        """
        if not polygon_norm or len(polygon_norm) < 3:
            return False
        pts: List[Tuple[float, float]] = []
        for p in polygon_norm:
            if not (isinstance(p, (tuple, list)) and len(p) == 2):
                return False
            try:
                x = float(p[0])
                y = float(p[1])
            except (TypeError, ValueError):
                return False
            if not (math.isfinite(x) and math.isfinite(y)):
                return False
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                return False
            pts.append((x, y))
        if len(set(pts)) < 3:
            return False
        arr = np.array(pts, dtype=np.float64)
        xs = arr[:, 0]
        ys = arr[:, 1]
        area = 0.5 * abs(
            float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))
        )
        if area < 1e-8:
            return False
        return True

    def _point_in_polygon(
        self,
        point_norm: Tuple[float, float],
        polygon_norm: Sequence[Tuple[float, float]],
    ) -> bool:
        # Assumes caller has validated polygon_norm (see _select_reference
        # / ReferenceRegionConfig construction). Kept deliberately light for
        # per-point filtering in the hot path.
        if not polygon_norm or len(polygon_norm) < 3:
            return False
        try:
            poly = np.array(polygon_norm, dtype=np.float32)
            pt = (float(point_norm[0]), float(point_norm[1]))
            return cv2.pointPolygonTest(poly, pt, False) >= 0
        except (cv2.error, TypeError, ValueError):
            return False

    def _point_in_polygon_px(
        self,
        pt_px: Sequence[float],
        polygon_norm: Sequence[Tuple[float, float]],
        shape: Tuple[int, ...],
    ) -> bool:
        h, w = shape[0], shape[1]
        pt_norm = (
            float(pt_px[0]) / max(1.0, float(w)),
            float(pt_px[1]) / max(1.0, float(h)),
        )
        return self._point_in_polygon(pt_norm, polygon_norm)

    def _point_in_any_current_bbox(
        self,
        pt_px: Sequence[float],
        tracked_objects,
    ) -> bool:
        x = float(pt_px[0])
        y = float(pt_px[1])
        pad = self.bbox_exclusion_padding
        for obj in tracked_objects:
            bbox = self._safe_bbox(obj)
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            x1s = x1 * self.proc_scale - pad
            y1s = y1 * self.proc_scale - pad
            x2s = x2 * self.proc_scale + pad
            y2s = y2 * self.proc_scale + pad
            if x1s <= x <= x2s and y1s <= y <= y2s:
                return True
        return False

    def _project_prev_to_curr(
        self,
        point_orig: Tuple[float, float],
        H: np.ndarray,
        proc_scale: float,
    ) -> Optional[Tuple[float, float]]:
        if H is None or not np.all(np.isfinite(H)):
            return None
        x = float(point_orig[0]) * proc_scale
        y = float(point_orig[1]) * proc_scale
        p = np.array([x, y, 1.0])
        q = H @ p
        if not np.all(np.isfinite(q)):
            return None
        if abs(q[2]) < 1e-8:
            return None
        cx = q[0] / q[2]
        cy = q[1] / q[2]
        if not (math.isfinite(cx) and math.isfinite(cy)):
            return None
        return (float(cx / proc_scale), float(cy / proc_scale))

    def _detect_scene_cut(
        self, prev_gray: np.ndarray, curr_gray: np.ndarray
    ) -> Tuple[bool, str]:
        if prev_gray.shape != curr_gray.shape:
            return True, "shape_mismatch"
        try:
            prev_blur = cv2.GaussianBlur(prev_gray, (5, 5), 0)
            curr_blur = cv2.GaussianBlur(curr_gray, (5, 5), 0)
            mean_diff = float(cv2.absdiff(prev_blur, curr_blur).mean())
        except cv2.error as exc:
            return True, f"diff_error:{exc}"
        if mean_diff > self.scene_cut_thresh:
            return (
                True,
                f"mean_abs_diff={mean_diff:.2f} > "
                f"scene_cut_thresh={self.scene_cut_thresh}",
            )
        return False, ""

    def _infer_frame_metadata(
        self, tracked_objects, state_frame: int
    ) -> Tuple[int, float]:
        if tracked_objects:
            first = tracked_objects[0]
            try:
                reported_frame = int(
                    getattr(first, "frame_index", state_frame)
                )
            except (TypeError, ValueError):
                reported_frame = state_frame
            try:
                timestamp = float(getattr(first, "timestamp", 0.0))
            except (TypeError, ValueError):
                timestamp = 0.0
        else:
            reported_frame = state_frame
            timestamp = 0.0
        return reported_frame, timestamp

    def _ensure_gray(
        self,
        frame: np.ndarray,
        gray: Optional[np.ndarray],
        orig_h: int,
        orig_w: int,
    ) -> np.ndarray:
        if gray is not None:
            if not isinstance(gray, np.ndarray) or gray.ndim != 2:
                raise ValueError("gray must be a 2D numpy array")
            if gray.shape != (orig_h, orig_w):
                raise ValueError(
                    f"gray shape {gray.shape} != "
                    f"frame shape {(orig_h, orig_w)}"
                )
            return gray
        if frame.ndim == 3 and frame.shape[2] in (3, 4):
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def _reset_state(self) -> None:
        self._prev_gray_small = None
        self._prev_frame_shape = None
        self._track_prev_bc.clear()
        self._history.clear()
        self._label.clear()
        self._pending.clear()
        self._invalid_run.clear()

    def _log(self, msg: str) -> None:
        if self.scene_cut_logger is not None:
            try:
                self.scene_cut_logger(msg)
                return
            except Exception:
                pass
        logging.getLogger(__name__).debug(msg)