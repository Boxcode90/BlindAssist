from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ObjectOpticalFlowResult:
    track_id: int
    class_name: str
    frame_index: int
    timestamp: float

    bbox: Tuple[float, float, float, float]

    median_flow_dx: float
    median_flow_dy: float
    median_flow_magnitude: float
    mean_flow_magnitude: float
    flow_pixel_count: int

    original_width: int = 0
    original_height: int = 0
    flow_width: int = 0
    flow_height: int = 0
    flow_scale: float = 1.0
    flow_time: float = 0.0

    roi_flow_x: Optional[np.ndarray] = None
    roi_flow_y: Optional[np.ndarray] = None

    compensated_median_flow_dx: Optional[float] = None
    compensated_median_flow_dy: Optional[float] = None
    compensated_median_flow_magnitude: Optional[float] = None
    compensated_mean_flow_magnitude: Optional[float] = None

    compensated_flow_pixel_count: int = 0
    compensation_valid: bool = False

    roi_compensated_flow_x: Optional[np.ndarray] = None
    roi_compensated_flow_y: Optional[np.ndarray] = None

    roi_alignment: str = "current_bbox_fallback"


class ObjectOpticalFlowEstimator:
    """
    Dense object-level optical flow using OpenCV Farneback, with optional
    full-homography camera-motion compensation.

    Per-object diagnostic outcome
    -----------------------------
    Every update() call resets two lists:

      self.last_rejections — one dict per failed object, in the schema
          described in ``_record_rejection``. Kept unchanged for the
          ``optical_flow_rejections.csv`` writer.

      self.last_outcomes — the complete accounting. Exactly one record per
          tracked object per call, with ``outcome`` in one of:

            "first_frame_no_previous_image"
                (frame 0: no previous image exists; informational, NOT an
                 optical-flow failure; not eligible for optical_flow.csv)

            "flow_failed"
                (raw Farneback flow could not be computed for this object.
                 The object will NOT appear in optical_flow.csv for this
                 frame.)

            "flow_succeeded_compensation_failed"
                (raw flow IS computed and the result IS present in
                 optical_flow.csv with compensation_valid=False. This is
                 NOT a raw-flow calculation failure — the raw flow
                 succeeded.)

            "flow_succeeded_compensation_valid"
                (both raw flow and compensation succeeded; the result is
                 present in optical_flow.csv with compensation_valid=True)

      ``last_outcomes`` is the authoritative source for reconciling row
      counts against optical_flow.csv, keyed by (frame_index, track_id).

    Performance notes (v2)
    ----------------------
    The Farneback parameters exposed via the constructor are conservative
    defaults tuned for the pedestrian-motion use case: ``flow_scale=0.375``,
    ``levels=2``, ``iterations=2``. Reducing pixel area is by far the
    biggest win; reducing pyramid depth and iteration count trims the
    remaining overhead while still converging on the moderate, well-textured
    regions typical of pedestrian ROIs (bulk camera translation is already
    removed by the homography, so residual motion is small).

    ``_prepare_inverse_homography`` is called exactly once per ``update()``
    — never per object — so there is no repeated linear-algebra work to
    eliminate.

    ``_compute_compensated_roi_flow`` avoids ``np.mgrid`` + ``astype``
    round-trips and uses a single temporary buffer for the homography
    expansion. The arithmetic expression order is identical to the previous
    implementation, so compensated flow values are numerically unchanged.
    """

    def __init__(
        self,
        roi_margin: int = 5,
        min_roi_size: int = 4,
        flow_scale: float = 0.375,
        pyr_scale: float = 0.5,
        levels: int = 2,
        winsize: int = 15,
        iterations: int = 2,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        return_roi_flow: bool = False,
        compensation_w_eps: float = 1e-9,
        compensation_det_eps: float = 1e-12,
        compensation_max_cond: float = 1e6,
        min_compensated_samples: int = 4,
        min_compensated_valid_ratio: float = 0.5,
    ):
        if not (0.0 < flow_scale <= 1.0):
            raise ValueError(
                f"flow_scale must be in (0, 1]. Got: {flow_scale}"
            )
        if compensation_w_eps <= 0.0 or not np.isfinite(compensation_w_eps):
            raise ValueError(
                f"compensation_w_eps must be finite and > 0. "
                f"Got: {compensation_w_eps}"
            )
        if compensation_det_eps <= 0.0 or not np.isfinite(compensation_det_eps):
            raise ValueError(
                f"compensation_det_eps must be finite and > 0. "
                f"Got: {compensation_det_eps}"
            )
        if compensation_max_cond <= 1.0 or not np.isfinite(compensation_max_cond):
            raise ValueError(
                f"compensation_max_cond must be finite and > 1. "
                f"Got: {compensation_max_cond}"
            )
        if int(min_compensated_samples) < 1:
            raise ValueError(
                f"min_compensated_samples must be >= 1. "
                f"Got: {min_compensated_samples}"
            )
        if not (0.0 <= float(min_compensated_valid_ratio) <= 1.0):
            raise ValueError(
                f"min_compensated_valid_ratio must be in [0, 1]. "
                f"Got: {min_compensated_valid_ratio}"
            )

        self.roi_margin = int(roi_margin)
        self.min_roi_size = int(min_roi_size)
        self.flow_scale = float(flow_scale)

        self.pyr_scale = pyr_scale
        self.levels = levels
        self.winsize = winsize
        self.iterations = iterations
        self.poly_n = poly_n
        self.poly_sigma = poly_sigma
        self.return_roi_flow = bool(return_roi_flow)

        self.compensation_w_eps = float(compensation_w_eps)
        self.compensation_det_eps = float(compensation_det_eps)
        self.compensation_max_cond = float(compensation_max_cond)

        self.min_compensated_samples = int(min_compensated_samples)
        self.min_compensated_valid_ratio = float(min_compensated_valid_ratio)

        self._prev_gray_small: Optional[np.ndarray] = None

        # Diagnostics; reset at the start of every update().
        self.last_rejections: List[Dict] = []
        self.last_outcomes: List[Dict] = []

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def update(
        self,
        frame: np.ndarray,
        tracked_objects,
        frame_index: int,
        timestamp: float,
        gray: Optional[np.ndarray] = None,
        homography: Optional[np.ndarray] = None,
        previous_bboxes: Optional[
            Dict[int, Tuple[float, float, float, float]]
        ] = None,
    ) -> List[ObjectOpticalFlowResult]:
        self.last_rejections = []
        self.last_outcomes = []

        t_start = cv2.getTickCount()

        orig_h, orig_w = frame.shape[:2]

        if gray is None:
            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray_full = gray

        # ---- invalid_gray_frame ----
        if (
            gray_full is None
            or not hasattr(gray_full, "shape")
            or gray_full.ndim != 2
            or gray_full.size == 0
        ):
            self._prev_gray_small = None
            _shape = getattr(gray_full, "shape", None)
            _dtype = getattr(gray_full, "dtype", None)
            err = (
                f"gray_full invalid: type={type(gray_full).__name__}, "
                f"shape={_shape}, dtype={_dtype}"
            )
            for obj in tracked_objects:
                self._record_rejection(
                    obj=obj,
                    frame_index=frame_index,
                    prev_bbox_raw=None,
                    prev_bbox_status="missing",
                    roi_source_bbox=None,
                    roi=None,
                    reason="invalid_gray_frame",
                    error_message=err,
                )
                self._record_outcome(
                    obj=obj,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    outcome="flow_failed",
                    reason="invalid_gray_frame",
                    error_message=err,
                )
            return []

        if self.flow_scale < 1.0:
            flow_w = max(1, int(round(orig_w * self.flow_scale)))
            flow_h = max(1, int(round(orig_h * self.flow_scale)))
            gray_small = cv2.resize(
                gray_full, (flow_w, flow_h), interpolation=cv2.INTER_AREA
            )
        else:
            gray_small = gray_full
            flow_w, flow_h = orig_w, orig_h

        # ---- first_frame_no_previous_image ----
        if self._prev_gray_small is None:
            self._prev_gray_small = gray_small
            for obj in tracked_objects:
                self._record_outcome(
                    obj=obj,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    outcome="first_frame_no_previous_image",
                    reason="no_previous_image",
                )
            return []

        # ---- Empty object set: nothing to record ----
        if not tracked_objects:
            self._prev_gray_small = gray_small
            return []

        h_inv = self._prepare_inverse_homography(homography)

        try:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray_small,
                gray_small,
                None,
                self.pyr_scale,
                self.levels,
                self.winsize,
                self.iterations,
                self.poly_n,
                self.poly_sigma,
                0,
            )
        except cv2.error as e:
            self._prev_gray_small = gray_small
            err = f"calcOpticalFlowFarneback failed: {e}"
            for obj in tracked_objects:
                self._record_rejection(
                    obj=obj,
                    frame_index=frame_index,
                    prev_bbox_raw=None,
                    prev_bbox_status="missing",
                    roi_source_bbox=None,
                    roi=None,
                    reason="other_error",
                    error_message=err,
                )
                self._record_outcome(
                    obj=obj,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    outcome="flow_failed",
                    reason="farneback_error",
                    error_message=err,
                )
            return []

        flow_time = (
            (cv2.getTickCount() - t_start) / cv2.getTickFrequency()
        )

        results: List[ObjectOpticalFlowResult] = []

        sx = flow_w / float(orig_w)
        sy = flow_h / float(orig_h)
        inv_sx = 1.0 / sx if sx > 0 else 1.0
        inv_sy = 1.0 / sy if sy > 0 else 1.0

        for obj in tracked_objects:
            # ---- Resolve previous bbox status ----
            (
                prev_bbox,
                prev_bbox_raw,
                prev_bbox_status,
            ) = self._resolve_previous_bbox(obj, previous_bboxes)

            if prev_bbox is not None:
                roi_source_bbox = prev_bbox
                roi_alignment = "previous_bbox"
            else:
                roi_source_bbox = getattr(obj, "bbox", None)
                roi_alignment = "current_bbox_fallback"

            validated_roi_bbox = self._validate_bbox(roi_source_bbox)
            # ---- invalid_bbox ----
            if validated_roi_bbox is None:
                self._record_rejection(
                    obj=obj,
                    frame_index=frame_index,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                    roi_source_bbox=roi_source_bbox,
                    roi=None,
                    reason="invalid_bbox",
                )
                self._record_outcome(
                    obj=obj,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    outcome="flow_failed",
                    reason="invalid_bbox",
                    roi_alignment=roi_alignment,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                )
                continue

            roi = self._compute_roi_scaled(
                validated_roi_bbox, sx, sy, flow_w, flow_h
            )
            # ---- roi_out_of_bounds / roi_too_small ----
            if roi is None:
                reason = self._diagnose_roi_failure(
                    validated_roi_bbox, sx, sy, flow_w, flow_h
                )
                self._record_rejection(
                    obj=obj,
                    frame_index=frame_index,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                    roi_source_bbox=validated_roi_bbox,
                    roi=None,
                    reason=reason,
                )
                self._record_outcome(
                    obj=obj,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    outcome="flow_failed",
                    reason=reason,
                    roi_alignment=roi_alignment,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                )
                continue

            x1, y1, x2, y2 = roi
            roi_flow = flow[y1:y2, x1:x2]

            # ---- no_flow ----
            if roi_flow.size == 0:
                self._record_rejection(
                    obj=obj,
                    frame_index=frame_index,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                    roi_source_bbox=validated_roi_bbox,
                    roi=roi,
                    reason="no_flow",
                )
                self._record_outcome(
                    obj=obj,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    outcome="flow_failed",
                    reason="no_flow",
                    roi_alignment=roi_alignment,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                )
                continue

            flow_x = roi_flow[..., 0].reshape(-1)
            flow_y = roi_flow[..., 1].reshape(-1)

            # ---- no_flow (empty flow array) ----
            if flow_x.size == 0:
                self._record_rejection(
                    obj=obj,
                    frame_index=frame_index,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                    roi_source_bbox=validated_roi_bbox,
                    roi=roi,
                    reason="no_flow",
                )
                self._record_outcome(
                    obj=obj,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    outcome="flow_failed",
                    reason="no_flow",
                    roi_alignment=roi_alignment,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                )
                continue

            flow_x_orig = flow_x * inv_sx
            flow_y_orig = flow_y * inv_sy

            magnitudes_orig = np.sqrt(
                flow_x_orig * flow_x_orig + flow_y_orig * flow_y_orig
            )

            roi_flow_x_field = flow_x_orig if self.return_roi_flow else None
            roi_flow_y_field = flow_y_orig if self.return_roi_flow else None

            # ---------------- Camera compensation ---------------- #
            comp_median_dx: Optional[float] = None
            comp_median_dy: Optional[float] = None
            comp_median_mag: Optional[float] = None
            comp_mean_mag: Optional[float] = None
            comp_pixel_count: int = 0
            comp_valid_flag: bool = False
            comp_roi_x_field: Optional[np.ndarray] = None
            comp_roi_y_field: Optional[np.ndarray] = None

            comp_rejection_reason: Optional[str] = None
            comp_rejection_msg: Optional[str] = None

            if h_inv is not None:
                comp = self._compute_compensated_roi_flow(
                    x1, y1, x2, y2,
                    sx, sy,
                    flow_x_orig, flow_y_orig,
                    h_inv,
                )
                if comp is None:
                    comp_rejection_reason = "other_error"
                    comp_rejection_msg = (
                        "compensation structural error "
                        "(empty/mismatched ROI)"
                    )
                else:
                    comp_dx, comp_dy, comp_mag, valid_mask = comp
                    total = int(valid_mask.size)
                    valid_count = int(np.count_nonzero(valid_mask))
                    valid_ratio = (
                        valid_count / total if total > 0 else 0.0
                    )

                    if (
                        valid_count >= self.min_compensated_samples
                        and valid_ratio >= self.min_compensated_valid_ratio
                    ):
                        vdx = comp_dx[valid_mask]
                        vdy = comp_dy[valid_mask]
                        vmag = comp_mag[valid_mask]
                        if vdx.size > 0:
                            cdx = float(np.median(vdx))
                            cdy = float(np.median(vdy))
                            cmag = float(np.median(vmag))
                            cmag_mean = float(np.mean(vmag))
                            if (
                                np.isfinite(cdx)
                                and np.isfinite(cdy)
                                and np.isfinite(cmag)
                                and np.isfinite(cmag_mean)
                            ):
                                comp_median_dx = cdx
                                comp_median_dy = cdy
                                comp_median_mag = cmag
                                comp_mean_mag = cmag_mean
                                comp_pixel_count = valid_count
                                comp_valid_flag = True
                                if self.return_roi_flow:
                                    comp_roi_x_field = vdx
                                    comp_roi_y_field = vdy
                            else:
                                comp_rejection_reason = "other_error"
                                comp_rejection_msg = (
                                    "non-finite compensated summary "
                                    "statistics"
                                )
                        else:
                            comp_rejection_reason = (
                                "insufficient_valid_samples"
                            )
                            comp_rejection_msg = (
                                f"vdx.size == 0 "
                                f"(valid_count={valid_count})"
                            )
                    else:
                        comp_rejection_reason = (
                            "insufficient_valid_samples"
                        )
                        comp_rejection_msg = (
                            f"valid_count={valid_count} < "
                            f"min={self.min_compensated_samples} "
                            f"or valid_ratio={valid_ratio:.3f} < "
                            f"min={self.min_compensated_valid_ratio:.3f}"
                        )
            else:
                comp_rejection_reason = "compensation_invalid"
                if homography is None:
                    comp_rejection_msg = "homography not provided (None)"
                else:
                    comp_rejection_msg = (
                        "homography rejected by "
                        "_prepare_inverse_homography (invalid shape, "
                        "non-finite, singular, ill-conditioned, or "
                        "inversion failure)"
                    )

            results.append(
                ObjectOpticalFlowResult(
                    track_id=obj.track_id,
                    class_name=obj.class_name,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    bbox=(
                        float(obj.bbox[0]),
                        float(obj.bbox[1]),
                        float(obj.bbox[2]),
                        float(obj.bbox[3]),
                    ),
                    median_flow_dx=float(np.median(flow_x_orig)),
                    median_flow_dy=float(np.median(flow_y_orig)),
                    median_flow_magnitude=float(np.median(magnitudes_orig)),
                    mean_flow_magnitude=float(np.mean(magnitudes_orig)),
                    flow_pixel_count=int(magnitudes_orig.size),
                    original_width=int(orig_w),
                    original_height=int(orig_h),
                    flow_width=int(flow_w),
                    flow_height=int(flow_h),
                    flow_scale=float(self.flow_scale),
                    flow_time=float(flow_time),
                    roi_flow_x=roi_flow_x_field,
                    roi_flow_y=roi_flow_y_field,
                    compensated_median_flow_dx=comp_median_dx,
                    compensated_median_flow_dy=comp_median_dy,
                    compensated_median_flow_magnitude=comp_median_mag,
                    compensated_mean_flow_magnitude=comp_mean_mag,
                    compensated_flow_pixel_count=comp_pixel_count,
                    compensation_valid=comp_valid_flag,
                    roi_compensated_flow_x=comp_roi_x_field,
                    roi_compensated_flow_y=comp_roi_y_field,
                    roi_alignment=roi_alignment,
                )
            )

            flow_pixel_count_val = int(magnitudes_orig.size)

            if comp_valid_flag:
                self._record_outcome(
                    obj=obj,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    outcome="flow_succeeded_compensation_valid",
                    reason="ok",
                    roi_alignment=roi_alignment,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                    flow_pixel_count=flow_pixel_count_val,
                    compensated_flow_pixel_count=comp_pixel_count,
                    compensation_valid=True,
                )
            else:
                # Preserve rejection record for the existing rejections CSV.
                self._record_rejection(
                    obj=obj,
                    frame_index=frame_index,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                    roi_source_bbox=validated_roi_bbox,
                    roi=roi,
                    reason=comp_rejection_reason or "other_error",
                    error_message=comp_rejection_msg,
                    result_produced=True,
                )
                self._record_outcome(
                    obj=obj,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    outcome="flow_succeeded_compensation_failed",
                    reason=comp_rejection_reason or "other_error",
                    roi_alignment=roi_alignment,
                    prev_bbox_raw=prev_bbox_raw,
                    prev_bbox_status=prev_bbox_status,
                    flow_pixel_count=flow_pixel_count_val,
                    compensated_flow_pixel_count=comp_pixel_count,
                    compensation_valid=False,
                    error_message=comp_rejection_msg,
                )

        self._prev_gray_small = gray_small
        return results

    # ------------------------------------------------------------------ #
    # Internals (unchanged math and ROI logic)
    # ------------------------------------------------------------------ #
    def _compute_roi_scaled(
        self,
        bbox: Tuple[float, float, float, float],
        sx: float,
        sy: float,
        flow_w: int,
        flow_h: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        x1_o, y1_o, x2_o, y2_o = bbox

        x1_f = x1_o * sx
        y1_f = y1_o * sy
        x2_f = x2_o * sx
        y2_f = y2_o * sy

        x1_f = max(0.0, min(x1_f, flow_w - 1.0))
        y1_f = max(0.0, min(y1_f, flow_h - 1.0))
        x2_f = max(0.0, min(x2_f, float(flow_w)))
        y2_f = max(0.0, min(y2_f, float(flow_h)))

        m = self.roi_margin
        x1i = int(np.floor(x1_f)) + m
        y1i = int(np.floor(y1_f)) + m
        x2i = int(np.ceil(x2_f)) - m
        y2i = int(np.ceil(y2_f)) - m

        if x2i <= x1i or y2i <= y1i:
            return None

        if (x2i - x1i) < self.min_roi_size or (y2i - y1i) < self.min_roi_size:
            return None

        return x1i, y1i, x2i, y2i

    def _diagnose_roi_failure(
        self,
        bbox: Tuple[float, float, float, float],
        sx: float,
        sy: float,
        flow_w: int,
        flow_h: int,
    ) -> str:
        validated = self._validate_bbox(bbox)
        if validated is None:
            return "invalid_bbox"

        x1_o, y1_o, x2_o, y2_o = validated
        x1_f = x1_o * sx
        y1_f = y1_o * sy
        x2_f = x2_o * sx
        y2_f = y2_o * sy

        if x2_f <= 0 or x1_f >= flow_w or y2_f <= 0 or y1_f >= flow_h:
            return "roi_out_of_bounds"

        return "roi_too_small"

    def _record_rejection(
        self,
        obj,
        frame_index: int,
        prev_bbox_raw,
        prev_bbox_status: str,
        roi_source_bbox,
        roi,
        reason: str,
        error_message: Optional[str] = None,
        result_produced: bool = False,
    ) -> None:
        current_bbox = getattr(obj, "bbox", None)
        validated_current = self._validate_bbox(current_bbox)
        if validated_current is not None:
            bbox_w: Optional[float] = (
                validated_current[2] - validated_current[0]
            )
            bbox_h: Optional[float] = (
                validated_current[3] - validated_current[1]
            )
        else:
            bbox_w = None
            bbox_h = None

        roi_w: Optional[int] = None
        roi_h: Optional[int] = None
        if roi is not None:
            roi_w = int(roi[2] - roi[0])
            roi_h = int(roi[3] - roi[1])

        self.last_rejections.append(
            {
                "track_id": getattr(obj, "track_id", None),
                "frame_index": int(frame_index),
                "previous_bbox": prev_bbox_raw,
                "previous_bbox_status": prev_bbox_status,
                "roi_source_bbox": roi_source_bbox,
                "bbox": current_bbox,
                "bbox_width": bbox_w,
                "bbox_height": bbox_h,
                "roi_width": roi_w,
                "roi_height": roi_h,
                "reason": reason,
                "error_message": error_message,
                "result_produced": bool(result_produced),
            }
        )

    def _record_outcome(
        self,
        obj,
        frame_index: int,
        timestamp: float,
        outcome: str,
        reason: str,
        roi_alignment: str = "n/a",
        prev_bbox_raw=None,
        prev_bbox_status: str = "missing",
        flow_pixel_count: Optional[int] = None,
        compensated_flow_pixel_count: Optional[int] = None,
        compensation_valid: Optional[bool] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """
        Append one outcome record to ``self.last_outcomes``.

        Fields with no measured value are stored as ``None`` and serialized
        as empty strings by the caller. They are never coerced to zero.
        """
        self.last_outcomes.append(
            {
                "frame_index": int(frame_index),
                "timestamp": float(timestamp),
                "track_id": getattr(obj, "track_id", None),
                "class_name": getattr(obj, "class_name", ""),
                "outcome": outcome,
                "reason": reason,
                "roi_alignment": roi_alignment,
                "previous_bbox_status": prev_bbox_status,
                "previous_bbox": prev_bbox_raw,
                "flow_pixel_count": (
                    None if flow_pixel_count is None
                    else int(flow_pixel_count)
                ),
                "compensated_flow_pixel_count": (
                    None if compensated_flow_pixel_count is None
                    else int(compensated_flow_pixel_count)
                ),
                "compensation_valid": compensation_valid,
                "error_message": error_message,
            }
        )

    def _resolve_previous_bbox(
        self,
        obj,
        previous_bboxes: Optional[
            Dict[int, Tuple[float, float, float, float]]
        ],
    ) -> Tuple[
        Optional[Tuple[float, float, float, float]],
        Optional[Tuple[float, float, float, float]],
        str,
    ]:
        candidate = None
        if previous_bboxes is not None:
            try:
                candidate = previous_bboxes.get(
                    getattr(obj, "track_id", None), None
                )
            except (AttributeError, TypeError):
                candidate = None

        if candidate is None:
            candidate = getattr(obj, "previous_bbox", None)

        if candidate is None:
            return None, None, "missing"

        validated = self._validate_bbox(candidate)
        if validated is None:
            return None, candidate, "invalid"

        return validated, candidate, "valid"

    @staticmethod
    def _validate_bbox(
        bbox,
    ) -> Optional[Tuple[float, float, float, float]]:
        if bbox is None:
            return None
        try:
            x1, y1, x2, y2 = bbox
            vals = (float(x1), float(y1), float(x2), float(y2))
        except (TypeError, ValueError):
            return None
        if not all(np.isfinite(v) for v in vals):
            return None
        if vals[2] <= vals[0] or vals[3] <= vals[1]:
            return None
        return vals

    def _prepare_inverse_homography(
        self,
        homography: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        # Called exactly once per update() (before the per-object loop),
        # so there is no repeated work here. The determinant / condition
        # number / inverse checks are kept numerically identical to the
        # previous implementation so the accept/reject behaviour on
        # ill-conditioned homographies does not change.
        if homography is None:
            return None

        try:
            H = np.asarray(homography, dtype=np.float64)
        except (TypeError, ValueError):
            return None

        if H.shape != (3, 3):
            return None
        if not np.all(np.isfinite(H)):
            return None

        det = float(np.linalg.det(H))
        if not np.isfinite(det) or abs(det) < self.compensation_det_eps:
            return None

        try:
            cond = float(np.linalg.cond(H))
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(cond) or cond > self.compensation_max_cond:
            return None

        try:
            h_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None

        if not np.all(np.isfinite(h_inv)):
            return None

        return h_inv

    def _compute_compensated_roi_flow(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        sx: float,
        sy: float,
        flow_x_orig: np.ndarray,
        flow_y_orig: np.ndarray,
        h_inv: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        roi_h = int(y2 - y1)
        roi_w = int(x2 - x1)
        if roi_h <= 0 or roi_w <= 0:
            return None

        n = roi_h * roi_w
        if flow_x_orig.size != n or flow_y_orig.size != n:
            return None
        if n <= 0:
            return None

        # ---- Build p_prev_x, p_prev_y (original-frame coordinates) ---
        # Row-major order matching flow_x_orig.reshape(-1):
        #   p_prev_x = repeat over rows of [x1/sx .. (x2-1)/sx]
        #   p_prev_y = repeat each (y1+i)/sy value roi_w times
        # This replaces np.mgrid + two .astype(np.float64) copies with
        # two 1D aranges + tile/repeat, cutting per-object temporary
        # allocations roughly in half.
        inv_sx = 1.0 / sx if sx > 0.0 else 1.0
        inv_sy = 1.0 / sy if sy > 0.0 else 1.0
        xs_1d = np.arange(x1, x2, dtype=np.float64)
        xs_1d *= inv_sx
        ys_1d = np.arange(y1, y2, dtype=np.float64)
        ys_1d *= inv_sy
        p_prev_x = np.tile(xs_1d, roi_h)
        p_prev_y = np.repeat(ys_1d, roi_w)

        p_curr_x = p_prev_x + flow_x_orig
        p_curr_y = p_prev_y + flow_y_orig

        a, b, c = h_inv[0]
        d, e, f = h_inv[1]
        g, h, i = h_inv[2]

        # ---- Homography expansion with one shared temp buffer -------- #
        # Same left-to-right arithmetic order as the previous
        # implementation, so numeric results are bit-identical.
        tmp = np.empty_like(p_curr_x)

        u = p_curr_x * a
        np.multiply(p_curr_y, b, out=tmp)
        u += tmp
        u += c

        v = p_curr_x * d
        np.multiply(p_curr_y, e, out=tmp)
        v += tmp
        v += f

        w = p_curr_x * g
        np.multiply(p_curr_y, h, out=tmp)
        w += tmp
        w += i
        del tmp  # release the shared buffer before the validity chain

        # ---- Validity + inverse-depth division ---------------------- #
        finite_uvw = np.isfinite(u) & np.isfinite(v) & np.isfinite(w)
        valid = finite_uvw & (np.abs(w) > self.compensation_w_eps)
        del finite_uvw

        inv_w = np.zeros_like(w)
        np.divide(1.0, w, out=inv_w, where=valid)
        del w  # no longer needed

        mapped_x = u * inv_w
        mapped_y = v * inv_w
        del u, v, inv_w

        comp_dx = mapped_x - p_prev_x
        comp_dy = mapped_y - p_prev_y
        del mapped_x, mapped_y

        valid &= np.isfinite(comp_dx) & np.isfinite(comp_dy)

        comp_mag = np.sqrt(comp_dx * comp_dx + comp_dy * comp_dy)
        valid &= np.isfinite(comp_mag)

        return comp_dx, comp_dy, comp_mag, valid