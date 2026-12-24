from dataclasses import dataclass, field, replace
from typing import Optional, Tuple

import cv2
import numpy as np


# --- Reference-paper parameters ------------------------------------------- #
SHI_TOMASI_QUALITY_LEVEL = 0.01
# Reduced from 2000: 2000 points were being tracked on every frame even
# though the RANSAC + inlier-ratio gate requires only a small subset of
# them to agree. 500 well-distributed features is comfortably sufficient
# for robust homography estimation with the existing validity thresholds.
# Configurable via CameraMotionEstimator(shi_tomasi_max_corners=...).
SHI_TOMASI_MAX_CORNERS = 500
LK_WINDOW_SIZE = (21, 21)
LK_MAX_LEVEL = 3
# Match OpenCV's defaults so making them explicit changes nothing.
LK_TERM_CRITERIA = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    30,
    0.01,
)
LK_MIN_EIG_THRESHOLD = 1e-4
RANSAC_REPROJ_THRESHOLD = 3.0
MASK_BUFFER_PIXELS = 10
MIN_POINTS_FOR_HOMOGRAPHY = 4
# -------------------------------------------------------------------------- #

# --- Engineering robustness defaults (NOT specified by the reference paper) -
# These gate whether a RANSAC homography is trustworthy enough to publish
# as a valid camera estimate. They are engineering judgement, configurable
# via the constructor, and are not derived from any paper value.
DEFAULT_MIN_INLIERS = 8          # >= 2x the mathematical minimum of 4
DEFAULT_MIN_INLIER_RATIO = 0.5   # majority of tracked points must agree
# -------------------------------------------------------------------------- #

# --- Optimization defaults ------------------------------------------------- #
# Re-detect Shi-Tomasi features every N frames. Between re-detections,
# the successfully tracked points are recycled as the next frame's
# previous points, which avoids paying the goodFeaturesToTrack cost on
# every frame. Set to 1 to restore the exact previous behaviour
# (full re-detection every frame).
DEFAULT_FEATURE_REPLENISH_EVERY = 3
# -------------------------------------------------------------------------- #

# --- IMU rotation fallback (optional) ------------------------------------- #
# Internal numerical thresholds only. No calibration values are hard-coded
# here: camera intrinsics K and the IMU→camera rotation R_CI must be
# supplied by the caller.
IMU_QUAT_MIN_NORM = 1e-9
IMU_H22_NORM_EPS = 1e-6
IMU_K_COND_MAX = 1e8
IMU_RCI_ORTHO_ATOL = 1e-3
IMU_RCI_DET_ATOL = 1e-2

HOMOGRAPHY_SOURCE_NONE = ""
HOMOGRAPHY_SOURCE_VISUAL_FULL = "visual_full"
HOMOGRAPHY_SOURCE_IMU_ROTATION_ONLY = "imu_rotation_only"
# -------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Helpers for the optional IMU rotation path
# --------------------------------------------------------------------------- #

def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert a normalized Hamilton ``(w, x, y, z)`` quaternion to a
    3x3 rotation matrix ``R`` such that ``v_world = R @ v_body``."""
    w = float(q[0]); x = float(q[1]); y = float(q[2]); z = float(q[3])
    ww = w * w; xx = x * x; yy = y * y; zz = z * z
    wx = w * x; wy = w * y; wz = w * z
    xy = x * y; xz = x * z; yz = y * z
    return np.array(
        [
            [ww + xx - yy - zz, 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), ww - xx + yy - zz, 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), ww - xx - yy + zz],
        ],
        dtype=np.float64,
    )


def _validate_imu_orientation(q) -> Optional[np.ndarray]:
    """Return a unit-normalized (4,) float64 quaternion, or None."""
    if q is None:
        return None
    try:
        arr = np.asarray(q, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.shape != (4,):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < IMU_QUAT_MIN_NORM:
        return None
    return arr / norm


def _validate_imu_timestamp(ts) -> Optional[float]:
    """Return a finite float, or None."""
    if ts is None:
        return None
    try:
        v = float(ts)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return v


def _validate_intrinsics_K(K) -> Optional[np.ndarray]:
    """Accept a 3x3 intrinsics matrix or a ``(fx, fy, cx, cy)`` tuple.
    Returns a finite, invertible, well-conditioned 3x3 float64 array, or
    None.

    Validation:
      * shape (3,3) and all entries finite;
      * det(K) not too small — guards against singular matrices;
      * cond(K) below ``IMU_K_COND_MAX`` — determinant alone does not
        guarantee good conditioning, so a separate condition-number
        check is applied. A well-formed pinhole K typically has
        cond(K) ≈ max(fx, fy) / 1 ≈ O(10³), well inside the threshold.
    """
    if K is None:
        return None
    try:
        if isinstance(K, (tuple, list)) and len(K) == 4:
            fx, fy, cx, cy = (float(v) for v in K)
            arr = np.array(
                [
                    [fx, 0.0, cx],
                    [0.0, fy, cy],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        else:
            arr = np.asarray(K, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (3, 3):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    det = float(np.linalg.det(arr))
    if not np.isfinite(det) or abs(det) < 1e-12:
        return None
    try:
        cond = float(np.linalg.cond(arr))
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(cond) or cond > IMU_K_COND_MAX:
        return None
    return arr


def _validate_extrinsic_rotation(T) -> Optional[np.ndarray]:
    """Accept a 3x3 proper rotation or a 4x4 homogeneous transform.
    Returns the top-left 3x3 rotation, or None.

    Validation requires BOTH:
      * ``det(R) ≈ +1`` — proper rotation; reflections (det ≈ -1) are
        rejected because they invert handedness and would silently
        produce a wrong rotation homography.
      * ``Rᵀ R ≈ I`` — orthogonality. A sheared or distorted matrix can
        have det ≈ ±1 and would pass a determinant-only check while
        silently corrupting the rotation. A tolerance of
        ``IMU_RCI_ORTHO_ATOL`` on every element of ``Rᵀ R - I``
        corresponds to a rotation-angle error of roughly 0.06°, far
        tighter than any plausible hand-typed or extracted calibration
        error would push past, while remaining permissive enough for
        faithful 6-digit values.
    """
    if T is None:
        return None
    try:
        arr = np.asarray(T, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape == (4, 4):
        R = arr[:3, :3].copy()
    elif arr.shape == (3, 3):
        R = arr.copy()
    else:
        return None
    if not np.all(np.isfinite(R)):
        return None
    det = float(np.linalg.det(R))
    if not np.isfinite(det) or abs(det - 1.0) > IMU_RCI_DET_ATOL:
        # Reject anything that is not a proper rotation (in particular
        # reflections with det ≈ -1, which determinant-magnitude checks
        # would otherwise accept).
        return None
    RTR = R.T @ R
    if not np.allclose(RTR, np.eye(3), atol=IMU_RCI_ORTHO_ATOL):
        return None
    return R


def _normalize_homography(H) -> Optional[np.ndarray]:
    """Normalize by H[2,2] when possible. Returns None if H is invalid,
    non-finite, or cannot be safely normalized."""
    if H is None:
        return None
    try:
        H = np.asarray(H, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if H.shape != (3, 3):
        return None
    if not np.all(np.isfinite(H)):
        return None
    h22 = float(H[2, 2])
    if not np.isfinite(h22) or abs(h22) < IMU_H22_NORM_EPS:
        return None
    H_norm = H / h22
    if not np.all(np.isfinite(H_norm)):
        return None
    return H_norm


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #

@dataclass
class CameraMotionResult:
    valid: bool
    homography: Optional[np.ndarray] = None
    camera_translation: Optional[Tuple[float, float]] = None
    num_background_points: int = 0
    num_inliers: int = 0
    frame_index: int = -1
    prev_points: Optional[np.ndarray] = field(default=None, repr=False)
    curr_points: Optional[np.ndarray] = field(default=None, repr=False)
    # Source / type of ``homography``. One of:
    #   HOMOGRAPHY_SOURCE_NONE                  (no homography available)
    #   HOMOGRAPHY_SOURCE_VISUAL_FULL           (full visual RANSAC estimate
    #                                            passing the inlier gate;
    #                                            ``valid`` is True)
    #   HOMOGRAPHY_SOURCE_IMU_ROTATION_ONLY     (rotation-only fallback
    #                                            derived from IMU; ``valid``
    #                                            is False and
    #                                            ``camera_translation`` is
    #                                            None — do NOT interpret as
    #                                            full camera motion)
    homography_source: str = HOMOGRAPHY_SOURCE_NONE


# --------------------------------------------------------------------------- #
# Camera motion estimator
# --------------------------------------------------------------------------- #

class CameraMotionEstimator:
    """
    Estimates GLOBAL camera motion between consecutive frames.

    Temporal flow
    -------------
    Frame t-1: detect background Shi-Tomasi features using mask for t-1.
    Frame t  : track those features with LK, estimate homography with RANSAC,
               compute camera translation from RANSAC inliers only.
    After t  : choose previous points for t+1 as either
               (a) the tracked points from frame t (cheap, reused), or
               (b) a fresh Shi-Tomasi detection on frame t (via mask for t)
               when it is a scheduled replenishment frame, or when too
               few tracked points survived the in-bounds filter.

    Feature replenishment
    ---------------------
    Full Shi-Tomasi detection is intentionally NOT run on every frame.
    Reusing tracked points between re-detections is safe because
    (i) recycled points are filtered against the current frame's
    background mask, so points that drifted into a tracked object's
    bounding box are discarded before being tracked again, and
    (ii) re-detection is forced whenever the surviving count falls
    below ``min_replenish_points``, which keeps the pool from decaying.

    Validity criteria
    -----------------
    A homography is published as ``valid=True`` only if BOTH hold:
      - num_inliers >= min_inliers, AND
      - num_inliers / num_background_points >= min_inlier_ratio.
    Otherwise ``valid=False`` is returned and ``camera_translation=None``,
    so downstream compensation cannot silently consume an unreliable
    full-motion estimate.

    Optional IMU rotation-only fallback
    -----------------------------------
    When a camera intrinsics matrix ``K`` and the IMU-to-camera rotation
    ``R_CI`` are supplied to the constructor, callers may pass per-frame
    IMU orientation to ``update()`` via ``imu_orientation`` (Hamilton
    body-to-world quaternion ``(w, x, y, z)``) and ``imu_timestamp``.

    On each frame:

      * If the visual RANSAC estimate passes the inlier gate, it is
        published as ``valid=True`` with ``homography_source ==
        HOMOGRAPHY_SOURCE_VISUAL_FULL``. The IMU rotation is NOT mixed
        in — no blending of visual and rotation-only estimates.
      * If the visual estimate fails the gate (or RANSAC/LK/feature
        failure) but a valid IMU rotation homography is available for
        this frame, the rotation homography is published as
        ``valid=False`` with ``homography_source ==
        HOMOGRAPHY_SOURCE_IMU_ROTATION_ONLY`` and ``camera_translation``
        remaining ``None``. It MUST NOT be interpreted as full camera
        motion (no translation is recovered).

    The rotation homography is

        R_delta_C  = R_CI @ R_WB_current.T @ R_WB_previous @ R_CI.T
        H_rotation = K @ R_delta_C @ K^-1

    which maps points in the previous camera image to the current camera
    image, matching the direction of ``cv2.findHomography(prev_pts,
    curr_pts, ...)``. It is a pure-rotation estimate and is only valid
    when camera translation is negligible relative to scene depth.

    The IMU path only fires when:
      * the constructor received both a valid ``K`` and a valid
        ``R_CI`` (otherwise it is silently inert);
      * the previous-frame IMU sample and this-frame IMU sample are both
        valid;
      * the current sample's timestamp is strictly greater than the
        previously committed sample's timestamp;
      * the previous valid IMU sample was committed on the immediately
        preceding video frame (no gap across missed/empty IMU frames).

    State-advancement rule
    ----------------------
    A valid (quaternion, timestamp) pair is only committed to internal
    state when its timestamp is strictly greater than the last committed
    timestamp. A sample with a stale, duplicate, or non-monotonic
    timestamp is rejected for state advancement entirely — it does not
    overwrite the last-known-good orientation. This guarantees that a
    later genuinely valid sample is compared against a correct prior,
    not against a corrupted one. A rejected sample also cannot trigger
    the rotation fallback on its own frame.

    Note: if an exception occurs inside ``update()`` after the visual
    state was advanced, the IMU state may be one frame ahead of the
    visual state for exactly one subsequent call. That call will not
    produce an IMU fallback (adjacency check fails), and the two states
    re-synchronise from the following frame onward. This is an
    acceptable, self-healing edge case; ``update()`` is not wrapped in
    a ``try/finally`` to avoid changing existing exception semantics.
    """

    def __init__(
        self,
        shi_tomasi_quality: float = SHI_TOMASI_QUALITY_LEVEL,
        shi_tomasi_max_corners: int = SHI_TOMASI_MAX_CORNERS,
        lk_window_size: Tuple[int, int] = LK_WINDOW_SIZE,
        ransac_threshold: float = RANSAC_REPROJ_THRESHOLD,
        mask_buffer_pixels: int = MASK_BUFFER_PIXELS,
        min_inliers: int = DEFAULT_MIN_INLIERS,
        min_inlier_ratio: float = DEFAULT_MIN_INLIER_RATIO,
        lk_max_level: int = LK_MAX_LEVEL,
        lk_criteria: Optional[Tuple[int, int, float]] = None,
        feature_replenish_every: int = DEFAULT_FEATURE_REPLENISH_EVERY,
        min_replenish_points: Optional[int] = None,
        camera_intrinsics_K=None,
        T_CAM_IMU_rotation=None,
    ):
        self.shi_tomasi_quality = shi_tomasi_quality
        self.shi_tomasi_max_corners = int(shi_tomasi_max_corners)
        self.lk_window_size = lk_window_size
        self.ransac_threshold = ransac_threshold
        self.mask_buffer_pixels = mask_buffer_pixels

        # Engineering defaults, not paper-specified.
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)

        # LK tuning. Defaults match OpenCV's own defaults, so passing
        # the module constants preserves pre-optimization behaviour.
        self.lk_max_level = int(lk_max_level)
        self.lk_criteria = (
            LK_TERM_CRITERIA if lk_criteria is None else lk_criteria
        )

        # Replenishment schedule.
        self.feature_replenish_every = max(
            1, int(feature_replenish_every)
        )
        if min_replenish_points is None:
            # Below this count the validity gate cannot plausibly pass
            # even if every surviving point were an inlier, so there is
            # no benefit to continuing to reuse them. Use a floor that
            # gives RANSAC headroom (>= 4x min_inliers, and at least 32).
            computed = max(
                self.min_inliers * 4,
                32,
            )
            min_replenish_points = computed
        self.min_replenish_points = max(
            MIN_POINTS_FOR_HOMOGRAPHY, int(min_replenish_points)
        )

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_points: Optional[np.ndarray] = None
        self._frame_index: int = -1

        # Reusable mask buffer (avoid per-frame full-frame allocation).
        self._mask_buffer: Optional[np.ndarray] = None

        # ---- Optional IMU rotation fallback ------------------------- #
        self._K = _validate_intrinsics_K(camera_intrinsics_K)
        self._R_CI = _validate_extrinsic_rotation(T_CAM_IMU_rotation)

        self._imu_enabled = (
            self._K is not None and self._R_CI is not None
        )

        if self._imu_enabled:
            try:
                self._K_inv = np.linalg.inv(self._K)
                self._R_CI_T = self._R_CI.T.copy()
            except np.linalg.LinAlgError:
                self._K = None
                self._R_CI = None
                self._K_inv = None
                self._R_CI_T = None
                self._imu_enabled = False
        else:
            self._K_inv = None
            self._R_CI_T = None

        # Diagnostic only when the caller supplied something but it was
        # rejected. Silent when the caller did not attempt the IMU path.
        _imu_params_supplied = (
            camera_intrinsics_K is not None
            or T_CAM_IMU_rotation is not None
        )
        if _imu_params_supplied and not self._imu_enabled:
            print(
                "[CameraMotionEstimator] IMU rotation path disabled: "
                "camera_intrinsics_K (well-conditioned 3x3 or "
                "(fx,fy,cx,cy)) and T_CAM_IMU_rotation (proper 3x3 or "
                "4x4 rotation with det≈+1 and R^T R≈I) must both be "
                "valid."
            )

        # Per-frame IMU state.
        self._prev_imu_q: Optional[np.ndarray] = None
        self._prev_imu_ts: Optional[float] = None
        self._prev_imu_frame_index: Optional[int] = None
        # ------------------------------------------------------------- #

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def update(
        self,
        frame: np.ndarray,
        tracked_objects,
        gray: Optional[np.ndarray] = None,
        imu_orientation: Optional[np.ndarray] = None,
        imu_timestamp: Optional[float] = None,
    ) -> CameraMotionResult:
        """
        frame : current BGR frame (used only for shape / fallback gray).
        tracked_objects : list of TrackedObject.
        gray : optional precomputed full-resolution grayscale image. If
               provided, the internal cv2.cvtColor is skipped.
        imu_orientation : optional body-to-world quaternion in Hamilton
               order ``(w, x, y, z)``. Used only when the constructor
               received a valid ``camera_intrinsics_K`` and
               ``T_CAM_IMU_rotation``. Malformed input is ignored
               gracefully (no exception) and the previous valid
               orientation state is preserved.
        imu_timestamp : optional float seconds. A sample is only
               committed to internal state when its timestamp is
               strictly greater than the previous committed sample's
               timestamp. Non-monotonic or duplicate-timestamp samples
               are rejected for state advancement and cannot trigger
               the rotation fallback.
        """
        self._frame_index += 1
        frame_index = self._frame_index

        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        mask = self._build_background_mask(gray.shape, tracked_objects)

        # --- First frame: initialize state. ---------------------------- #
        if self._prev_gray is None:
            self._prev_gray = gray
            self._prev_points = self._detect_features(gray, mask)
            n = 0 if self._prev_points is None else len(self._prev_points)
            result = CameraMotionResult(
                valid=False,
                frame_index=frame_index,
                num_background_points=n,
            )
            return self._finalize(result, imu_orientation, imu_timestamp)

        # --- Unavoidable recovery case --------------------------------- #
        if (self._prev_points is None
                or len(self._prev_points) < MIN_POINTS_FOR_HOMOGRAPHY):
            self._prev_points = self._detect_features(self._prev_gray, mask)
            n = 0 if self._prev_points is None else len(self._prev_points)

            result = CameraMotionResult(
                valid=False,
                frame_index=frame_index,
                num_background_points=n,
            )
            self._prev_gray = gray
            self._prev_points = self._detect_features(gray, mask)
            return self._finalize(result, imu_orientation, imu_timestamp)

        # --- Lucas-Kanade sparse optical flow. ------------------------- #
        curr_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            self._prev_points,
            None,
            winSize=self.lk_window_size,
            maxLevel=self.lk_max_level,
            criteria=self.lk_criteria,
            flags=0,
            minEigThreshold=LK_MIN_EIG_THRESHOLD,
        )

        if curr_points is None or status is None:
            result = CameraMotionResult(
                valid=False,
                frame_index=frame_index,
                num_background_points=len(self._prev_points),
            )
            self._prev_gray = gray
            self._prev_points = self._detect_features(gray, mask)
            return self._finalize(result, imu_orientation, imu_timestamp)

        status = status.reshape(-1)
        prev_pts = self._prev_points.reshape(-1, 2)
        curr_pts = curr_points.reshape(-1, 2)

        # --- Keep only successfully tracked, in-bounds correspondences. #
        h, w = gray.shape[:2]
        good = status == 1
        good &= (prev_pts[:, 0] >= 0) & (prev_pts[:, 0] < w)
        good &= (prev_pts[:, 1] >= 0) & (prev_pts[:, 1] < h)
        good &= (curr_pts[:, 0] >= 0) & (curr_pts[:, 0] < w)
        good &= (curr_pts[:, 1] >= 0) & (curr_pts[:, 1] < h)

        prev_pts = prev_pts[good].astype(np.float32)
        curr_pts = curr_pts[good].astype(np.float32)

        if len(prev_pts) < MIN_POINTS_FOR_HOMOGRAPHY:
            result = CameraMotionResult(
                valid=False,
                frame_index=frame_index,
                num_background_points=len(prev_pts),
            )
            self._prev_gray = gray
            self._prev_points = self._detect_features(gray, mask)
            return self._finalize(result, imu_orientation, imu_timestamp)

        # --- RANSAC homography. ---------------------------------------- #
        H, inlier_mask = cv2.findHomography(
            prev_pts,
            curr_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
        )

        if H is None or inlier_mask is None:
            result = CameraMotionResult(
                valid=False,
                frame_index=frame_index,
                num_background_points=len(prev_pts),
                prev_points=prev_pts,
                curr_points=curr_pts,
            )
            self._prev_gray = gray
            self._prev_points = self._select_next_prev_points(
                curr_pts, gray, mask, frame_index
            )
            return self._finalize(result, imu_orientation, imu_timestamp)

        inlier_mask = inlier_mask.reshape(-1).astype(bool)
        num_inliers = int(inlier_mask.sum())
        num_tracked = int(len(prev_pts))
        inlier_ratio = (num_inliers / num_tracked) if num_tracked > 0 else 0.0

        # --- Validity gate (engineering criteria, see class docstring) - #
        if (num_inliers < self.min_inliers
                or inlier_ratio < self.min_inlier_ratio):
            result = CameraMotionResult(
                valid=False,
                frame_index=frame_index,
                num_background_points=num_tracked,
                num_inliers=num_inliers,
                prev_points=prev_pts,
                curr_points=curr_pts,
            )
            self._prev_gray = gray
            self._prev_points = self._select_next_prev_points(
                curr_pts, gray, mask, frame_index
            )
            return self._finalize(result, imu_orientation, imu_timestamp)

        # --- Camera translation from RANSAC INLIERS ONLY. -------------- #
        inlier_prev = prev_pts[inlier_mask]
        inlier_curr = curr_pts[inlier_mask]
        disp = inlier_curr - inlier_prev
        camera_translation: Tuple[float, float] = (
            float(np.median(disp[:, 0])),
            float(np.median(disp[:, 1])),
        )

        result = CameraMotionResult(
            valid=True,
            homography=H,
            camera_translation=camera_translation,
            num_background_points=num_tracked,
            num_inliers=num_inliers,
            frame_index=frame_index,
            prev_points=prev_pts,
            curr_points=curr_pts,
        )

        self._prev_gray = gray
        self._prev_points = self._select_next_prev_points(
            curr_pts, gray, mask, frame_index
        )

        return self._finalize(result, imu_orientation, imu_timestamp)

    # ------------------------------------------------------------------ #
    # IMU rotation fallback
    # ------------------------------------------------------------------ #
    def _finalize(
        self,
        result: CameraMotionResult,
        imu_orientation,
        imu_timestamp,
    ) -> CameraMotionResult:
        """Attach the IMU rotation homography if available, and advance
        the internal IMU state. Called at every return point of update().
        """
        if not self._imu_enabled:
            return result

        q_curr = _validate_imu_orientation(imu_orientation)
        ts_curr = _validate_imu_timestamp(imu_timestamp)

        # Advance internal state only when the sample is:
        #   * a valid quaternion with a valid timestamp, AND
        #   * strictly newer than the last committed sample (if any).
        #
        # A non-monotonic (equal or earlier) timestamp is rejected for
        # state advancement entirely. This preserves the last known-good
        # state so the next monotonic sample is compared against a
        # correct prior. A rejected sample also cannot trigger the
        # rotation fallback on its own frame.
        advance_state = (
            q_curr is not None
            and ts_curr is not None
            and (
                self._prev_imu_ts is None
                or ts_curr > self._prev_imu_ts
            )
        )

        # Compute the rotation homography only when the state-advance
        # gate passes AND the previous committed sample was taken on the
        # immediately preceding video frame. Together these rules ensure
        # the pair (prev, curr) used for the homography is genuinely
        # frame-to-frame consecutive in both time and video frame index.
        H_rotation: Optional[np.ndarray] = None
        if (
            advance_state
            and self._prev_imu_q is not None
            and self._prev_imu_frame_index is not None
            and self._prev_imu_frame_index == self._frame_index - 1
        ):
            H_rotation = self._rotation_homography(
                self._prev_imu_q, q_curr
            )

        if advance_state:
            self._prev_imu_q = q_curr
            self._prev_imu_ts = ts_curr
            self._prev_imu_frame_index = self._frame_index

        # Attach to result without blending.
        if result.valid:
            return replace(
                result,
                homography_source=HOMOGRAPHY_SOURCE_VISUAL_FULL,
            )
        if H_rotation is not None:
            return replace(
                result,
                homography=H_rotation,
                camera_translation=None,
                homography_source=HOMOGRAPHY_SOURCE_IMU_ROTATION_ONLY,
            )
        return result

    def _rotation_homography(
        self,
        q_prev: np.ndarray,
        q_curr: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Compute the pure-rotation image homography between two camera
        poses given the body-to-world quaternions of the intermediate
        IMU poses, plus the pre-stored camera intrinsics and R_CI.

            R_delta_C  = R_CI @ R_WB_curr.T @ R_WB_prev @ R_CI.T
            H_rotation = K @ R_delta_C @ K^-1

        Returns a normalized 3x3 homography mapping previous-image pixels
        to current-image pixels, or None if the intermediate matrices are
        non-finite or non-normalizable.
        """
        try:
            R_WB_prev = _quat_to_rotmat(q_prev)
            R_WB_curr = _quat_to_rotmat(q_curr)

            tmp1 = self._R_CI @ R_WB_curr.T
            tmp2 = R_WB_prev @ self._R_CI_T
            R_delta_C = tmp1 @ tmp2

            tmp3 = self._K @ R_delta_C
            H = tmp3 @ self._K_inv
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return None

        return _normalize_homography(H)

    # ------------------------------------------------------------------ #
    # Internals (unchanged from the pre-IMU version)
    # ------------------------------------------------------------------ #
    def _select_next_prev_points(
        self,
        curr_pts: np.ndarray,
        gray: np.ndarray,
        mask: Optional[np.ndarray],
        frame_index: int,
    ) -> Optional[np.ndarray]:
        """
        Decide the previous-points set for the next frame.

        - On scheduled replenishment frames, or when the surviving
          in-bounds tracked count is too small, run a fresh Shi-Tomasi
          detection on the current frame (using the current mask).
        - Otherwise reuse the current frame's tracked points, after
          dropping any that now lie inside a masked (foreground) region
          and any that fell out of the image bounds (defensive: the
          caller already filtered those, but recycled points travel
          through a new mask so we re-check).

        Returns an (N, 1, 2) float32 array (matching the shape produced
        by cv2.goodFeaturesToTrack) or None.
        """
        if (frame_index % self.feature_replenish_every == 0
                or len(curr_pts) < self.min_replenish_points):
            return self._detect_features(gray, mask)

        if curr_pts.size == 0:
            return self._detect_features(gray, mask)

        h, w = gray.shape[:2]
        xs = curr_pts[:, 0]
        ys = curr_pts[:, 1]
        valid = (
            (xs >= 0.0) & (xs < w) & (ys >= 0.0) & (ys < h)
        )

        if mask is not None and valid.any():
            xi = np.clip(xs.astype(np.int32), 0, w - 1)
            yi = np.clip(ys.astype(np.int32), 0, h - 1)
            # mask is uint8, 255=background, 0=masked foreground.
            valid &= mask[yi, xi] > 0

        if not valid.any():
            return self._detect_features(gray, mask)

        filtered = curr_pts[valid].astype(np.float32)
        if len(filtered) < MIN_POINTS_FOR_HOMOGRAPHY:
            return self._detect_features(gray, mask)

        return filtered.reshape(-1, 1, 2)

    def _build_background_mask(self, shape, tracked_objects) -> np.ndarray:
        """
        White (255) = background, Black (0) = tracked object region.
        Each tracked-object bbox is expanded by `mask_buffer_pixels`.
        The underlying buffer is reused across calls (same image shape)
        and simply refilled with 255 each time.
        """
        h, w = shape[:2]

        if (self._mask_buffer is None
                or self._mask_buffer.shape != (h, w)
                or self._mask_buffer.dtype != np.uint8):
            self._mask_buffer = np.empty((h, w), dtype=np.uint8)
        mask = self._mask_buffer
        mask.fill(255)

        if tracked_objects is None:
            return mask

        b = self.mask_buffer_pixels
        for obj in tracked_objects:
            x1, y1, x2, y2 = obj.bbox
            x1i = max(0, int(x1) - b)
            y1i = max(0, int(y1) - b)
            x2i = min(w - 1, int(x2) + b)
            y2i = min(h - 1, int(y2) + b)
            if x2i <= x1i or y2i <= y1i:
                continue
            mask[y1i:y2i, x1i:x2i] = 0

        return mask

    def _detect_features(
        self,
        gray: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.shi_tomasi_max_corners,
            qualityLevel=self.shi_tomasi_quality,
            minDistance=7,
            mask=mask,
            blockSize=7,
        )
        return corners