"""
Focused robustness tests for CameraMotionEstimator.

These use synthetic images and monkeypatch cv2 functions to exercise the
validity gate deterministically. They verify which code paths publish or
suppress a camera estimate. They do NOT claim to fix any observed production
behaviour.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# Import path tolerance: match the convention in test_motion_fusion.py.
try:
    from motion.camera_motion import (
        CameraMotionEstimator,
        CameraMotionResult,
    )
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from motion.camera_motion import (
        CameraMotionEstimator,
        CameraMotionResult,
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _synthetic_texture(h: int = 240, w: int = 320, seed: int = 0) -> np.ndarray:
    """
    Grid + blobs. Rich in corners so goodFeaturesToTrack / LK have plenty
    of material, and LK has unambiguous structure to track.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), dtype=np.uint8)
    for i in range(0, h, 25):
        cv2.line(img, (0, i), (w, i), 180, 1)
    for j in range(0, w, 25):
        cv2.line(img, (j, 0), (j, h), 180, 1)
    for _ in range(40):
        cx = int(rng.integers(15, w - 15))
        cy = int(rng.integers(15, h - 15))
        cv2.circle(img, (cx, cy), 4, 255, -1)
    return img


def _translate(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        img, M, (img.shape[1], img.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def _make_estimator(**kwargs) -> CameraMotionEstimator:
    return CameraMotionEstimator(**kwargs)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_valid_small_translation_is_published():
    """A textured frame shifted by a few pixels should be published as
    valid with a translation close to the true shift."""
    img1 = _synthetic_texture()
    img2 = _translate(img1, dx=3.0, dy=2.0)

    est = _make_estimator()
    r1 = est.update(img1, tracked_objects=[], gray=img1)
    assert r1.valid is False  # first frame: no previous

    r2 = est.update(img2, tracked_objects=[], gray=img2)
    assert r2.valid is True
    assert r2.camera_translation is not None
    dx, dy = r2.camera_translation
    assert abs(dx - 3.0) < 1.0, f"dx={dx}, expected ~3.0"
    assert abs(dy - 2.0) < 1.0, f"dy={dy}, expected ~2.0"
    assert r2.num_inliers >= 8
    assert r2.num_inliers / r2.num_background_points >= 0.5


def test_static_identical_frames_yield_zero_translation():
    """Identical frames: LK displacement is zero; estimator should publish
    valid=True with translation approximately (0, 0)."""
    img = _synthetic_texture()
    est = _make_estimator()

    r1 = est.update(img, tracked_objects=[], gray=img)
    assert r1.valid is False

    r2 = est.update(img.copy(), tracked_objects=[], gray=img.copy())
    assert r2.valid is True
    assert r2.camera_translation is not None
    dx, dy = r2.camera_translation
    assert abs(dx) < 0.5
    assert abs(dy) < 0.5


def test_failed_homography_returns_invalid_and_none(monkeypatch):
    """cv2.findHomography returning (None, None) must produce valid=False
    and camera_translation=None."""
    img = _synthetic_texture()

    def fake_homography(*args, **kwargs):
        return None, None

    monkeypatch.setattr(cv2, "findHomography", fake_homography)

    est = _make_estimator()
    est.update(img, tracked_objects=[], gray=img)
    r = est.update(img.copy(), tracked_objects=[], gray=img.copy())

    assert r.valid is False
    assert r.camera_translation is None


def test_insufficient_inliers_returns_invalid_and_none(monkeypatch):
    """A homography supported by fewer than min_inliers must be rejected,
    even though cv2.findHomography returned a matrix."""
    img = _synthetic_texture()

    def fake_homography(prev_pts, curr_pts, *args, **kwargs):
        n = prev_pts.shape[0]
        H = np.eye(3, dtype=np.float64)
        mask = np.zeros((n, 1), dtype=np.uint8)
        mask[:3] = 1  # 3 inliers, below default min_inliers=8
        return H, mask

    monkeypatch.setattr(cv2, "findHomography", fake_homography)

    est = _make_estimator(min_inliers=8, min_inlier_ratio=0.5)
    est.update(img, tracked_objects=[], gray=img)
    r = est.update(img.copy(), tracked_objects=[], gray=img.copy())

    assert r.valid is False
    assert r.camera_translation is None
    assert r.num_inliers == 3


def test_insufficient_inlier_ratio_returns_invalid_and_none(monkeypatch):
    """A homography supported by 8 inliers but with inlier ratio < 0.5
    must be rejected even though the absolute count meets min_inliers."""
    img = _synthetic_texture()

    captured = {}

    def fake_homography(prev_pts, curr_pts, *args, **kwargs):
        n = int(prev_pts.shape[0])
        captured["n_tracked"] = n
        H = np.eye(3, dtype=np.float64)
        mask = np.zeros((n, 1), dtype=np.uint8)
        mask[:8] = 1
        return H, mask

    monkeypatch.setattr(cv2, "findHomography", fake_homography)

    est = _make_estimator(min_inliers=8, min_inlier_ratio=0.5)
    est.update(img, tracked_objects=[], gray=img)
    r = est.update(img.copy(), tracked_objects=[], gray=img.copy())

    n = captured["n_tracked"]
    # Precondition: 8 inliers must be strictly < 50% of tracked points,
    # otherwise this test does not exercise the inlier-ratio branch.
    assert n > 16, (
        f"synthetic texture produced only {n} tracked points; "
        f"8 inliers would not be < 50%. Test data is not exercising "
        f"the inlier-ratio branch."
    )

    assert r.valid is False
    assert r.camera_translation is None
    assert r.num_inliers == 8
    assert r.num_background_points == n
    assert r.num_inliers / r.num_background_points < 0.5


def test_state_advances_after_failed_homography(monkeypatch):
    """After an invalid estimate, previous-frame state must still be
    updated so the next frame can be estimated normally."""
    img1 = _synthetic_texture(seed=0)
    img2 = _synthetic_texture(seed=1)

    call_count = {"n": 0}
    original = cv2.findHomography

    def fake_homography(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return None, None
        return original(*args, **kwargs)

    monkeypatch.setattr(cv2, "findHomography", fake_homography)

    est = _make_estimator()
    est.update(img1, tracked_objects=[], gray=img1)
    r_fail = est.update(img2, tracked_objects=[], gray=img2)
    assert r_fail.valid is False

    # Next call uses the real findHomography. Identical frames -> identity.
    r_ok = est.update(img2.copy(), tracked_objects=[], gray=img2.copy())
    assert r_ok.valid is True
    assert r_ok.camera_translation is not None
    dx, dy = r_ok.camera_translation
    assert abs(dx) < 0.5
    assert abs(dy) < 0.5


def test_state_advances_after_insufficient_inliers(monkeypatch):
    """Same as above, but for the inlier-gate rejection path."""
    img1 = _synthetic_texture(seed=0)
    img2 = _synthetic_texture(seed=1)

    call_count = {"n": 0}
    original = cv2.findHomography

    def fake_homography(prev_pts, curr_pts, *args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            n = prev_pts.shape[0]
            H = np.eye(3, dtype=np.float64)
            mask = np.zeros((n, 1), dtype=np.uint8)
            mask[:3] = 1
            return H, mask
        return original(prev_pts, curr_pts, *args, **kwargs)

    monkeypatch.setattr(cv2, "findHomography", fake_homography)

    est = _make_estimator()
    est.update(img1, tracked_objects=[], gray=img1)
    r_fail = est.update(img2, tracked_objects=[], gray=img2)
    assert r_fail.valid is False
    assert r_fail.camera_translation is None
    assert r_fail.num_inliers == 3

    r_ok = est.update(img2.copy(), tracked_objects=[], gray=img2.copy())
    assert r_ok.valid is True
    assert r_ok.camera_translation is not None