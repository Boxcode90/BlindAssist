"""
Focused tests for object_optical_flow.py.

Run from the BlindAssist project directory:
    python -m pip install numpy opencv-python
    python -m unittest -v test_object_optical_flow.py

Synthetic tests only; no camera or video file is required.
"""

import unittest
import cv2
import numpy as np

from motion.object_optical_flow import ObjectOpticalFlowEstimator


class DummyTrackedObject:
    def __init__(self, track_id=1, bbox=(80.0, 60.0, 240.0, 200.0),
                 class_name="test_object"):
        self.track_id = track_id
        self.class_name = class_name
        self.bbox = bbox


def make_texture(seed=0, height=240, width=320):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (height, width), dtype=np.uint8)
    gray = cv2.GaussianBlur(noise, (5, 5), 0.8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def similarity_homography(scale, degrees, center=(160.0, 120.0)):
    radians = np.radians(degrees)
    cosine, sine = np.cos(radians), np.sin(radians)
    cx, cy = center
    a, b = scale * cosine, -scale * sine
    d, e = scale * sine, scale * cosine
    return np.array([
        [a, b, cx - a * cx - b * cy],
        [d, e, cy - d * cx - e * cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def run_pair(estimator, previous, current, obj, homography=None,
             previous_bbox=None):
    """Prime estimator with previous frame, then measure previous -> current."""
    first = estimator.update(previous, [obj], 0, 0.0)
    if first != []:
        raise AssertionError("First update should initialise and return [].")

    kwargs = {}
    if homography is not None:
        kwargs["homography"] = homography
    if previous_bbox is not None:
        kwargs["previous_bboxes"] = {obj.track_id: previous_bbox}

    results = estimator.update(current, [obj], 1, 1.0, **kwargs)
    if len(results) != 1:
        raise AssertionError(f"Expected one result, got {len(results)}.")
    return results[0]


class TestObjectOpticalFlow(unittest.TestCase):

    def test_a_stationary_background_translation_is_compensated(self):
        H = np.array([[1., 0., 5.], [0., 1., 3.], [0., 0., 1.]])
        prev = make_texture(10)
        curr = cv2.warpPerspective(prev, H, (320, 240))
        obj = DummyTrackedObject()
        est = ObjectOpticalFlowEstimator(flow_scale=1.0, return_roi_flow=True)
        r = run_pair(est, prev, curr, obj, H, obj.bbox)

        self.assertTrue(r.compensation_valid)
        self.assertEqual(r.roi_alignment, "previous_bbox")
        self.assertGreater(r.flow_pixel_count, 0)
        self.assertLess(r.compensated_median_flow_magnitude, 1.5)
        self.assertGreater(r.median_flow_magnitude, 2.0)

    def test_b_stationary_background_rotation_and_scale_are_compensated(self):
        H = similarity_homography(1.05, 3.0)
        prev = make_texture(20)
        curr = cv2.warpPerspective(prev, H, (320, 240))
        obj = DummyTrackedObject(bbox=(90., 70., 230., 190.))
        est = ObjectOpticalFlowEstimator(flow_scale=1.0)
        r = run_pair(est, prev, curr, obj, H, obj.bbox)

        self.assertTrue(r.compensation_valid)
        self.assertGreater(r.median_flow_magnitude, 0.5)
        self.assertLess(r.compensated_median_flow_magnitude, 1.5)

    def test_c_independent_object_motion_survives_camera_compensation(self):
        H_bg = similarity_homography(1.03, 2.0)
        H_obj = H_bg @ np.array([
            [1., 0., 15.], [0., 1., 0.], [0., 0., 1.]
        ])
        prev = make_texture(30)
        bg = cv2.warpPerspective(prev, H_bg, (320, 240))
        ob = cv2.warpPerspective(prev, H_obj, (320, 240))

        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[40:220, 60:260] = 255
        curr = np.where(mask[..., None].astype(bool), ob, bg)

        obj = DummyTrackedObject(bbox=(90., 70., 230., 190.))
        est = ObjectOpticalFlowEstimator(flow_scale=1.0)
        r = run_pair(est, prev, curr, obj, H_bg, obj.bbox)

        self.assertTrue(r.compensation_valid)
        self.assertGreater(r.compensated_median_flow_dx, 3.0)
        self.assertGreater(r.compensated_median_flow_magnitude, 3.0)

    def test_d_invalid_homographies_disable_compensation_but_keep_raw_flow(self):
        prev = make_texture(40)
        H_valid = np.array([[1., 0., 4.], [0., 1., 2.], [0., 0., 1.]])
        curr = cv2.warpPerspective(prev, H_valid, (320, 240))
        bad_matrices = [
            None,
            np.eye(2),
            np.array([[1., 0., np.nan], [0., 1., 0.], [0., 0., 1.]]),
            np.zeros((3, 3)),
            np.array([[1., 0., 0.], [0., 1., 0.], [1e10, 0., 1.]]),
        ]
        obj = DummyTrackedObject()

        for bad_H in bad_matrices:
            with self.subTest(homography=repr(bad_H)):
                # Fresh estimator for every case: no frame-state leakage.
                est = ObjectOpticalFlowEstimator(flow_scale=1.0)
                r = run_pair(est, prev, curr, obj, bad_H, obj.bbox)
                self.assertFalse(r.compensation_valid)
                self.assertIsNone(r.compensated_median_flow_dx)
                self.assertEqual(r.compensated_flow_pixel_count, 0)
                self.assertGreater(r.flow_pixel_count, 0)
                self.assertIsNotNone(r.median_flow_dx)

    def test_e_absolute_sample_threshold_rejects_compensation(self):
        prev = make_texture(50)
        H = np.array([[1., 0., 3.], [0., 1., 2.], [0., 0., 1.]])
        curr = cv2.warpPerspective(prev, H, (320, 240))
        obj = DummyTrackedObject()
        est = ObjectOpticalFlowEstimator(
            flow_scale=1.0, min_compensated_samples=100_000
        )
        r = run_pair(est, prev, curr, obj, H, obj.bbox)

        self.assertFalse(r.compensation_valid)
        self.assertIsNone(r.compensated_median_flow_dx)
        self.assertEqual(r.compensated_flow_pixel_count, 0)
        self.assertGreater(r.flow_pixel_count, 0)

    def test_e2_valid_ratio_threshold_rejects_projective_samples(self):
        prev = make_texture(60)
        curr = prev.copy()
        obj = DummyTrackedObject()

        # H_inv has w = 0.01*x - 1.6. With w_eps=0.5, a substantial
        # section of the ROI is invalid, so its valid ratio is below 0.95.
        H_inv = np.array([
            [1., 0., 0.],
            [0., 1., 0.],
            [0.01, 0., -1.6],
        ])
        H = np.linalg.inv(H_inv)
        est = ObjectOpticalFlowEstimator(
            flow_scale=1.0,
            compensation_w_eps=0.5,
            min_compensated_samples=4,
            min_compensated_valid_ratio=0.95,
        )
        r = run_pair(est, prev, curr, obj, H, obj.bbox)

        self.assertFalse(r.compensation_valid)
        self.assertIsNone(r.compensated_median_flow_dx)
        self.assertEqual(r.compensated_flow_pixel_count, 0)
        self.assertGreater(r.flow_pixel_count, 0)

    def test_f_raw_flow_is_identical_with_none_or_omitted_homography(self):
        prev = make_texture(70)
        H = np.array([[1., 0., 5.], [0., 1., 2.], [0., 0., 1.]])
        curr = cv2.warpPerspective(prev, H, (320, 240))
        obj = DummyTrackedObject()

        est_a = ObjectOpticalFlowEstimator(flow_scale=1.0)
        est_b = ObjectOpticalFlowEstimator(flow_scale=1.0)
        ra = run_pair(est_a, prev, curr, obj, homography=None)
        rb = run_pair(est_b, prev, curr, obj)

        for field in (
            "median_flow_dx", "median_flow_dy", "median_flow_magnitude",
            "mean_flow_magnitude", "flow_pixel_count",
        ):
            with self.subTest(field=field):
                self.assertEqual(getattr(ra, field), getattr(rb, field))

    def test_g_current_bbox_fallback_is_explicit(self):
        prev = make_texture(80)
        obj = DummyTrackedObject()
        est = ObjectOpticalFlowEstimator(flow_scale=1.0)
        r = run_pair(est, prev, prev.copy(), obj)
        self.assertEqual(r.roi_alignment, "current_bbox_fallback")


if __name__ == "__main__":
    unittest.main(verbosity=2)
