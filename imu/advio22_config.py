"""
ADVIO sequence 22 dataset-specific configuration.

This module only builds an :class:`ImuConfig` for the existing
``backend.imu.imu_pipeline`` module and exposes camera-calibration
constants separately. It does not modify the pipeline, implement ARKit
parsing, or integrate camera motion.

Camera calibration constants below are for ADVIO sequences 20–23
(iPhone). They are intentionally kept outside ``ImuConfig`` and must not
be applied inside the orientation estimator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from .imu_pipeline import ImuConfig, StreamConfig


# ---------------------------------------------------------------------
# ADVIO sequences 20–23 — iPhone camera calibration (iphone-04.yaml)
# ---------------------------------------------------------------------

ADVIO_22_IMAGE_SIZE: Tuple[int, int] = (720, 1280)

# (fx, fy, cx, cy)
ADVIO_22_INTRINSICS: Tuple[float, float, float, float] = (
    1081.1,
    1082.1,
    359.59,
    640.79,
)

# Radial-tangential distortion coefficients (k1, k2, p1, p2)
ADVIO_22_DISTORTION: Tuple[float, float, float, float] = (
    0.0556,
    -0.0454,
    0.0009,
    -0.0018,
)

# Complete 4x4 T_cam_imu from the official ADVIO iphone-04.yaml, for
# sequences 20–23. Row-major. This is the camera-from-IMU transform and
# must be applied only where a camera/IMU extrinsic is explicitly needed;
# it is NOT used inside the orientation estimator.
ADVIO_22_T_CAM_IMU: Tuple[
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
] = (
    (
        0.9999763379093255,
        -0.004079205042965442,
        -0.005539287650170447,
        -0.008977668364731128,
    ),
    (
        -0.004066386342107199,
        -0.9999890330121858,
        0.0023234365646622014,
        0.07557012320238939,
    ),
    (
        -0.00554870467502187,
        -0.0023008567036498766,
        -0.9999819588046867,
        -0.005545773942541918,
    ),
    (0.0, 0.0, 0.0, 1.0),
)


# ---------------------------------------------------------------------
# IMU configuration
# ---------------------------------------------------------------------

def build_advio22_config(dataset_root: str | Path) -> ImuConfig:
    """Return the IMU configuration for ADVIO sequence 22.

    Expected layout::

        <dataset_root>/iphone/accelerometer.csv
        <dataset_root>/iphone/gyroscope.csv
        <dataset_root>/iphone/magnetometer.csv

    All three streams are headerless CSVs with timestamp in column 0 and
    the three sensor axes in columns 1, 2, 3. Timestamps are already in
    seconds, so the timestamp scale is 1.0.

    Sensor scales
    -------------
    - Accelerometer: 1.0. The supplied ADVIO CSVs already contain
      acceleration values whose median magnitude is around 9.68, i.e.
      close to standard gravity in m/s². Do not multiply by 9.80665.

      Note: the ADVIO README describes accelerometer units generically,
      but the numerical scale in the supplied accelerometer.csv is
      already approximately m/s² (mean magnitude ≈ 9.806, median ≈ 9.676,
      per-axis means ≈ (−0.122, 9.400, 2.457)). Applying a further
      unit conversion would double-count gravity. This discrepancy
      between the generic README description and the actual numeric
      scale of this file is documented here deliberately.
    - Gyroscope: 1.0. Unit assumption pending verification — the ADVIO
      README confirms the Apple device coordinate frame for the gyro
      stream but does not explicitly state its units. Raw values are
      preserved as-is until the unit is confirmed.
    - Magnetometer: 1.0 (μT). Magnetometer heading correction remains
      disabled in the pipeline.

    Axis mapping and signs are kept at identity. No axis permutation is
    invented here.
    """
    root = Path(dataset_root)
    iphone_dir = root / "iphone"

    shared_stream_kwargs = dict(
        has_header=False,
        timestamp_column=0,
        timestamp_scale_to_seconds=1.0,
        value_columns=(1, 2, 3),
        axis_map=(0, 1, 2),
        axis_sign=(1.0, 1.0, 1.0),
    )

    accel = StreamConfig(
        path=iphone_dir / "accelerometer.csv",
        # Already ~m/s² in the supplied file; see build_advio22_config
        # docstring for the README/numeric-scale discrepancy note.
        value_scale=1.0,
        **shared_stream_kwargs,
    )

    gyro = StreamConfig(
        path=iphone_dir / "gyroscope.csv",
        # Preserve raw ADVIO gyro values; unit assumption pending
        # verification.
        value_scale=1.0,
        **shared_stream_kwargs,
    )

    mag = StreamConfig(
        path=iphone_dir / "magnetometer.csv",
        value_scale=1.0,  # μT
        **shared_stream_kwargs,
    )

    return ImuConfig(
        accel=accel,
        gyro=gyro,
        mag=mag,
        # Explicit assumption: sensor and video clocks share the same time
        # origin for this dataset/configuration.
        sensor_to_video_offset=0.0,
        # Approximate ADVIO calibration bias for sequences 20–23. The
        # estimator subtracts this vector from the measured gyro sample.
        gyro_bias=(-0.0066, 0.0065, -0.0063),
        # Remaining fields use pipeline defaults:
        #   max_interpolation_gap_s=0.05
        #   accel_correction_gain=1.0
        #   max_gyro_dt_s=0.2
        #   gravity_magnitude_tolerance=0.5
    )