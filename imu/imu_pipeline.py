"""
BlindAssistv2 — IMU pipeline.

Single-file implementation of the initial IMU subsystem. Intended to be
imported by ``backend/main.py`` and used through :class:`ImuPipeline`.
Does not modify or import any other project file.

=======================================================================
Coordinate-frame and quaternion conventions
=======================================================================

Quaternion component order
    (w, x, y, z), Hamilton convention.

Orientation
    ``q_wb`` represents the rotation from the *canonical body frame* B
    to the *world frame* W. A body-frame vector maps into world as

        v_w = R(q_wb) @ v_b

    and the world Z axis expressed in the body frame is

        R_wb^T @ (0, 0, 1) = R_bw @ (0, 0, 1).

World frame W
    - Right-handed, Z-up.
    - Gravity at rest is ``g_w = (0, 0, -9.80665)`` m/s^2.
    - Yaw is *undefined* without a calibrated magnetometer reference;
      only roll and pitch are observable from the accelerometer.
    - On initialization, yaw is fixed arbitrarily by the minimum-angle
      tilt correction. It is not a compass heading and drifts over time.

Canonical body frame B
    - Right-handed.
    - Produced by applying the configured per-axis mapping and signs
      to the raw CSV columns.
    - It does NOT have to coincide with the phone hardware axes.
    - It does NOT have to coincide with the camera frame.
    - At rest on a level surface, the accelerometer reads roughly
      ``a_b ≈ (0, 0, +9.80665)`` m/s^2 in this frame.

Timestamps
    - Canonical timestamps are in seconds.
    - Sensor time and video time are related by

          video_time = sensor_time + sensor_to_video_offset

      The offset must be supplied explicitly from measurement or a
      deliberate configuration decision. There is no implicit default;
      0.0 is only valid when the sensor and video clocks are known to
      share the same time origin. The offset is never inferred from
      wall-clock time.

Units
    - accel: m/s^2.
    - gyro:  rad/s.
    - mag:   whatever unit is configured via ``mag.value_scale``.
    This module never guesses magnetometer units (μT vs. Gauss).

Magnetometer heading correction
    Deliberately NOT implemented. Without a calibrated magnetometer and
    a documented world reference direction, yaw correction would be a
    guess. The magnetometer stream is still parsed and returned to the
    caller for future work.

Orientation initialization
    The estimator never claims a valid orientation until it has been
    initialized from a usable accelerometer sample whose magnitude is
    within ``gravity_magnitude_tolerance`` of ``GRAVITY_MAGNITUDE``.
    Gyro-only operation, high-magnitude dynamic acceleration, and
    free-fall readings cannot initialize orientation. Until
    initialization succeeds, ``update`` returns ``None`` and
    ``ImuSample.orientation_valid`` remains ``False``.

Accelerometer correction gating
    Gravity correction is applied only when the measured acceleration
    magnitude is within ``gravity_magnitude_tolerance`` of
    ``GRAVITY_MAGNITUDE``. During significant dynamic acceleration the
    measured direction is not a reliable gravity reference, so
    correction is skipped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


__all__ = [
    "GRAVITY_MAGNITUDE",
    "StreamConfig",
    "ImuConfig",
    "ImuSample",
    "ImuCSVReader",
    "ImuSynchronizer",
    "ImuOrientationEstimator",
    "ImuPipeline",
]


GRAVITY_MAGNITUDE: float = 9.80665  # m/s^2, standard gravity


# ---------------------------------------------------------------------
# Configuration value validation helpers
# ---------------------------------------------------------------------

def _require_finite_number(value: Any, name: str) -> float:
    """Return ``float(value)`` after strict numeric+finite validation.

    Booleans are rejected explicitly: ``bool`` is a subclass of ``int``
    in Python, so an unstrict check would silently accept ``True``/``False``
    as numeric 1/0.
    """
    if isinstance(value, bool):
        raise TypeError(f"{name} must be numeric, not bool.")
    if not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be numeric, got {type(value).__name__}."
        )
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}.")
    return v


def _require_non_negative_finite_number(value: Any, name: str) -> float:
    v = _require_finite_number(value, name)
    if v < 0.0:
        raise ValueError(f"{name} must be non-negative, got {v!r}.")
    return v


def _require_positive_finite_number(value: Any, name: str) -> float:
    v = _require_finite_number(value, name)
    if v <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {v!r}.")
    return v


def _require_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be a non-negative int, got {type(value).__name__}."
        )
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")
    return value


# ---------------------------------------------------------------------
# Quaternion helpers (w, x, y, z), Hamilton convention.
# ---------------------------------------------------------------------

def _quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_from_axis_angle(axis_hat: np.ndarray, angle: float) -> np.ndarray:
    half = 0.5 * angle
    s = math.sin(half)
    return np.array(
        [math.cos(half), s * axis_hat[0], s * axis_hat[1], s * axis_hat[2]],
        dtype=np.float64,
    )


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    return np.array(
        [
            [ww + xx - yy - zz, 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), ww - xx + yy - zz, 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), ww - xx - yy + zz],
        ],
        dtype=np.float64,
    )


def _quat_from_two_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return the shortest-arc quaternion rotating ``v_from`` to ``v_to``."""
    a = v_from / np.linalg.norm(v_from)
    b = v_to / np.linalg.norm(v_to)
    d = float(np.dot(a, b))
    if d > 1.0 - 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if d < -1.0 + 1e-9:
        # Antiparallel: 180° about an arbitrary perpendicular axis.
        tmp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(a[0])) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, tmp)
        n = float(np.linalg.norm(axis))
        if n < 1e-12:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        axis = axis / n
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)
    axis = np.cross(a, b)
    w = math.sqrt(0.5 * (1.0 + d))
    xyz = axis / (2.0 * w)
    return np.array([w, xyz[0], xyz[1], xyz[2]], dtype=np.float64)


def _quat_integrate_gyro(
    q: np.ndarray, omega_body: np.ndarray, dt: float
) -> np.ndarray:
    """Propagate ``q`` by a body-frame angular velocity over ``dt`` seconds."""
    wx, wy, wz = float(omega_body[0]), float(omega_body[1]), float(omega_body[2])
    omega_q = np.array([0.0, wx, wy, wz], dtype=np.float64)
    q_dot = 0.5 * _quat_multiply(q, omega_q)
    return _quat_normalize(q + q_dot * dt)


def _quat_apply_gravity_correction(
    q: np.ndarray, accel_body: np.ndarray, gain: float
) -> np.ndarray:
    """Correct roll/pitch toward the measured gravity direction."""
    norm = float(np.linalg.norm(accel_body))
    if norm < 1e-6:
        return q
    a_meas = accel_body / norm  # measured +Z_world in body frame
    r_wb = _quat_to_rotmat(q)
    a_est = r_wb.T[:, 2]  # predicted +Z_world in body frame

    axis = np.cross(a_meas, a_est)
    sin_angle = float(np.linalg.norm(axis))
    if sin_angle < 1e-9:
        return q
    cos_angle = float(np.dot(a_meas, a_est))
    angle = math.atan2(sin_angle, cos_angle)
    axis_hat = axis / sin_angle
    q_corr = _quat_from_axis_angle(axis_hat, gain * angle)
    return _quat_normalize(_quat_multiply(q, q_corr))


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

@dataclass
class StreamConfig:
    """Configuration for reading a single IMU CSV stream.

    The reader never guesses units, axis orders, or sign conventions.
    Every column index, scale factor, and sign must be given explicitly.

    Attribute semantics
    -------------------
    path
        CSV file path.
    has_header
        ``True`` if the first line is a header row.
    timestamp_column
        Non-negative index of the timestamp column in the CSV. Must not
        appear in ``value_columns``.
    timestamp_scale_to_seconds
        Positive finite multiplier applied to raw timestamps to obtain
        seconds. Choose it from the source CSV's native unit:

            Source unit      Multiplier
            seconds          1.0
            milliseconds     0.001
            microseconds     0.000001
            nanoseconds      0.000000001

        A wrong value here makes sensor/video synchronization unusable;
        the multiplier must *convert to* seconds, not *from* seconds.
    value_columns
        Three distinct non-negative raw CSV column indices, corresponding
        to the *sensor's* X, Y, Z axes.
    value_scale
        Non-zero finite multiplier applied to the canonical vector after
        axis mapping. Examples: ``9.80665`` if accel is in g,
        ``math.pi/180`` if gyro is in degrees per second.
    axis_map
        Length-3 permutation of (0, 1, 2).
        ``canonical[i] = sensor_raw[axis_map[i]]``.
    axis_sign
        Length-3 vector of numeric ±1. Applied after axis mapping,
        before ``value_scale``.
    """

    path: Path
    has_header: bool = False
    timestamp_column: int = 0
    timestamp_scale_to_seconds: float = 1.0
    value_columns: Tuple[int, int, int] = (1, 2, 3)
    value_scale: float = 1.0
    axis_map: Tuple[int, int, int] = (0, 1, 2)
    axis_sign: Tuple[float, float, float] = (1.0, 1.0, 1.0)

    def validate(self) -> None:
        if self.path is None:
            raise ValueError("StreamConfig.path must be set.")
        self.path = Path(self.path)

        if not isinstance(self.has_header, bool):
            raise TypeError("StreamConfig.has_header must be bool.")

        # Column indices — reject bools (they subclass int) and floats
        # that look like ints.
        self.timestamp_column = _require_non_negative_int(
            self.timestamp_column, "StreamConfig.timestamp_column"
        )

        if (
            not isinstance(self.value_columns, (tuple, list))
            or len(self.value_columns) != 3
        ):
            raise ValueError(
                "StreamConfig.value_columns must be a 3-element tuple."
            )
        validated_cols = []
        for i, idx in enumerate(self.value_columns):
            validated_cols.append(
                _require_non_negative_int(
                    idx, f"StreamConfig.value_columns[{i}]"
                )
            )
        if len(set(validated_cols)) != 3:
            raise ValueError(
                "StreamConfig.value_columns must contain three distinct "
                "indices."
            )
        if self.timestamp_column in validated_cols:
            raise ValueError(
                "StreamConfig.timestamp_column must not also appear in "
                "value_columns."
            )
        self.value_columns = tuple(validated_cols)

        # Scales — reject bools/strings before converting to float.
        self.timestamp_scale_to_seconds = _require_positive_finite_number(
            self.timestamp_scale_to_seconds,
            "StreamConfig.timestamp_scale_to_seconds",
        )

        v_scale = _require_finite_number(
            self.value_scale, "StreamConfig.value_scale"
        )
        if v_scale == 0.0:
            raise ValueError(
                "StreamConfig.value_scale must be non-zero."
            )
        self.value_scale = v_scale

        # Axis map — permutation of int 0, 1, 2. Booleans rejected.
        if (
            not isinstance(self.axis_map, (tuple, list))
            or len(self.axis_map) != 3
        ):
            raise ValueError("StreamConfig.axis_map must have 3 entries.")
        validated_map = []
        for i, a in enumerate(self.axis_map):
            validated_map.append(
                _require_non_negative_int(
                    a, f"StreamConfig.axis_map[{i}]"
                )
            )
        if sorted(validated_map) != [0, 1, 2]:
            raise ValueError(
                "StreamConfig.axis_map must be a permutation of (0, 1, 2)."
            )
        self.axis_map = tuple(validated_map)

        # Axis sign — numeric ±1, booleans rejected.
        if (
            not isinstance(self.axis_sign, (tuple, list))
            or len(self.axis_sign) != 3
        ):
            raise ValueError("StreamConfig.axis_sign must have 3 entries.")
        validated_sign = []
        for i, s in enumerate(self.axis_sign):
            sv = _require_finite_number(
                s, f"StreamConfig.axis_sign[{i}]"
            )
            if not (sv == 1.0 or sv == -1.0):
                raise ValueError(
                    "StreamConfig.axis_sign entries must be exactly ±1."
                )
            validated_sign.append(sv)
        self.axis_sign = tuple(validated_sign)


@dataclass
class ImuConfig:
    """Top-level configuration for :class:`ImuPipeline`.

    At least one of ``accel`` or ``gyro`` must be provided. ``mag`` is
    optional. ARKit parsing is reserved for future work and is not
    performed by this module.

    The ``sensor_to_video_offset`` field is required. There is no
    implicit default because the correct value depends entirely on the
    recording setup. Setting ``0.0`` is a deliberate claim that the
    sensor clock and the video clock share the same time origin; that
    must be confirmed from measurement or the recording protocol, not
    assumed.
    """

    accel: Optional[StreamConfig] = None
    gyro: Optional[StreamConfig] = None
    mag: Optional[StreamConfig] = None

    # Reserved. Not parsed here until the ARKit format is verified.
    arkit_path: Optional[Path] = None

    # video_time = sensor_time + sensor_to_video_offset.
    #
    # REQUIRED. Must be set explicitly. ``None`` means "not configured"
    # and is rejected by :meth:`validate`. Do not silently use 0.0.
    sensor_to_video_offset: Optional[float] = None
    max_interpolation_gap_s: float = 0.05

    # Gyro integration & accel correction.
    gyro_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel_correction_gain: float = 1.0  # 1/s, time constant ≈ 1/gain
    max_gyro_dt_s: float = 0.2

    # Gravity-magnitude gate for accelerometer correction *and* for
    # orientation initialization. Correction (and initialization) is
    # applied only when |  ||accel|| − GRAVITY_MAGNITUDE  | is within
    # this tolerance. This suppresses use of dynamic acceleration and
    # free-fall readings as a gravity reference.
    gravity_magnitude_tolerance: float = 0.5  # m/s^2

    def validate(self) -> None:
        if self.accel is None and self.gyro is None:
            raise ValueError(
                "ImuConfig requires at least one of accel or gyro."
            )
        if self.accel is not None:
            self.accel.validate()
        if self.gyro is not None:
            self.gyro.validate()
        if self.mag is not None:
            self.mag.validate()

        if self.sensor_to_video_offset is None:
            raise ValueError(
                "ImuConfig.sensor_to_video_offset must be set explicitly. "
                "There is no implicit default: a value of 0.0 is only "
                "correct when the sensor and video clocks are known to "
                "share the same time origin. Suppress this error only by "
                "supplying a measured or deliberately chosen offset."
            )
        self.sensor_to_video_offset = _require_finite_number(
            self.sensor_to_video_offset,
            "ImuConfig.sensor_to_video_offset",
        )
        self.max_interpolation_gap_s = _require_positive_finite_number(
            self.max_interpolation_gap_s,
            "ImuConfig.max_interpolation_gap_s",
        )
        self.max_gyro_dt_s = _require_positive_finite_number(
            self.max_gyro_dt_s, "ImuConfig.max_gyro_dt_s"
        )

        if (
            not isinstance(self.gyro_bias, (tuple, list))
            or len(self.gyro_bias) != 3
        ):
            raise ValueError("ImuConfig.gyro_bias must have 3 entries.")
        validated_bias = []
        for i, b in enumerate(self.gyro_bias):
            validated_bias.append(
                _require_finite_number(b, f"ImuConfig.gyro_bias[{i}]")
            )
        self.gyro_bias = tuple(validated_bias)

        self.accel_correction_gain = _require_non_negative_finite_number(
            self.accel_correction_gain,
            "ImuConfig.accel_correction_gain",
        )
        self.gravity_magnitude_tolerance = _require_non_negative_finite_number(
            self.gravity_magnitude_tolerance,
            "ImuConfig.gravity_magnitude_tolerance",
        )


# ---------------------------------------------------------------------
# Sample
# ---------------------------------------------------------------------

@dataclass
class ImuSample:
    """A validated snapshot of canonical IMU data.

    All vector fields, when present, are ``numpy.ndarray`` of dtype
    ``float64`` and shape ``(3,)``. The quaternion, when present, has
    shape ``(4,)`` and order ``(w, x, y, z)``, unit-norm.

    Missing or invalid data is represented as ``None`` with the
    corresponding ``*_valid`` flag set to ``False``. This is enforced by
    :meth:`__post_init__`; missing values are NEVER replaced with zeros.

    Consistency rule
    ----------------
    For each of ``accel``, ``gyro``, ``mag``, ``orientation``:

        value is not None  <=>  *_valid is True

    Any violation raises on construction.
    """

    timestamp: Optional[float] = None

    accel: Optional[np.ndarray] = None  # m/s^2
    gyro: Optional[np.ndarray] = None   # rad/s
    mag: Optional[np.ndarray] = None    # configured mag unit

    orientation: Optional[np.ndarray] = None  # (w, x, y, z)

    accel_valid: bool = False
    gyro_valid: bool = False
    mag_valid: bool = False
    orientation_valid: bool = False

    def __post_init__(self) -> None:
        # Timestamp.
        if self.timestamp is not None:
            if isinstance(self.timestamp, bool) or not isinstance(
                self.timestamp, (int, float)
            ):
                raise TypeError(
                    "ImuSample.timestamp must be int, float, or None, "
                    f"got {type(self.timestamp).__name__}."
                )
            ts = float(self.timestamp)
            if not math.isfinite(ts):
                raise ValueError(
                    f"ImuSample.timestamp must be finite, got {ts!r}."
                )
            self.timestamp = ts

        # Vector fields.
        for vec_name, flag_name in (
            ("accel", "accel_valid"),
            ("gyro", "gyro_valid"),
            ("mag", "mag_valid"),
        ):
            vec = getattr(self, vec_name)
            flag = getattr(self, flag_name)
            if vec is not None:
                arr = np.asarray(vec, dtype=np.float64)
                if arr.shape != (3,):
                    raise ValueError(
                        f"ImuSample.{vec_name} must have shape (3,), "
                        f"got {arr.shape}."
                    )
                if not np.all(np.isfinite(arr)):
                    raise ValueError(
                        f"ImuSample.{vec_name} contains non-finite values."
                    )
                if not flag:
                    raise ValueError(
                        f"ImuSample.{vec_name} is provided but "
                        f"{flag_name} is False."
                    )
                setattr(self, vec_name, arr)
            else:
                if flag:
                    raise ValueError(
                        f"ImuSample.{flag_name} is True but "
                        f"{vec_name} is None."
                    )

        # Orientation quaternion.
        if self.orientation is not None:
            q = np.asarray(self.orientation, dtype=np.float64)
            if q.shape != (4,):
                raise ValueError(
                    "ImuSample.orientation must have shape (4,), "
                    f"got {q.shape}."
                )
            if not np.all(np.isfinite(q)):
                raise ValueError(
                    "ImuSample.orientation contains non-finite values."
                )
            norm = float(np.linalg.norm(q))
            if norm < 1e-6:
                raise ValueError(
                    "ImuSample.orientation has (near-)zero norm."
                )
            if abs(norm - 1.0) > 1e-2:
                raise ValueError(
                    f"ImuSample.orientation is not unit-norm "
                    f"(|q|={norm:.6f})."
                )
            if not self.orientation_valid:
                raise ValueError(
                    "ImuSample.orientation is provided but "
                    "orientation_valid is False."
                )
            self.orientation = q
        else:
            if self.orientation_valid:
                raise ValueError(
                    "ImuSample.orientation_valid is True but "
                    "orientation is None."
                )


# ---------------------------------------------------------------------
# CSV reader
# ---------------------------------------------------------------------

class ImuCSVReader:
    """Read one IMU stream from CSV into canonical form.

    Application order:
        1. timestamp scaling
        2. per-axis mapping
        3. per-axis sign
        4. per-stream unit scale

    Rows with non-finite timestamps or values, and rows whose timestamp
    is not strictly greater than the previous kept timestamp after
    sorting, are dropped and counted in :attr:`dropped_rows`.
    """

    def __init__(self, config: StreamConfig):
        config.validate()
        self.config = config
        self.raw_timestamps: Optional[np.ndarray] = None
        self.dropped_rows: int = 0

    def read(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(timestamps_s, values)`` with shapes ``(N,)`` and ``(N, 3)``."""
        cfg = self.config
        path = Path(cfg.path)
        if not path.is_file():
            raise FileNotFoundError(f"IMU CSV not found: {path}")

        try:
            data = np.loadtxt(
                str(path),
                delimiter=",",
                skiprows=1 if cfg.has_header else 0,
                dtype=np.float64,
            )
        except ValueError as exc:
            raise ValueError(
                f"Failed to parse IMU CSV {path}: {exc}"
            ) from exc

        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.size == 0:
            raise ValueError(f"IMU CSV is empty: {path}")

        required = (cfg.timestamp_column, *cfg.value_columns)
        max_col = max(required)
        if data.shape[1] <= max_col:
            raise ValueError(
                f"IMU CSV {path} has {data.shape[1]} columns but column "
                f"index {max_col} is required."
            )

        raw_ts = data[:, cfg.timestamp_column]
        raw_vals = data[
            :,
            [cfg.value_columns[cfg.axis_map[i]] for i in range(3)],
        ]

        finite = np.isfinite(raw_ts) & np.all(np.isfinite(raw_vals), axis=1)
        dropped_non_finite = int((~finite).sum())
        raw_ts = raw_ts[finite]
        raw_vals = raw_vals[finite]

        if raw_ts.size == 0:
            raise ValueError(f"IMU CSV {path} contains no valid rows.")

        timestamps = raw_ts * float(cfg.timestamp_scale_to_seconds)
        signs = np.asarray(cfg.axis_sign, dtype=np.float64)
        values = raw_vals * signs * float(cfg.value_scale)

        # Enforce strictly-increasing timestamps.
        order = np.argsort(timestamps, kind="stable")
        timestamps = timestamps[order]
        values = values[order]
        raw_ts = raw_ts[order]

        keep = np.ones(timestamps.size, dtype=bool)
        if timestamps.size > 1:
            keep[1:] = np.diff(timestamps) > 0
        dropped_non_mono = int((~keep).sum())

        self.raw_timestamps = raw_ts[keep]
        self.dropped_rows = dropped_non_finite + dropped_non_mono
        return timestamps[keep], values[keep]


# ---------------------------------------------------------------------
# Interpolation / synchronization
# ---------------------------------------------------------------------

def _interp_at(
    ts: np.ndarray,
    values: np.ndarray,
    query: float,
    max_gap: float,
) -> Optional[np.ndarray]:
    if ts.size == 0:
        return None
    if query < ts[0] or query > ts[-1]:
        return None
    i = int(np.searchsorted(ts, query, side="left"))
    if i < ts.size and ts[i] == query:
        return values[i].copy()
    if i == 0:
        return None
    lo, hi = i - 1, i
    gap = float(ts[hi] - ts[lo])
    if gap <= 0.0 or gap > max_gap:
        return None
    alpha = (query - float(ts[lo])) / gap
    return values[lo] * (1.0 - alpha) + values[hi] * alpha


class ImuSynchronizer:
    """Synchronize asynchronous IMU streams against video timestamps.

    The offset convention is ``video_time = sensor_time + offset``.
    Interpolation is performed within ``max_interpolation_gap_s``; beyond
    that, the frame is returned as invalid rather than extrapolated.
    """

    def __init__(
        self,
        accel_t: Optional[np.ndarray],
        accel_v: Optional[np.ndarray],
        gyro_t: Optional[np.ndarray],
        gyro_v: Optional[np.ndarray],
        mag_t: Optional[np.ndarray],
        mag_v: Optional[np.ndarray],
        sensor_to_video_offset: float,
        max_interpolation_gap_s: float,
    ):
        self.accel_t = accel_t
        self.accel_v = accel_v
        self.gyro_t = gyro_t
        self.gyro_v = gyro_v
        self.mag_t = mag_t
        self.mag_v = mag_v
        self.offset = float(sensor_to_video_offset)
        self.max_gap = float(max_interpolation_gap_s)

    def sample_at(self, video_timestamp: Optional[float]) -> ImuSample:
        if video_timestamp is None or not math.isfinite(video_timestamp):
            return ImuSample()

        sensor_ts = float(video_timestamp) - self.offset

        accel: Optional[np.ndarray] = None
        accel_valid = False
        if self.accel_t is not None and self.accel_v is not None:
            v = _interp_at(self.accel_t, self.accel_v, sensor_ts, self.max_gap)
            if v is not None:
                accel = v
                accel_valid = True

        gyro: Optional[np.ndarray] = None
        gyro_valid = False
        if self.gyro_t is not None and self.gyro_v is not None:
            v = _interp_at(self.gyro_t, self.gyro_v, sensor_ts, self.max_gap)
            if v is not None:
                gyro = v
                gyro_valid = True

        mag: Optional[np.ndarray] = None
        mag_valid = False
        if self.mag_t is not None and self.mag_v is not None:
            v = _interp_at(self.mag_t, self.mag_v, sensor_ts, self.max_gap)
            if v is not None:
                mag = v
                mag_valid = True

        return ImuSample(
            timestamp=float(video_timestamp),
            accel=accel,
            accel_valid=accel_valid,
            gyro=gyro,
            gyro_valid=gyro_valid,
            mag=mag,
            mag_valid=mag_valid,
        )


# ---------------------------------------------------------------------
# Orientation
# ---------------------------------------------------------------------

class ImuOrientationEstimator:
    """Complementary filter: gyro propagation + accel roll/pitch correction.

    Behavioral contract
    -------------------
    - The estimator begins in an *uninitialized* state and reports no
      orientation (``update`` returns ``None``).
    - Initialization happens only on the first sample whose
      accelerometer reading has a magnitude within
      ``gravity_magnitude_tolerance`` of ``GRAVITY_MAGNITUDE``. The
      initial quaternion fixes tilt only; **yaw is arbitrary** and is
      not a compass heading.
    - Gyro propagation and accelerometer correction begin on the sample
      *after* initialization.
    - Accelerometer correction is applied only when the measured
      magnitude is within the same tolerance of ``GRAVITY_MAGNITUDE``,
      suppressing correction during significant dynamic acceleration.
    - Magnetometer heading correction is deliberately not implemented.

    Out-of-order timestamps after initialization are rejected (``None``).
    Call :meth:`reset` between seeks.
    """

    def __init__(
        self,
        gyro_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        accel_correction_gain: float = 1.0,
        max_gyro_dt_s: float = 0.2,
        gravity_magnitude_tolerance: float = 0.5,
    ):
        if (
            not isinstance(gyro_bias, (tuple, list))
            or len(gyro_bias) != 3
        ):
            raise ValueError("gyro_bias must have 3 entries.")
        validated_bias = [
            _require_finite_number(b, f"gyro_bias[{i}]")
            for i, b in enumerate(gyro_bias)
        ]
        self.gyro_bias = np.asarray(validated_bias, dtype=np.float64)

        self.accel_gain = _require_non_negative_finite_number(
            accel_correction_gain, "accel_correction_gain"
        )
        self.max_dt = _require_positive_finite_number(
            max_gyro_dt_s, "max_gyro_dt_s"
        )
        self.gravity_tol = _require_non_negative_finite_number(
            gravity_magnitude_tolerance, "gravity_magnitude_tolerance"
        )

        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.last_ts: Optional[float] = None
        self._initialized: bool = False

    def reset(self) -> None:
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.last_ts = None
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    def _init_from_accel(self, accel_body: np.ndarray) -> bool:
        """Initialize tilt from the accelerometer direction.

        Returns ``True`` only when the reading's magnitude is within the
        configured ``gravity_magnitude_tolerance`` of
        ``GRAVITY_MAGNITUDE``. High-magnitude dynamic acceleration and
        free-fall readings are rejected. Yaw is arbitrarily fixed; only
        roll and pitch are resolved.
        """
        n = float(np.linalg.norm(accel_body))
        if abs(n - GRAVITY_MAGNITUDE) > self.gravity_tol:
            return False
        # After the magnitude gate, n is close to GRAVITY_MAGNITUDE and
        # cannot be near zero, so a_hat is safe.
        a_hat = accel_body / n
        # R_wb @ a_hat = e_z  =>  R_wb = R_from_to(a_hat, e_z).
        q_tilt = _quat_from_two_vectors(
            np.array([0.0, 0.0, 1.0], dtype=np.float64), a_hat
        )
        self.q = _quat_normalize(_quat_conjugate(q_tilt))
        return True

    def update(self, sample: ImuSample) -> Optional[np.ndarray]:
        """Advance the filter with one sample.

        Returns the current unit quaternion ``(w, x, y, z)`` or ``None``
        when no valid orientation is available (including before
        initialization).
        """
        ts = sample.timestamp
        if ts is None:
            return None

        if self.last_ts is not None and ts < self.last_ts:
            return None

        if not self._initialized:
            if not (sample.accel_valid and sample.accel is not None):
                return None
            if not self._init_from_accel(sample.accel):
                return None
            self._initialized = True
            self.last_ts = ts
            return self.q.copy()

        dt = ts - self.last_ts
        if dt <= 0.0 or dt > self.max_dt:
            dt = None
        self.last_ts = ts

        if sample.gyro_valid and sample.gyro is not None and dt is not None:
            omega = sample.gyro - self.gyro_bias
            self.q = _quat_integrate_gyro(self.q, omega, dt)

        if sample.accel_valid and sample.accel is not None and dt is not None:
            a_norm = float(np.linalg.norm(sample.accel))
            if abs(a_norm - GRAVITY_MAGNITUDE) <= self.gravity_tol:
                gain = self.accel_gain * dt
                if gain > 0.0:
                    self.q = _quat_apply_gravity_correction(
                        self.q, sample.accel, gain
                    )

        self.q = _quat_normalize(self.q)
        return self.q.copy()


# ---------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------

class ImuPipeline:
    """Orchestrator for the IMU subsystem.

    Typical use::

        pipeline = ImuPipeline(config)   # config.sensor_to_video_offset required
        pipeline.load()

        for frame, frame_index, ts, approx in video_source.frames_with_metadata():
            if ts is None or approx:
                continue  # skip IMU synchronization for this frame
            sample = pipeline.orientation_at(ts)
            if sample.orientation_valid:
                q_wb = sample.orientation  # (w, x, y, z) body->world
            # ... pass q_wb to the existing camera-motion estimator ...

    ``sample_at`` is stateless and returns raw synchronized sensor
    readings. ``orientation_at`` is stateful and additionally advances
    the orientation filter. Do not call ``orientation_at`` with
    decreasing timestamps; call :meth:`reset` between seeks.
    """

    def __init__(self, config: ImuConfig):
        config.validate()
        self.config = config
        self._synchronizer: Optional[ImuSynchronizer] = None
        self._estimator = ImuOrientationEstimator(
            gyro_bias=config.gyro_bias,
            accel_correction_gain=config.accel_correction_gain,
            max_gyro_dt_s=config.max_gyro_dt_s,
            gravity_magnitude_tolerance=config.gravity_magnitude_tolerance,
        )
        self._loaded = False
        self.diagnostics: Dict[str, Any] = {}

    # -- loading -----------------------------------------------------

    def load(self) -> None:
        """Load and preprocess all configured sensor CSVs.

        Idempotent: a second call is a no-op.
        """
        if self._loaded:
            return

        accel_t = accel_v = None
        gyro_t = gyro_v = None
        mag_t = mag_v = None

        if self.config.accel is not None:
            r = ImuCSVReader(self.config.accel)
            accel_t, accel_v = r.read()
            self.diagnostics["accel_samples"] = int(accel_t.size)
            self.diagnostics["accel_dropped_rows"] = r.dropped_rows
            self.diagnostics["accel_raw_timestamps"] = r.raw_timestamps

        if self.config.gyro is not None:
            r = ImuCSVReader(self.config.gyro)
            gyro_t, gyro_v = r.read()
            self.diagnostics["gyro_samples"] = int(gyro_t.size)
            self.diagnostics["gyro_dropped_rows"] = r.dropped_rows
            self.diagnostics["gyro_raw_timestamps"] = r.raw_timestamps

        if self.config.mag is not None:
            r = ImuCSVReader(self.config.mag)
            mag_t, mag_v = r.read()
            self.diagnostics["mag_samples"] = int(mag_t.size)
            self.diagnostics["mag_dropped_rows"] = r.dropped_rows
            self.diagnostics["mag_raw_timestamps"] = r.raw_timestamps

        # ``sensor_to_video_offset`` was validated to be a float by
        # ImuConfig.validate() during __init__.
        self._synchronizer = ImuSynchronizer(
            accel_t=accel_t,
            accel_v=accel_v,
            gyro_t=gyro_t,
            gyro_v=gyro_v,
            mag_t=mag_t,
            mag_v=mag_v,
            sensor_to_video_offset=float(self.config.sensor_to_video_offset),
            max_interpolation_gap_s=self.config.max_interpolation_gap_s,
        )
        self._loaded = True

    # -- queries -----------------------------------------------------

    def sample_at(self, video_timestamp: Optional[float]) -> ImuSample:
        """Return raw synchronized sensor readings (no orientation).

        Stateless. Safe to call repeatedly with the same timestamp.
        Returns an empty :class:`ImuSample` if ``video_timestamp`` is
        ``None`` or non-finite.
        """
        if not self._loaded or self._synchronizer is None:
            raise RuntimeError(
                "ImuPipeline.load() must be called before sample_at()."
            )
        return self._synchronizer.sample_at(video_timestamp)

    def orientation_at(self, video_timestamp: Optional[float]) -> ImuSample:
        """Return a synchronized sample with orientation populated.

        The returned sample always has accel/gyro/mag validity flags set
        exactly as :meth:`sample_at` would. ``orientation_valid`` is
        ``True`` only when the filter produced a usable estimate.

        Stateful: monotonically increasing timestamps are required.
        """
        sample = self.sample_at(video_timestamp)
        if sample.timestamp is None:
            return sample

        q = self._estimator.update(sample)
        if q is None:
            return sample

        return ImuSample(
            timestamp=sample.timestamp,
            accel=sample.accel,
            accel_valid=sample.accel_valid,
            gyro=sample.gyro,
            gyro_valid=sample.gyro_valid,
            mag=sample.mag,
            mag_valid=sample.mag_valid,
            orientation=q,
            orientation_valid=True,
        )

    # -- lifecycle ---------------------------------------------------

    def reset(self) -> None:
        """Reset the orientation filter. Call after seeking in the video."""
        self._estimator.reset()