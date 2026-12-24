"""
Regression tests for MotionFusionAnalyzer (Phase 1).

Covers:
  - matching merge keys
  - differing key dtypes between CSVs
  - unmatched rows preserved (outer merge, NaN for missing side)
  - empty per-track inputs
  - camera join on frame_index
  - output schema preservation
  - static/static regression (empty per-track CSVs, non-empty camera)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Import path tolerance: works whether the project uses `motion.` or
# `backend.motion.` package layout.
try:
    from motion.motion_fusion import MotionFusionAnalyzer
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from motion.motion_fusion import MotionFusionAnalyzer


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _make_camera(n=10):
    return pd.DataFrame({
        "frame_index": list(range(n)),
        "timestamp": [i * 0.033 for i in range(n)],
        "valid": [1] * n,
        "dx": [0.5] * n,
        "dy": [-0.25] * n,
        "background_points": [500] * n,
        "inliers": [480] * n,
        "inlier_ratio": [0.96] * n,
    })


def _make_filtered(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "frame_index", "timestamp", "track_id", "class_name",
            "filtered_dx", "filtered_dy", "filtered_speed",
            "history_length", "filter_ready",
        ],
    )


def _make_optical(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "frame_index", "timestamp", "track_id", "class_name",
            "x1", "y1", "x2", "y2",
            "median_flow_dx", "median_flow_dy",
            "median_flow_magnitude", "mean_flow_magnitude",
            "flow_pixel_count",
        ],
    )


def _write(tmp_path, name, df):
    p = tmp_path / name
    df.to_csv(p, index=False)
    return p


def _run(tmp_path, cam, filt, of):
    cam_path = _write(tmp_path, "camera_motion.csv", cam)
    filt_path = _write(tmp_path, "filtered_camera_motion.csv", filt)
    of_path = _write(tmp_path, "optical_flow.csv", of)
    out = tmp_path / "motion_fusion.csv"
    summ = tmp_path / "motion_fusion_summary.csv"

    analyzer = MotionFusionAnalyzer(verbose=False)
    analyzer.run(
        camera_csv=str(cam_path),
        filtered_motion_csv=str(filt_path),
        optical_flow_csv=str(of_path),
        output_csv=str(out),
        summary_csv=str(summ),
    )
    return pd.read_csv(out), pd.read_csv(summ)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_matching_keys(tmp_path):
    cam = _make_camera(n=5)
    filt = _make_filtered([
        (1, 0.033, 1, "car", 0.5, -0.2, 0.54, 1, 0),
        (2, 0.066, 1, "car", 0.6, -0.1, 0.61, 2, 0),
        (3, 0.100, 1, "car", 0.4, -0.3, 0.50, 3, 1),
    ])
    of = _make_optical([
        (1, 0.033, 1, "car", 10, 20, 80, 90, 0.55, -0.15, 0.57, 0.80, 1200),
        (2, 0.066, 1, "car", 10, 20, 80, 90, 0.65, -0.05, 0.65, 0.90, 1200),
        (3, 0.100, 1, "car", 10, 20, 80, 90, 0.45, -0.25, 0.51, 0.75, 1200),
    ])

    fusion, summary = _run(tmp_path, cam, filt, of)

    assert len(fusion) == 3
    assert set(fusion["frame_index"]) == {1, 2, 3}
    assert (fusion["camera_dx"] == 0.5).all()
    # Every row has both sides populated.
    assert fusion["filtered_speed"].notna().all()
    assert fusion["median_flow_magnitude"].notna().all()
    # Summary contains the class.
    assert "car" in summary["class_name"].values


def test_differing_key_types(tmp_path):
    """filtered keys as strings, optical keys as ints -> should still match."""
    cam = _make_camera(n=5)
    filt = _make_filtered([
        (1, 0.033, 1, "car", 0.5, -0.2, 0.54, 1, 0),
    ])
    of = _make_optical([
        (1, 0.033, 1, "car", 10, 20, 80, 90, 0.55, -0.15, 0.57, 0.80, 1200),
    ])
    # Force string dtype for one CSV's keys.
    filt["frame_index"] = filt["frame_index"].astype(str)
    filt["track_id"] = filt["track_id"].astype(str)

    fusion, _ = _run(tmp_path, cam, filt, of)
    assert len(fusion) == 1
    assert fusion["median_flow_magnitude"].notna().all()
    assert fusion["filtered_speed"].notna().all()


def test_unmatched_rows_preserved(tmp_path):
    """Rows that exist only on one side must survive with NaN on the other."""
    cam = _make_camera(n=5)
    filt = _make_filtered([
        (1, 0.033, 1, "car", 0.5, -0.2, 0.54, 1, 0),
        (2, 0.066, 1, "car", 0.6, -0.1, 0.61, 2, 0),
    ])
    of = _make_optical([
        # Different track_id and different frame -> no match with filt.
        (1, 0.033, 2, "person", 0, 0, 50, 60, 1.0, 0.5, 1.12, 1.50, 800),
        (3, 0.100, 1, "car", 10, 20, 80, 90, 0.45, -0.25, 0.51, 0.75, 1200),
    ])

    fusion, _ = _run(tmp_path, cam, filt, of)
    # Four rows total from the outer merge on (frame_index, track_id):
    #   filtered-only : (1, 1), (2, 1)
    #   optical-only  : (1, 2), (3, 1)
    assert len(fusion) == 4

    # filtered-only rows: filtered_speed present, flow columns NaN
    filt_only = fusion[fusion["median_flow_magnitude"].isna()]
    assert len(filt_only) == 2
    assert filt_only["filtered_speed"].notna().all()

    # optical-only rows: median_flow_magnitude present, filtered columns NaN
    of_only = fusion[fusion["filtered_speed"].isna()]
    assert len(of_only) == 2
    assert of_only["median_flow_magnitude"].notna().all()


def test_empty_per_track_inputs(tmp_path):
    """Both per-track CSVs header-only. Camera motion present.

    Expected: fusion output is header-only, and the analyzer does not crash.
    This is the correct behavior when there is genuinely no per-track data.
    """
    cam = _make_camera(n=5)
    filt = _make_filtered([])
    of = _make_optical([])

    fusion, summary = _run(tmp_path, cam, filt, of)
    assert len(fusion) == 0
    # Schema must still be present in the empty output.
    for col in MotionFusionAnalyzer.ORDERED_OUTPUT_COLS:
        assert col in fusion.columns


def test_only_optical_populated(tmp_path):
    """filtered header-only, optical populated. Fusion must keep optical rows."""
    cam = _make_camera(n=5)
    filt = _make_filtered([])
    of = _make_optical([
        (1, 0.033, 1, "car", 10, 20, 80, 90, 0.55, -0.15, 0.57, 0.80, 1200),
        (2, 0.066, 1, "car", 10, 20, 80, 90, 0.65, -0.05, 0.65, 0.90, 1200),
    ])

    fusion, _ = _run(tmp_path, cam, filt, of)
    assert len(fusion) == 2
    assert fusion["median_flow_magnitude"].notna().all()
    assert fusion["filtered_speed"].isna().all()
    # Camera motion still joined on frame_index.
    assert (fusion["camera_dx"] == 0.5).all()


def test_only_filtered_populated(tmp_path):
    """optical header-only, filtered populated."""
    cam = _make_camera(n=5)
    filt = _make_filtered([
        (1, 0.033, 1, "car", 0.5, -0.2, 0.54, 1, 0),
        (2, 0.066, 1, "car", 0.6, -0.1, 0.61, 2, 0),
    ])
    of = _make_optical([])

    fusion, _ = _run(tmp_path, cam, filt, of)
    assert len(fusion) == 2
    assert fusion["filtered_speed"].notna().all()
    assert fusion["median_flow_magnitude"].isna().all()
    assert (fusion["camera_dx"] == 0.5).all()


def test_camera_join_on_frame_index(tmp_path):
    """Verify camera motion is joined only by frame_index, not by row order."""
    cam = _make_camera(n=5)
    # Reverse camera row order to prove join is on frame_index, not position.
    cam = cam.iloc[::-1].reset_index(drop=True)

    filt = _make_filtered([
        (0, 0.0,   1, "car", 0.1, 0.1, 0.14, 1, 0),
        (3, 0.1,   1, "car", 0.3, 0.3, 0.42, 2, 0),
    ])
    of = _make_optical([
        (0, 0.0, 1, "car", 0, 0, 50, 60, 0.2, 0.2, 0.28, 0.3, 800),
        (3, 0.1, 1, "car", 0, 0, 50, 60, 0.4, 0.4, 0.57, 0.6, 800),
    ])

    fusion, _ = _run(tmp_path, cam, filt, of)
    assert len(fusion) == 2
    assert (fusion["camera_dx"] == 0.5).all()
    assert (fusion["camera_dy"] == -0.25).all()


def test_schema_preserved(tmp_path):
    cam = _make_camera(n=3)
    filt = _make_filtered([
        (1, 0.03, 1, "car", 0.5, -0.2, 0.54, 1, 0),
    ])
    of = _make_optical([
        (1, 0.03, 1, "car", 10, 20, 80, 90, 0.55, -0.15, 0.57, 0.80, 1200),
    ])
    fusion, _ = _run(tmp_path, cam, filt, of)
    assert list(fusion.columns) == MotionFusionAnalyzer.ORDERED_OUTPUT_COLS


def test_static_static_regression(tmp_path):
    """
    Regression for the reported static/static bug.

    Scenario (matching the actual failure mode):
      - camera_motion.csv fully populated (static camera -> dx=dy=0).
      - optical_flow.csv header-only (no tracked objects persisting).
      - filtered_camera_motion.csv header-only (temporal filter skips
        every measurement because there are no per-track rows or no valid
        compensation).

    Expected behavior after the fix:
      * The analyzer does NOT crash.
      * motion_fusion.csv is written with the correct header.
      * The row count is 0 (this is the true state of the data), and
        this is clearly reported to the caller.
    """
    cam = _make_camera(n=20)
    cam["dx"] = 0.0
    cam["dy"] = 0.0

    filt = _make_filtered([])
    of = _make_optical([])

    fusion, summary = _run(tmp_path, cam, filt, of)

    assert len(fusion) == 0
    assert list(fusion.columns) == MotionFusionAnalyzer.ORDERED_OUTPUT_COLS
    assert len(summary) == 0


def test_static_static_with_one_side_present(tmp_path):
    """
    Variant: in static/static, the temporal filter may be empty but
    optical flow has rows (objects present in single frames). The fusion
    must still produce those rows, with NaN in the filtered columns.
    """
    cam = _make_camera(n=10)
    cam["dx"] = 0.0
    cam["dy"] = 0.0

    filt = _make_filtered([])  # temporal filter empty

    of = _make_optical([
        (1, 0.03, 1, "car", 100, 100, 200, 200, 0.01, 0.01, 0.02, 0.03, 5000),
        (2, 0.06, 1, "car", 100, 100, 200, 200, 0.01, 0.01, 0.02, 0.03, 5000),
    ])

    fusion, _ = _run(tmp_path, cam, filt, of)
    assert len(fusion) == 2
    assert fusion["median_flow_magnitude"].notna().all()
    assert fusion["filtered_speed"].isna().all()
    assert (fusion["camera_dx"] == 0.0).all()