from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


class MotionFusionAnalyzer:
    """
    Offline analysis / cue-fusion stage.

    Aligns:
      - camera_motion.csv            (per-frame global camera motion)
      - filtered_camera_motion.csv   (per-frame, per-track: temporally
                                      filtered, camera-compensated OBJECT
                                      motion produced by TemporalMotionFilter)
      - optical_flow.csv             (per-frame, per-track: raw object-region
                                      dense optical flow, plus — when the
                                      writer is up to date — camera-compensated
                                      flow statistics from
                                      `ObjectOpticalFlowResult`)

    into one combined table keyed by (frame_index, track_id), plus a
    per-class descriptive summary.

    This stage:
      - does NOT create a single motion score,
      - does NOT apply any threshold,
      - does NOT classify objects as moving/static.

    It only synchronizes independent measurements and preserves missing
    values as NaN.

    Schema notes (compensated-flow integration)
    -------------------------------------------
    The following columns are expected (but not required) in
    optical_flow.csv, mirroring `ObjectOpticalFlowResult`:

        compensated_median_flow_dx
        compensated_median_flow_dy
        compensated_median_flow_magnitude
        compensated_mean_flow_magnitude
        compensated_flow_pixel_count
        compensation_valid
        roi_alignment

    When the two REQUIRED compensated columns
    (``compensated_median_flow_magnitude`` and ``compensation_valid``) are
    present, this analyser sets ``measurement_valid = True`` on a row only
    when ALL of the following hold:

        * current-frame bbox present (x1, y1, x2, y2 finite, area > 0)
        * flow_pixel_count > 0
        * compensation_valid is truthy

    Otherwise ``measurement_valid = False`` on every row. Downstream
    classification must consume ``measurement_valid`` (not raw
    ``flow_pixel_count`` or the legacy ``flow_vs_centroid_*`` columns) so
    that stale / uncompensated rows are never mistaken for measurements.

    The legacy columns ``flow_vs_centroid_dx`` /
    ``flow_vs_centroid_dy`` / ``flow_vs_centroid_magnitude_difference``
    are kept unchanged for backward compatibility but are DEPRECATED: they
    compare raw (uncompensated) Farneback flow against the
    camera-compensated centroid displacement, which are in different
    frames of reference. Use the ``compensated_flow_vs_centroid_*``
    columns (both sides compensated) instead.
    """

    CAMERA_REQUIRED = ["frame_index", "dx", "dy", "valid", "inlier_ratio"]
    FILTERED_REQUIRED = [
        "frame_index", "track_id", "class_name",
        "filtered_dx", "filtered_dy", "filtered_speed",
        "history_length", "filter_ready",
    ]
    # Hard requirements for optical_flow.csv. These must exist even for the
    # legacy raw-flow path to work.
    OPTICAL_REQUIRED = [
        "frame_index", "track_id",
        "x1", "y1", "x2", "y2",
        "median_flow_dx", "median_flow_dy",
        "median_flow_magnitude", "mean_flow_magnitude",
        "flow_pixel_count",
    ]
    # Optional compensated-flow columns. Used only when present.
    OPTICAL_COMPENSATED_NUMERIC_COLS = [
        "compensated_median_flow_dx",
        "compensated_median_flow_dy",
        "compensated_median_flow_magnitude",
        "compensated_mean_flow_magnitude",
    ]
    OPTICAL_COMPENSATED_OTHER_COLS = [
        "compensated_flow_pixel_count",
        "compensation_valid",
        "roi_alignment",
    ]
    OPTICAL_COMPENSATED_ALL_COLS = (
        OPTICAL_COMPENSATED_NUMERIC_COLS + OPTICAL_COMPENSATED_OTHER_COLS
    )
    # Subset whose presence enables the compensated path.
    OPTICAL_COMPENSATED_REQUIRED_FOR_VALIDITY = [
        "compensated_median_flow_magnitude",
        "compensation_valid",
    ]

    # Output column order. New columns are appended at the end so existing
    # consumers that index by position remain compatible; consumers that
    # use named columns are unaffected either way.
    ORDERED_OUTPUT_COLS = [
        # ---- existing, unchanged ----
        "frame_index", "timestamp", "track_id", "class_name",
        "x1", "y1", "x2", "y2",
        "camera_dx", "camera_dy", "camera_valid", "camera_inlier_ratio",
        "filtered_dx", "filtered_dy", "filtered_speed",
        "history_length", "filter_ready",
        "median_flow_dx", "median_flow_dy", "median_flow_magnitude",
        "mean_flow_magnitude", "flow_pixel_count",
        "flow_vs_centroid_dx", "flow_vs_centroid_dy",
        "flow_vs_centroid_magnitude_difference",
        # ---- NEW: compensated flow (NaN when unavailable) ----
        "compensated_median_flow_dx",
        "compensated_median_flow_dy",
        "compensated_median_flow_magnitude",
        "compensated_mean_flow_magnitude",
        "compensated_flow_pixel_count",
        "compensation_valid",
        "roi_alignment",
        # ---- NEW: compensated flow vs compensated centroid ----
        "compensated_flow_vs_centroid_dx",
        "compensated_flow_vs_centroid_dy",
        "compensated_flow_vs_centroid_magnitude_difference",
        # ---- NEW: validity flags ----
        "raw_measurement_valid",
        "measurement_valid",
    ]

    SUMMARY_COLUMNS = [
        "class_name",
        "number_of_rows",
        "number_of_unique_tracks",
        "number_of_valid_measurements",
        "mean_filtered_speed",
        "median_filtered_speed",
        "mean_median_flow_magnitude",
        "median_median_flow_magnitude",
        "mean_compensated_median_flow_magnitude",
        "median_compensated_median_flow_magnitude",
        "mean_camera_dx",
        "mean_camera_dy",
    ]

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #
    def run(
        self,
        camera_csv: str,
        filtered_motion_csv: str,
        optical_flow_csv: str,
        output_csv: str,
        summary_csv: str,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:

        cam_path = Path(camera_csv)
        filt_path = Path(filtered_motion_csv)
        of_path = Path(optical_flow_csv)
        out_path = Path(output_csv)
        sum_path = Path(summary_csv)

        self._check_file(cam_path)
        self._check_file(filt_path)
        self._check_file(of_path)

        cam_df = self._read_csv(cam_path)
        filt_df = self._read_csv(filt_path)
        of_df = self._read_csv(of_path)

        self._check_columns(cam_df, self.CAMERA_REQUIRED, cam_path)
        self._check_columns(filt_df, self.FILTERED_REQUIRED, filt_path)
        self._check_columns(of_df, self.OPTICAL_REQUIRED, of_path)

        # --- Discover which compensated columns are present -----------
        of_cols = set(of_df.columns)
        present_comp_cols = [
            c for c in self.OPTICAL_COMPENSATED_ALL_COLS if c in of_cols
        ]
        missing_comp_cols = [
            c for c in self.OPTICAL_COMPENSATED_ALL_COLS if c not in of_cols
        ]
        has_compensated = all(
            c in of_cols
            for c in self.OPTICAL_COMPENSATED_REQUIRED_FOR_VALIDITY
        )

        n_cam_rows = len(cam_df)
        n_filt_rows = len(filt_df)
        n_of_rows = len(of_df)

        # ---------------- Normalize camera column names ----------------
        cam_df = cam_df.rename(columns={
            "dx": "camera_dx",
            "dy": "camera_dy",
            "valid": "camera_valid",
            "inlier_ratio": "camera_inlier_ratio",
            "background_points": "num_background_points",
            "inliers": "num_inliers",
        })

        # ---------------- Select columns -------------------------------
        filt_use = filt_df[[
            "frame_index", "timestamp", "track_id", "class_name",
            "filtered_dx", "filtered_dy", "filtered_speed",
            "history_length", "filter_ready",
        ]].copy()

        opt_base_cols = [
            "frame_index", "track_id",
            "x1", "y1", "x2", "y2",
            "median_flow_dx", "median_flow_dy",
            "median_flow_magnitude", "mean_flow_magnitude",
            "flow_pixel_count",
        ]
        # Deduplicate while preserving order.
        of_use_cols = []
        _seen = set()
        for c in opt_base_cols + present_comp_cols:
            if c not in _seen:
                _seen.add(c)
                of_use_cols.append(c)
        of_use = of_df[of_use_cols].copy()

        cam_use = cam_df[[
            "frame_index",
            "camera_dx", "camera_dy", "camera_valid", "camera_inlier_ratio",
            "num_background_points", "num_inliers",
        ]].copy()

        # ---------------- Robust key coercion --------------------------
        filt_use["frame_index"] = self._to_nullable_int(filt_use["frame_index"])
        filt_use["track_id"] = self._to_nullable_int(filt_use["track_id"])
        of_use["frame_index"] = self._to_nullable_int(of_use["frame_index"])
        of_use["track_id"] = self._to_nullable_int(of_use["track_id"])
        cam_use["frame_index"] = self._to_nullable_int(cam_use["frame_index"])

        if self.verbose:
            print(f"  [fusion] inputs: camera={n_cam_rows} "
                  f"filtered={n_filt_rows} optical={n_of_rows}")
            if missing_comp_cols:
                if has_compensated:
                    print(f"  [fusion] note: partial compensated schema in "
                          f"optical_flow.csv; missing optional columns: "
                          f"{missing_comp_cols}")
                else:
                    print(
                        "  [fusion] WARNING: compensated flow columns "
                        "not found in optical_flow.csv. "
                        "`measurement_valid` will be False on every row. "
                        "Update the optical-flow CSV writer to emit at "
                        f"least {self.OPTICAL_COMPENSATED_REQUIRED_FOR_VALIDITY}. "
                        f"All missing: {self.OPTICAL_COMPENSATED_ALL_COLS}"
                    )

        # ---------------- Merge filtered x optical ---------------------
        merged = filt_use.merge(
            of_use,
            on=["frame_index", "track_id"],
            how="outer",
        )
        if self.verbose:
            print(f"  [fusion] filtered x optical: {len(merged)} rows")

        # ---------------- Join camera motion on frame_index ------------
        merged = merged.merge(
            cam_use,
            on="frame_index",
            how="left",
        )
        if self.verbose:
            print(f"  [fusion] after camera join: {len(merged)} rows")

        # ---------------- Normalize optional compensated columns ------
        # Ensure every compensated column exists, with the right dtype.
        for c in self.OPTICAL_COMPENSATED_NUMERIC_COLS:
            if c not in merged.columns:
                merged[c] = np.nan
            merged[c] = pd.to_numeric(merged[c], errors="coerce")

        if "compensated_flow_pixel_count" not in merged.columns:
            merged["compensated_flow_pixel_count"] = 0
        merged["compensated_flow_pixel_count"] = pd.to_numeric(
            merged["compensated_flow_pixel_count"], errors="coerce"
        ).fillna(0).astype("int64")

        if "compensation_valid" not in merged.columns:
            merged["compensation_valid"] = pd.Series(
                [pd.NA] * len(merged), dtype="boolean"
            )
        else:
            merged["compensation_valid"] = self._to_nullable_bool(
                merged["compensation_valid"]
            )

        if "roi_alignment" not in merged.columns:
            merged["roi_alignment"] = pd.NA

        # ---------------- Validity flags ------------------------------
        # bbox_present: all 4 coords finite and area > 0.
        for c in ("x1", "y1", "x2", "y2"):
            if c not in merged.columns:
                merged[c] = np.nan
        bbox_all_present = merged[["x1", "y1", "x2", "y2"]].notna().all(axis=1)
        bbox_area = (merged["x2"] - merged["x1"]) * (merged["y2"] - merged["y1"])
        bbox_present = bbox_all_present & (bbox_area > 0)

        flow_count = pd.to_numeric(
            merged["flow_pixel_count"], errors="coerce"
        ).fillna(0)
        flow_present = flow_count > 0

        merged["raw_measurement_valid"] = bbox_present & flow_present

        comp_valid_bool = merged["compensation_valid"].fillna(False).astype(bool)
        if has_compensated:
            merged["measurement_valid"] = (
                bbox_present & flow_present & comp_valid_bool
            )
        else:
            # No compensated flow in the CSV → cannot classify safely.
            merged["measurement_valid"] = False

        # ---------------- Legacy flow vs centroid (raw vs compensated) -
        # Deprecated; kept for backward compatibility.
        merged["flow_vs_centroid_dx"] = (
            merged["median_flow_dx"] - merged["filtered_dx"]
        )
        merged["flow_vs_centroid_dy"] = (
            merged["median_flow_dy"] - merged["filtered_dy"]
        )
        merged["flow_vs_centroid_magnitude_difference"] = (
            merged["median_flow_magnitude"] - merged["filtered_speed"]
        )

        # ---------------- Compensated flow vs compensated centroid ----
        if has_compensated:
            merged["compensated_flow_vs_centroid_dx"] = (
                merged["compensated_median_flow_dx"] - merged["filtered_dx"]
            )
            merged["compensated_flow_vs_centroid_dy"] = (
                merged["compensated_median_flow_dy"] - merged["filtered_dy"]
            )
            merged["compensated_flow_vs_centroid_magnitude_difference"] = (
                merged["compensated_median_flow_magnitude"]
                - merged["filtered_speed"]
            )
        else:
            merged["compensated_flow_vs_centroid_dx"] = np.nan
            merged["compensated_flow_vs_centroid_dy"] = np.nan
            merged["compensated_flow_vs_centroid_magnitude_difference"] = np.nan

        # ---------------- Column ordering -----------------------------
        for col in self.ORDERED_OUTPUT_COLS:
            if col not in merged.columns:
                merged[col] = np.nan

        merged = merged[self.ORDERED_OUTPUT_COLS]

        merged = (
            merged
            .sort_values(["frame_index", "track_id"], na_position="last")
            .reset_index(drop=True)
        )

        # ---------------- Write main fusion CSV -----------------------
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(out_path, index=False)

        # ---------------- Per-class descriptive summary ---------------
        summary_df = self._build_summary(merged)
        sum_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(sum_path, index=False)

        # ---------------- Validation / report -------------------------
        n_fusion_rows = len(merged)
        n_of_valid = int(merged["median_flow_magnitude"].notna().sum())
        n_filt_valid = int(merged["filtered_speed"].notna().sum())
        n_cam_valid = int(merged["camera_dx"].notna().sum())
        n_tracks = int(merged["track_id"].dropna().nunique())
        n_frames = int(merged["frame_index"].dropna().nunique())

        if self.verbose:
            n_raw_valid = int(merged["raw_measurement_valid"].fillna(False).sum())
            n_meas_valid = int(merged["measurement_valid"].fillna(False).sum())
            print("Motion Fusion Analysis")
            print()
            print(f"Rows: {n_fusion_rows}")
            print(f"Tracks: {n_tracks}")
            print(f"Frames: {n_frames}")
            print()
            print("Camera measurements:")
            print(f"  camera_motion.csv rows:    {n_cam_rows}")
            print(f"  matched in fusion:         {n_cam_valid}")
            print("Optical-flow measurements:")
            print(f"  optical_flow.csv rows:     {n_of_rows}")
            print(f"  raw valid in fusion:       {n_of_valid}")
            print("Filtered camera-compensated object motion (per-track):")
            print(f"  filtered_motion.csv rows:  {n_filt_rows}")
            print(f"  valid in fusion:           {n_filt_valid}")
            print("Measurement validity (bbox present + flow > 0 + compensated):")
            print(f"  raw_measurement_valid:     {n_raw_valid}")
            print(f"  measurement_valid:         {n_meas_valid}")
            if not has_compensated:
                print("  [NOTE] compensated columns missing in optical_flow.csv;")
                print("         measurement_valid is False on every row.")
            print()
            if n_fusion_rows == 0:
                print("  [NOTE] fusion output is empty. This is expected when both "
                      "per-track inputs are header-only (no objects tracked across "
                      "consecutive frames and/or no valid camera compensation on "
                      "any frame).")
            print("Output:")
            print(f"  {out_path}")
            print(f"  {sum_path}")

        return merged, summary_df

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _read_csv(path: Path) -> pd.DataFrame:
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    @staticmethod
    def _check_file(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Required CSV not found: {path}")

    @staticmethod
    def _check_columns(df: pd.DataFrame, required, path: Path) -> None:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"Missing required columns in {path}: {missing}. "
                f"Available columns: {list(df.columns)}"
            )

    @staticmethod
    def _to_nullable_int(series: pd.Series) -> pd.Series:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.empty:
            return numeric.astype("Int64")
        is_whole = numeric.notna() & np.isclose(numeric, np.round(numeric))
        cleaned = numeric.where(is_whole)
        try:
            return cleaned.astype("Int64")
        except (TypeError, ValueError):
            return numeric

    @staticmethod
    def _to_nullable_bool(series: pd.Series) -> pd.Series:
        """
        Normalize a column that may arrive as bool, int, float, or string
        ("True"/"False"/"1"/"0") into a pandas nullable ``boolean`` dtype
        so that NaN / empty cells are preserved as ``pd.NA``.
        """
        if pd.api.types.is_bool_dtype(series):
            return series.astype("boolean")
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
            return numeric.map({1: True, 0: False, 1.0: True, 0.0: False}).astype("boolean")
        text = series.astype(str).str.strip().str.lower()
        mapped = text.map({
            "true": True, "false": False,
            "1": True, "0": False,
            "1.0": True, "0.0": False,
            "": pd.NA, "nan": pd.NA, "none": pd.NA, "<na>": pd.NA,
        })
        return mapped.astype("boolean")

    @classmethod
    def _build_summary(cls, merged: pd.DataFrame) -> pd.DataFrame:
        if "class_name" not in merged.columns:
            return pd.DataFrame(columns=cls.SUMMARY_COLUMNS)

        grouped = merged.dropna(subset=["class_name"]).groupby("class_name")

        rows = []
        for class_name, group in grouped:
            n_valid = 0
            if "measurement_valid" in group.columns:
                n_valid = int(
                    group["measurement_valid"].fillna(False).astype(bool).sum()
                )

            comp_mag = (
                group["compensated_median_flow_magnitude"]
                if "compensated_median_flow_magnitude" in group.columns
                else pd.Series(dtype=float)
            )

            rows.append({
                "class_name": class_name,
                "number_of_rows": int(len(group)),
                "number_of_unique_tracks": int(
                    group["track_id"].dropna().nunique()
                ),
                "number_of_valid_measurements": n_valid,
                "mean_filtered_speed": group["filtered_speed"].mean(),
                "median_filtered_speed": group["filtered_speed"].median(),
                "mean_median_flow_magnitude": group["median_flow_magnitude"].mean(),
                "median_median_flow_magnitude": group["median_flow_magnitude"].median(),
                "mean_compensated_median_flow_magnitude": comp_mag.mean(),
                "median_compensated_median_flow_magnitude": comp_mag.median(),
                "mean_camera_dx": group["camera_dx"].mean(),
                "mean_camera_dy": group["camera_dy"].mean(),
            })

        if not rows:
            return pd.DataFrame(columns=cls.SUMMARY_COLUMNS)

        return pd.DataFrame(rows)