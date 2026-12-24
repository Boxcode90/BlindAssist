#!/usr/bin/env python3
"""
Offline analysis of the four motion-detection experiment conditions.

Reads the four condition folders, analyzes the six CSVs in each, and writes
comparison CSVs, a human-readable report, and plots into experiment_analysis/.

This script does NOT modify the pipeline and does NOT modify any input CSV.

Usage:
    python analyze_experiment.py
    python analyze_experiment.py --input-dir path/to/tests
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
CONDITIONS = [
    "static_cam_static_scene",
    "static_cam_moving_scene",
    "moving_cam_static_scene",
    "moving_cam_moving_scene",
]

# Candidate filenames for each logical CSV. The script resolves the first
# that exists so it tolerates both underscore and hyphen naming, and the
# "filtered_camera_motion.csv" vs "filtered_motion.csv" discrepancy.
FILE_CANDIDATES = {
    "camera_motion":         ["camera_motion.csv"],
    "object_motion":         ["object_motion.csv"],
    "optical_flow":          ["optical_flow.csv", "optical-flow.csv"],
    "motion_fusion":         ["motion_fusion.csv"],
    "motion_fusion_summary": ["motion_fusion_summary.csv"],
    "filtered_motion":       ["filtered_camera_motion.csv", "filtered_motion.csv"],
}

OUTPUT_DIR = Path("experiment_analysis")
PLOTS_DIR = OUTPUT_DIR / "plots"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def find_base_dir(user_input):
    if user_input:
        p = Path(user_input)
        if p.is_dir():
            return p
        raise FileNotFoundError(f"--input-dir not found: {user_input}")

    # Auto-detect in order of preference.
    for candidate in ("tests", "data/logs", "."):
        p = Path(candidate)
        if p.is_dir() and any((p / c).is_dir() for c in CONDITIONS):
            return p

    # Fall back to cwd and let per-folder warnings happen.
    return Path(".")


def resolve_file(folder: Path, candidates):
    for name in candidates:
        p = folder / name
        if p.exists():
            return p
    return None


def load_csv(path, label):
    if path is None:
        print(f"  [WARN] {label}: file not found")
        return None
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"  [WARN] {label}: failed to read {path}: {exc}")
        return None

    if df.empty:
        print(f"  [WARN] {label}: empty file {path}")
        return None

    if "frame_index" in df.columns:
        try:
            df = df.sort_values("frame_index").reset_index(drop=True)
        except Exception:
            pass

    print(f"  [OK] {label}: {len(df):>7d} rows   cols={list(df.columns)}")
    return df


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def safe_stats(series, prefix):
    s = numeric(series).dropna()
    if s.empty:
        return {
            f"{prefix}_count": 0,
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
            f"{prefix}_p95": np.nan,
        }
    return {
        f"{prefix}_count": int(s.size),
        f"{prefix}_mean": float(s.mean()),
        f"{prefix}_median": float(s.median()),
        f"{prefix}_std": float(s.std(ddof=0)),
        f"{prefix}_min": float(s.min()),
        f"{prefix}_max": float(s.max()),
        f"{prefix}_p95": float(s.quantile(0.95)),
    }


def magnitude(series_x, series_y):
    x = numeric(series_x)
    y = numeric(series_y)
    return np.sqrt(x * x + y * y)


def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Per-file analyzers
# --------------------------------------------------------------------------- #
def analyze_camera_motion(cam_df, filt_df):
    out = {"camera_frames": 0}

    if cam_df is not None:
        n = len(cam_df)
        out["camera_frames"] = n

        if "valid" in cam_df.columns:
            v = numeric(cam_df["valid"])
            out["camera_valid_count"] = int((v == 1).sum())
            out["camera_valid_pct"] = (
                100.0 * out["camera_valid_count"] / n if n else np.nan
            )
        else:
            out["camera_valid_count"] = np.nan
            out["camera_valid_pct"] = np.nan

        if "dx" in cam_df.columns:
            out.update(safe_stats(cam_df["dx"], "camera_dx"))
        if "dy" in cam_df.columns:
            out.update(safe_stats(cam_df["dy"], "camera_dy"))

        if "dx" in cam_df.columns and "dy" in cam_df.columns:
            mag = magnitude(cam_df["dx"], cam_df["dy"])
            out.update(safe_stats(mag, "camera_magnitude"))

        for col, prefix in (
            ("background_points", "camera_bg_points"),
            ("inliers",           "camera_inliers"),
            ("inlier_ratio",      "camera_inlier_ratio"),
        ):
            if col in cam_df.columns:
                out.update(safe_stats(cam_df[col], prefix))

    if filt_df is not None:
        out["filtered_rows"] = len(filt_df)

        # Detect filtered dx / dy columns under common names.
        fdx = next((c for c in ("filtered_dx", "compensated_dx", "dx")
                    if c in filt_df.columns), None)
        fdy = next((c for c in ("filtered_dy", "compensated_dy", "dy")
                    if c in filt_df.columns), None)

        if fdx:
            out.update(safe_stats(filt_df[fdx], "filtered_dx"))
        if fdy:
            out.update(safe_stats(filt_df[fdy], "filtered_dy"))

        speed_col = next(
            (c for c in ("filtered_speed", "compensated_speed", "speed")
             if c in filt_df.columns), None)
        if speed_col:
            out.update(safe_stats(filt_df[speed_col], "filtered_speed"))
        elif fdx and fdy:
            mag = magnitude(filt_df[fdx], filt_df[fdy])
            out.update(safe_stats(mag, "filtered_speed"))
    else:
        out["filtered_rows"] = 0

    return out


def analyze_object_motion(df):
    out = {"object_rows": 0}
    if df is None:
        return out

    out["object_rows"] = len(df)

    if "track_id" in df.columns:
        out["object_unique_tracks"] = int(numeric(df["track_id"]).nunique())
    if "frame_index" in df.columns:
        out["object_frames"] = int(numeric(df["frame_index"]).nunique())
    if "class_name" in df.columns:
        out["object_classes"] = ",".join(
            sorted(df["class_name"].dropna().astype(str).unique())
        )

    for col in ("observed_dx", "observed_dy", "observed_speed",
                "compensated_dx", "compensated_dy", "compensated_speed",
                "camera_dx", "camera_dy"):
        if col in df.columns:
            out.update(safe_stats(df[col], f"object_{col}"))

    if "compensated_dx" in df.columns and "compensated_dy" in df.columns:
        mag = magnitude(df["compensated_dx"], df["compensated_dy"])
        out.update(safe_stats(mag, "object_compensated_magnitude"))

    if "camera_compensation_valid" in df.columns:
        v = numeric(df["camera_compensation_valid"])
        out["object_compensation_valid_count"] = int((v == 1).sum())
        out["object_compensation_valid_pct"] = (
            100.0 * out["object_compensation_valid_count"] / len(df)
            if len(df) else np.nan
        )

    return out


def analyze_optical_flow(df):
    out = {"flow_rows": 0}
    if df is None:
        return out

    out["flow_rows"] = len(df)

    if "track_id" in df.columns:
        out["flow_unique_tracks"] = int(numeric(df["track_id"]).nunique())
    if "frame_index" in df.columns:
        out["flow_frames"] = int(numeric(df["frame_index"]).nunique())

    for col in ("median_flow_dx", "median_flow_dy",
                "median_flow_magnitude", "mean_flow_magnitude",
                "flow_pixel_count"):
        if col in df.columns:
            out.update(safe_stats(df[col], f"flow_{col}"))

    return out


def analyze_fusion(df):
    out = {"fusion_rows": 0}
    if df is None:
        return out

    out["fusion_rows"] = len(df)

    for col in ("flow_vs_centroid_dx",
                "flow_vs_centroid_dy",
                "flow_vs_centroid_magnitude_difference"):
        if col in df.columns:
            out.update(safe_stats(df[col], f"fusion_{col}"))

    return out


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def save_plot(fig, filename):
    path = PLOTS_DIR / filename
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=110)
    finally:
        plt.close(fig)
    print(f"    [plot] {path}")


def plot_series(df, x_col, y_col, title, filename,
                xlabel="frame_index", ylabel="value", color="#1f77b4"):
    if df is None or x_col not in df.columns or y_col not in df.columns:
        return
    x = numeric(df[x_col])
    y = numeric(df[y_col]).dropna()
    if y.empty:
        return
    x = x.loc[y.index]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, y, linewidth=0.8, color=color)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    save_plot(fig, filename)


def plot_bar(values_by_condition, title, ylabel, filename, color="#2ca02c"):
    conds = [c for c in CONDITIONS if c in values_by_condition]
    vals = [values_by_condition[c] for c in conds]
    if not vals or all(v is None or (isinstance(v, float) and np.isnan(v))
                       for v in vals):
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xpos = np.arange(len(conds))
    ax.bar(xpos, vals, color=color)
    ax.set_xticks(xpos)
    ax.set_xticklabels(conds, rotation=15, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    save_plot(fig, filename)


def plot_box(series_by_condition, title, ylabel, filename, color="#9467bd"):
    conds = [c for c in CONDITIONS if c in series_by_condition
             and len(series_by_condition[c]) > 0]
    if not conds:
        return
    data = [series_by_condition[c].dropna().values for c in conds]
    if all(d.size == 0 for d in data):
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.boxplot(data, tick_labels=conds, showfliers=False)
    ax.set_xticklabels(conds, rotation=15, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    save_plot(fig, filename)


# --------------------------------------------------------------------------- #
# Class summary
# --------------------------------------------------------------------------- #
def build_class_summary(all_data):
    rows = []
    for cond, payload in all_data.items():
        obj = payload["dfs"].get("object_motion")
        flow = payload["dfs"].get("optical_flow")

        if obj is not None and "class_name" in obj.columns:
            group_col = "class_name"
            for cls, grp in obj.groupby(group_col):
                row = {"condition": cond, "class_name": cls,
                       "source": "object_motion",
                       "rows": len(grp)}
                if "compensated_speed" in grp.columns:
                    row["compensated_speed_mean"] = float(
                        numeric(grp["compensated_speed"]).mean())
                    row["compensated_speed_median"] = float(
                        numeric(grp["compensated_speed"]).median())
                if "compensated_dx" in grp.columns and "compensated_dy" in grp.columns:
                    mag = magnitude(grp["compensated_dx"], grp["compensated_dy"])
                    row["compensated_magnitude_mean"] = float(mag.mean())
                    row["compensated_magnitude_median"] = float(mag.median())
                rows.append(row)

        if flow is not None and "class_name" in flow.columns:
            for cls, grp in flow.groupby("class_name"):
                row = {"condition": cond, "class_name": cls,
                       "source": "optical_flow",
                       "rows": len(grp)}
                if "median_flow_magnitude" in grp.columns:
                    row["flow_median_magnitude_mean"] = float(
                        numeric(grp["median_flow_magnitude"]).mean())
                    row["flow_median_magnitude_median"] = float(
                        numeric(grp["median_flow_magnitude"]).median())
                if "mean_flow_magnitude" in grp.columns:
                    row["flow_mean_magnitude_mean"] = float(
                        numeric(grp["mean_flow_magnitude"]).mean())
                    row["flow_mean_magnitude_median"] = float(
                        numeric(grp["mean_flow_magnitude"]).median())
                rows.append(row)

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def fmt(v, nd=4):
    if v is None:
        return "n/a"
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return "n/a"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return str(v)


def get(stats, key, default=None):
    return stats.get(key, default)


def write_report(path, all_data, comparison):
    lines = []
    lines.append("=" * 78)
    lines.append("MOTION-DETECTION EXPERIMENT — OFFLINE ANALYSIS REPORT")
    lines.append("=" * 78)
    lines.append("")
    lines.append("This report is descriptive only. No thresholds are applied, "
                 "and nothing is labeled 'moving' or 'static'.")
    lines.append("All statistics are computed from the existing pipeline CSVs "
                 "without modification.")
    lines.append("")

    for cond in CONDITIONS:
        if cond not in all_data:
            lines.append(f"--- {cond} ---")
            lines.append("  [MISSING FOLDER] no data available.")
            lines.append("")
            continue

        payload = all_data[cond]
        s = payload["stats"]

        lines.append("=" * 78)
        lines.append(f"CONDITION: {cond}")
        lines.append("=" * 78)

        # --- A. camera motion
        lines.append("")
        lines.append("A. CAMERA MOTION")
        lines.append(f"   frames:                {get(s,'camera_frames')}")
        lines.append(f"   valid measurements:    {get(s,'camera_valid_count')}"
                     f"  ({fmt(get(s,'camera_valid_pct'),2)}%)")
        lines.append(f"   dx   mean/median/std:  {fmt(get(s,'camera_dx_mean'))}"
                     f" / {fmt(get(s,'camera_dx_median'))}"
                     f" / {fmt(get(s,'camera_dx_std'))}")
        lines.append(f"   dy   mean/median/std:  {fmt(get(s,'camera_dy_mean'))}"
                     f" / {fmt(get(s,'camera_dy_median'))}"
                     f" / {fmt(get(s,'camera_dy_std'))}")
        lines.append(f"   magnitude mean/med/max:{fmt(get(s,'camera_magnitude_mean'))}"
                     f" / {fmt(get(s,'camera_magnitude_median'))}"
                     f" / {fmt(get(s,'camera_magnitude_max'))}")
        lines.append(f"   inlier_ratio mean/med: {fmt(get(s,'camera_inlier_ratio_mean'))}"
                     f" / {fmt(get(s,'camera_inlier_ratio_median'))}")
        lines.append(f"   filtered rows:         {get(s,'filtered_rows')}")
        lines.append(f"   filtered speed mean:   {fmt(get(s,'filtered_speed_mean'))}"
                     f"  median: {fmt(get(s,'filtered_speed_median'))}")

        # --- B. object motion
        lines.append("")
        lines.append("B. OBJECT / CENTROID MOTION")
        lines.append(f"   rows / tracks / frames:{get(s,'object_rows')}"
                     f" / {get(s,'object_unique_tracks')}"
                     f" / {get(s,'object_frames')}")
        lines.append(f"   classes:               {get(s,'object_classes')}")
        lines.append(f"   observed_speed mean:   {fmt(get(s,'object_observed_speed_mean'))}"
                     f"  median: {fmt(get(s,'object_observed_speed_median'))}")
        lines.append(f"   compensated_speed mean:{fmt(get(s,'object_compensated_speed_mean'))}"
                     f"  median: {fmt(get(s,'object_compensated_speed_median'))}")
        lines.append(f"   compensated_magnitude mean: {fmt(get(s,'object_compensated_magnitude_mean'))}"
                     f"  median: {fmt(get(s,'object_compensated_magnitude_median'))}")
        lines.append(f"   compensation valid %:  {fmt(get(s,'object_compensation_valid_pct'),2)}")

        # --- C. optical flow
        lines.append("")
        lines.append("C. OPTICAL FLOW")
        lines.append(f"   rows / tracks / frames:{get(s,'flow_rows')}"
                     f" / {get(s,'flow_unique_tracks')}"
                     f" / {get(s,'flow_frames')}")
        lines.append(f"   median_flow_dx  mean/med/std: {fmt(get(s,'flow_median_flow_dx_mean'))}"
                     f" / {fmt(get(s,'flow_median_flow_dx_median'))}"
                     f" / {fmt(get(s,'flow_median_flow_dx_std'))}")
        lines.append(f"   median_flow_dy  mean/med/std: {fmt(get(s,'flow_median_flow_dy_mean'))}"
                     f" / {fmt(get(s,'flow_median_flow_dy_median'))}"
                     f" / {fmt(get(s,'flow_median_flow_dy_std'))}")
        lines.append(f"   median_flow_mag mean/med/p95/max: "
                     f"{fmt(get(s,'flow_median_flow_magnitude_mean'))} / "
                     f"{fmt(get(s,'flow_median_flow_magnitude_median'))} / "
                     f"{fmt(get(s,'flow_median_flow_magnitude_p95'))} / "
                     f"{fmt(get(s,'flow_median_flow_magnitude_max'))}")
        lines.append(f"   mean_flow_mag   mean/med/p95/max: "
                     f"{fmt(get(s,'flow_mean_flow_magnitude_mean'))} / "
                     f"{fmt(get(s,'flow_mean_flow_magnitude_median'))} / "
                     f"{fmt(get(s,'flow_mean_flow_magnitude_p95'))} / "
                     f"{fmt(get(s,'flow_mean_flow_magnitude_max'))}")
        lines.append(f"   flow_pixel_count mean:{fmt(get(s,'flow_flow_pixel_count_mean'))}")

        # --- D. fusion
        lines.append("")
        lines.append("D. MOTION FUSION (existing descriptive relationships)")
        lines.append(f"   rows: {get(s,'fusion_rows')}")
        lines.append(f"   flow_vs_centroid_dx   mean/med/std: "
                     f"{fmt(get(s,'fusion_flow_vs_centroid_dx_mean'))} / "
                     f"{fmt(get(s,'fusion_flow_vs_centroid_dx_median'))} / "
                     f"{fmt(get(s,'fusion_flow_vs_centroid_dx_std'))}")
        lines.append(f"   flow_vs_centroid_dy   mean/med/std: "
                     f"{fmt(get(s,'fusion_flow_vs_centroid_dy_mean'))} / "
                     f"{fmt(get(s,'fusion_flow_vs_centroid_dy_median'))} / "
                     f"{fmt(get(s,'fusion_flow_vs_centroid_dy_std'))}")
        lines.append(f"   flow_vs_centroid_magnitude_difference mean/med/std: "
                     f"{fmt(get(s,'fusion_flow_vs_centroid_magnitude_difference_mean'))} / "
                     f"{fmt(get(s,'fusion_flow_vs_centroid_magnitude_difference_median'))} / "
                     f"{fmt(get(s,'fusion_flow_vs_centroid_magnitude_difference_std'))}")

        # --- E. motion fusion summary (pass-through)
        summ = payload["dfs"].get("motion_fusion_summary")
        lines.append("")
        lines.append("E. MOTION FUSION SUMMARY (existing per-class summary)")
        if summ is None or summ.empty:
            lines.append("   [no motion_fusion_summary.csv data]")
        else:
            for _, r in summ.iterrows():
                lines.append("   " + " | ".join(
                    f"{c}={r[c]}" for c in summ.columns
                ))

        lines.append("")

    # Four-condition comparison
    lines.append("=" * 78)
    lines.append("FOUR-CONDITION COMPARISON (measured quantities, no thresholds)")
    lines.append("=" * 78)
    if comparison.empty:
        lines.append("  No comparison data available.")
    else:
        for _, r in comparison.iterrows():
            lines.append("")
            lines.append(f"  {r['condition']}")
            lines.append(f"    camera_valid_pct           : {fmt(r.get('camera_valid_pct'),2)}")
            lines.append(f"    camera_magnitude mean      : {fmt(r.get('camera_magnitude_mean'))}")
            lines.append(f"    camera_magnitude median    : {fmt(r.get('camera_magnitude_median'))}")
            lines.append(f"    object_compensated_mag mean: {fmt(r.get('object_compensated_magnitude_mean'))}")
            lines.append(f"    flow_median_magnitude mean : {fmt(r.get('flow_median_flow_magnitude_mean'))}")
            lines.append(f"    flow_mean_magnitude mean   : {fmt(r.get('flow_mean_flow_magnitude_mean'))}")

    lines.append("")
    lines.append("Notes:")
    lines.append("  - 'n/a' means the statistic was not computable from the "
                 "available columns or the data was empty.")
    lines.append("  - Camera magnitude = sqrt(dx^2 + dy^2) computed from the "
                 "existing dx, dy columns.")
    lines.append("  - Optical-flow magnitudes are reported in the units already "
                 "present in the CSV (the pipeline scales them to original "
                 "pixel coordinates).")
    lines.append("  - This report does not label any condition as 'moving' or "
                 "'static' and does not apply any threshold.")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Analyze the four motion conditions.")
    ap.add_argument("--input-dir", default=None,
                    help="Root directory containing the four condition folders.")
    args = ap.parse_args()

    base_dir = find_base_dir(args.input_dir)
    print(f"Base directory: {base_dir.resolve()}")
    ensure_dirs()

    all_data = {}

    for cond in CONDITIONS:
        folder = base_dir / cond
        print()
        print("=" * 60)
        print(f"Processing: {cond}")
        print("=" * 60)

        if not folder.is_dir():
            print(f"  [WARN] folder not found: {folder}")
            all_data[cond] = {"dfs": {}, "stats": {"condition": cond}}
            continue

        dfs = {}
        for key, candidates in FILE_CANDIDATES.items():
            path = resolve_file(folder, candidates)
            dfs[key] = load_csv(path, key)

        stats = {"condition": cond}
        stats.update(analyze_camera_motion(dfs["camera_motion"],
                                           dfs["filtered_motion"]))
        stats.update(analyze_object_motion(dfs["object_motion"]))
        stats.update(analyze_optical_flow(dfs["optical_flow"]))
        stats.update(analyze_fusion(dfs["motion_fusion"]))

        all_data[cond] = {"dfs": dfs, "stats": stats}

    # ---------------- Combined summary tables ----------------
    print()
    print("Writing comparison tables...")

    # experiment_summary.csv — curated key metrics
    summary_cols = [
        "condition",
        "camera_frames", "camera_valid_count", "camera_valid_pct",
        "camera_magnitude_mean", "camera_magnitude_median",
        "camera_magnitude_max", "camera_inlier_ratio_mean",
        "object_rows", "object_unique_tracks", "object_frames",
        "object_compensated_magnitude_mean",
        "object_compensated_magnitude_median",
        "object_compensation_valid_pct",
        "flow_rows", "flow_unique_tracks", "flow_frames",
        "flow_median_flow_magnitude_mean",
        "flow_median_flow_magnitude_median",
        "flow_mean_flow_magnitude_mean",
        "flow_mean_flow_magnitude_median",
        "fusion_rows",
    ]
    summary_rows = []
    for cond in CONDITIONS:
        s = all_data.get(cond, {}).get("stats", {"condition": cond})
        row = {"condition": cond}
        for c in summary_cols:
            if c == "condition":
                continue
            row[c] = s.get(c, np.nan)
        summary_rows.append(row)
    comparison = pd.DataFrame(summary_rows)
    comparison.to_csv(OUTPUT_DIR / "experiment_summary.csv", index=False)
    print(f"  [csv] {OUTPUT_DIR/'experiment_summary.csv'}")

    # camera_motion_comparison.csv
    cam_cols = ["condition"] + [c for c in (
        "camera_frames", "camera_valid_count", "camera_valid_pct",
        "camera_dx_mean", "camera_dx_median", "camera_dx_std",
        "camera_dy_mean", "camera_dy_median", "camera_dy_std",
        "camera_magnitude_mean", "camera_magnitude_median",
        "camera_magnitude_std", "camera_magnitude_p95",
        "camera_magnitude_max",
        "camera_inlier_ratio_mean", "camera_inlier_ratio_median",
        "camera_inliers_mean", "camera_bg_points_mean",
        "filtered_rows", "filtered_speed_mean", "filtered_speed_median",
        "filtered_speed_p95", "filtered_speed_max",
    ) if c in comparison.columns or c == "condition"]
    comparison[cam_cols].to_csv(
        OUTPUT_DIR / "camera_motion_comparison.csv", index=False)
    print(f"  [csv] {OUTPUT_DIR/'camera_motion_comparison.csv'}")

    # object_motion_comparison.csv
    obj_cols = ["condition"] + [c for c in comparison.columns if
                                c.startswith("object_")]
    comparison[obj_cols].to_csv(
        OUTPUT_DIR / "object_motion_comparison.csv", index=False)
    print(f"  [csv] {OUTPUT_DIR/'object_motion_comparison.csv'}")

    # optical_flow_comparison.csv
    flow_cols = ["condition"] + [c for c in comparison.columns if
                                 c.startswith("flow_")]
    comparison[flow_cols].to_csv(
        OUTPUT_DIR / "optical_flow_comparison.csv", index=False)
    print(f"  [csv] {OUTPUT_DIR/'optical_flow_comparison.csv'}")

    # class_motion_summary.csv
    class_df = build_class_summary(all_data)
    class_df.to_csv(OUTPUT_DIR / "class_motion_summary.csv", index=False)
    print(f"  [csv] {OUTPUT_DIR/'class_motion_summary.csv'}")

    # ---------------- Plots ----------------
    print()
    print("Generating plots...")

    for cond in CONDITIONS:
        payload = all_data.get(cond)
        if not payload:
            continue
        cam = payload["dfs"].get("camera_motion")
        filt = payload["dfs"].get("filtered_motion")
        obj = payload["dfs"].get("object_motion")
        flow = payload["dfs"].get("optical_flow")

        if cam is not None and "dx" in cam.columns and "dy" in cam.columns:
            cam = cam.copy()
            cam["_cam_mag"] = magnitude(cam["dx"], cam["dy"])
            plot_series(cam, "frame_index", "_cam_mag",
                        f"Camera motion magnitude vs frame — {cond}",
                        f"camera_magnitude_vs_frame__{cond}.png",
                        ylabel="|camera| (px)")

        if filt is not None:
            fdx = next((c for c in ("filtered_dx", "compensated_dx", "dx")
                        if c in filt.columns), None)
            fdy = next((c for c in ("filtered_dy", "compensated_dy", "dy")
                        if c in filt.columns), None)
            if fdx and fdy:
                filt = filt.copy()
                filt["_filt_mag"] = magnitude(filt[fdx], filt[fdy])
                plot_series(filt, "frame_index", "_filt_mag",
                            f"Filtered camera motion magnitude vs frame — {cond}",
                            f"filtered_camera_magnitude_vs_frame__{cond}.png",
                            ylabel="|filtered| (px)")

        if obj is not None:
            for col in ("observed_speed", "compensated_speed",
                        "compensated_magnitude", "observed_dx"):
                if col in obj.columns:
                    plot_series(obj, "frame_index", col,
                                f"Object {col} vs frame — {cond}",
                                f"object_{col}_vs_frame__{cond}.png",
                                ylabel=col)

        if flow is not None:
            for col in ("median_flow_magnitude", "mean_flow_magnitude",
                        "median_flow_dx", "median_flow_dy"):
                if col in flow.columns:
                    plot_series(flow, "frame_index", col,
                                f"Optical flow {col} vs frame — {cond}",
                                f"optical_{col}_vs_frame__{cond}.png",
                                ylabel=col)

    # Cross-condition comparisons
    cam_mean_by_cond = {}
    flow_med_by_cond = {}
    obj_speed_by_cond = {}
    cam_dist_by_cond = {}
    flow_dist_by_cond = {}
    obj_dist_by_cond = {}

    for cond in CONDITIONS:
        s = all_data.get(cond, {}).get("stats", {})
        cam_mean_by_cond[cond] = s.get("camera_magnitude_mean", np.nan)

        payload = all_data.get(cond)
        if not payload:
            continue
        flow = payload["dfs"].get("optical_flow")
        obj = payload["dfs"].get("object_motion")
        cam = payload["dfs"].get("camera_motion")

        if flow is not None and "median_flow_magnitude" in flow.columns:
            med = numeric(flow["median_flow_magnitude"]).dropna()
            flow_med_by_cond[cond] = float(med.mean()) if not med.empty else np.nan
            flow_dist_by_cond[cond] = med

        if obj is not None:
            speed_col = next((c for c in ("compensated_speed", "observed_speed")
                              if c in obj.columns), None)
            if speed_col:
                sp = numeric(obj[speed_col]).dropna()
                obj_speed_by_cond[cond] = (
                    float(sp.mean()) if not sp.empty else np.nan)
                obj_dist_by_cond[cond] = sp

        if cam is not None and "dx" in cam.columns and "dy" in cam.columns:
            mag = magnitude(cam["dx"], cam["dy"]).dropna()
            cam_dist_by_cond[cond] = mag

    plot_bar(cam_mean_by_cond,
             "Mean camera motion magnitude per condition",
             "|camera| (px)",
             "comparison_camera_magnitude.png",
             color="#1f77b4")

    plot_bar(flow_med_by_cond,
             "Mean of per-frame median optical-flow magnitude per condition",
             "median flow magnitude",
             "comparison_optical_flow_magnitude.png",
             color="#d62728")

    plot_bar(obj_speed_by_cond,
             "Mean compensated object speed per condition",
             "compensated speed (px/frame)",
             "comparison_object_speed.png",
             color="#2ca02c")

    plot_box(cam_dist_by_cond,
             "Distribution of camera motion magnitude per condition",
             "|camera| (px)",
             "comparison_camera_magnitude_box.png",
             color="#1f77b4")

    plot_box(flow_dist_by_cond,
             "Distribution of optical-flow magnitude per condition",
             "median flow magnitude",
             "comparison_optical_flow_magnitude_box.png",
             color="#d62728")

    plot_box(obj_dist_by_cond,
             "Distribution of compensated object speed per condition",
             "compensated speed (px/frame)",
             "comparison_object_speed_box.png",
             color="#2ca02c")

    # ---------------- Report ----------------
    report_path = OUTPUT_DIR / "experiment_report.txt"
    write_report(report_path, all_data, comparison)
    print(f"  [txt] {report_path}")

    print()
    print("=" * 60)
    print("Analysis complete.")
    print(f"  Output directory: {OUTPUT_DIR.resolve()}")
    print(f"  Plots directory:  {PLOTS_DIR.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()