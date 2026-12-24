"""
Run the existing BlindAssistv2 IMU pipeline on ADVIO sequence 22 and
export per-frame orientation estimates.

Inputs (existing, NOT modified):
    backend/imu/imu_pipeline.py   — ImuPipeline, ImuConfig, ImuSample
    backend/imu/advio22_config.py — build_advio22_config(dataset_root)

Reads:
    <DATASET_ROOT>/iphone/frames.csv   (format auto-detected at runtime)

Writes:
    backend/imu/output/advio22_orientation.csv

The pipeline's stateful estimator is queried in chronological order;
the output CSV preserves the original frame index and timestamp for
every row. ARKit, ground truth, camera calibration, and extrinsic
transforms are NOT used here.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple


# --- make ``backend.imu.*`` importable regardless of CWD ---------------
_THIS_FILE = Path(__file__).resolve()
_SCRIPT_DIR = _THIS_FILE.parent             # .../backend/imu
_PROJECT_ROOT = _SCRIPT_DIR.parent.parent   # project root
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.imu.advio22_config import build_advio22_config  # noqa: E402
from backend.imu.imu_pipeline import ImuPipeline  # noqa: E402


DATASET_ROOT = Path(
    r"C:\CourseWork\4th Year\Sem 8\Project work\BlindAssistv2"
    r"\datasets\ADVIO\advio-22\trimmed_segment"
)

OUTPUT_PATH = _SCRIPT_DIR / "output" / "advio22_orientation.csv"


# ---------------------------------------------------------------------
# frames.csv loading
# ---------------------------------------------------------------------

def _looks_like_float(s: str) -> bool:
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _is_integer_literal(s: str) -> bool:
    try:
        f = float(s)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f == int(f)


def _detect_columns(
    header: Optional[List[str]], n_cols: int
) -> Tuple[int, int]:
    """Return ``(frame_index_col, timestamp_col)``.

    ``frame_index_col == -1`` means "synthesize from row position".
    """
    if header is not None:
        ts_col = None
        idx_col = None
        for i, name in enumerate(header):
            lname = name.strip().lower()
            if ts_col is None and (
                "timestamp" in lname
                or lname == "time"
                or "time" in lname
                or lname.endswith("_ts")
            ):
                ts_col = i
            elif idx_col is None and (
                "frame" in lname
                or "index" in lname
                or lname.endswith("_idx")
            ):
                idx_col = i
        if ts_col is None:
            ts_col = n_cols - 1
        if idx_col is None:
            if n_cols == 1:
                # Header has only a timestamp column: synthesize frame
                # indices from row positions.
                idx_col = -1
            else:
                idx_col = 0 if ts_col != 0 else 1
        return idx_col, ts_col

    # Headerless.
    if n_cols == 1:
        return -1, 0
    return 0, 1  # refined by caller using sample values


def load_frames_csv(path: Path) -> List[Tuple[int, float]]:
    """Return ``[(frame_index, timestamp_s), ...]`` from frames.csv.

    Format is *detected at runtime*:

    - optional header row (any non-numeric cell in row 1 → header)
    - 1 column: timestamps only → frame indices are row positions
    - ≥2 columns: tries header names, otherwise defaults to
      ``frame_index,timestamp`` (verified by inspecting integer-ness of
      the first few rows)
    """
    if not path.is_file():
        raise FileNotFoundError(f"frames.csv not found: {path}")

    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        raw_rows = [row for row in reader if row and any(c.strip() for c in row)]

    if not raw_rows:
        raise ValueError(f"frames.csv is empty: {path}")

    first_row = raw_rows[0]
    n_cols = len(first_row)

    has_header = not all(_looks_like_float(c) for c in first_row)
    if has_header:
        header = first_row
        data_rows = raw_rows[1:]
        first_data_line = 2
    else:
        header = None
        data_rows = raw_rows
        first_data_line = 1

    if not data_rows:
        raise ValueError(f"frames.csv contains only a header: {path}")

    idx_col, ts_col = _detect_columns(header, n_cols)

    # Refine headerless 2-column heuristic: integer-only column is
    # almost certainly the frame index.
    if not has_header and n_cols >= 2 and idx_col >= 0 and ts_col >= 0:
        sample = data_rows[: min(5, len(data_rows))]
        c0_int = all(_is_integer_literal(r[0]) for r in sample if len(r) > 0)
        c1_int = all(_is_integer_literal(r[1]) for r in sample if len(r) > 1)
        if c0_int and not c1_int:
            idx_col, ts_col = 0, 1
        elif c1_int and not c0_int:
            idx_col, ts_col = 1, 0
        else:
            idx_col, ts_col = 0, 1

    max_col = max(idx_col, ts_col)
    if n_cols <= max_col:
        raise ValueError(
            f"frames.csv first row has {n_cols} column(s), but column "
            f"index {max_col} is required: {first_row!r}"
        )

    frames: List[Tuple[int, float]] = []
    for line_no, row in enumerate(data_rows, start=first_data_line):
        # --- frame index -------------------------------------------------
        if idx_col == -1:
            idx = line_no - first_data_line
        else:
            if idx_col >= len(row):
                raise ValueError(
                    f"frames.csv row {line_no} missing frame-index column "
                    f"{idx_col}: {row!r}"
                )
            raw_idx = row[idx_col]
            try:
                idx_val = float(raw_idx)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Malformed frame index at frames.csv row {line_no}: "
                    f"{raw_idx!r}"
                ) from exc
            if not math.isfinite(idx_val) or idx_val != int(idx_val):
                raise ValueError(
                    f"Frame index at frames.csv row {line_no} is not an "
                    f"integer: {raw_idx!r}"
                )
            idx = int(idx_val)

        # --- timestamp ---------------------------------------------------
        if ts_col >= len(row):
            raise ValueError(
                f"frames.csv row {line_no} missing timestamp column "
                f"{ts_col}: {row!r}"
            )
        raw_ts = row[ts_col]
        try:
            ts = float(raw_ts)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Malformed timestamp at frames.csv row {line_no}: "
                f"{raw_ts!r}"
            ) from exc

        frames.append((idx, ts))

    return frames


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------

def write_output_csv(out_path: Path, rows: List[dict]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame_index",
                "video_timestamp_s",
                "orientation_valid",
                "qw", "qx", "qy", "qz",
                "accel_valid", "ax", "ay", "az",
                "gyro_valid", "gx", "gy", "gz",
            ]
        )
        for r in rows:
            out: List[object] = [
                r["frame_index"],
                f"{r['timestamp']:.9f}",
                int(r["orientation_valid"]),
            ]
            q = r["orientation"]
            if q is None:
                out += ["", "", "", ""]
            else:
                out += [
                    f"{float(q[0]):.9f}", f"{float(q[1]):.9f}",
                    f"{float(q[2]):.9f}", f"{float(q[3]):.9f}",
                ]

            out.append(int(r["accel_valid"]))
            a = r["accel"]
            if a is None:
                out += ["", "", ""]
            else:
                out += [
                    f"{float(a[0]):.9f}", f"{float(a[1]):.9f}",
                    f"{float(a[2]):.9f}",
                ]

            out.append(int(r["gyro_valid"]))
            g = r["gyro"]
            if g is None:
                out += ["", "", ""]
            else:
                out += [
                    f"{float(g[0]):.9f}", f"{float(g[1]):.9f}",
                    f"{float(g[2]):.9f}",
                ]

            w.writerow(out)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> int:
    print(f"Dataset root: {DATASET_ROOT}")
    if not DATASET_ROOT.is_dir():
        print(
            f"ERROR: dataset root does not exist: {DATASET_ROOT}",
            file=sys.stderr,
        )
        return 1

    frames_path = DATASET_ROOT / "iphone" / "frames.csv"
    print(f"Frames CSV:   {frames_path}")
    if not frames_path.is_file():
        print(f"ERROR: frames.csv not found: {frames_path}", file=sys.stderr)
        return 1

    try:
        frames = load_frames_csv(frames_path)
    except Exception as exc:
        print(f"ERROR loading frames.csv: {exc}", file=sys.stderr)
        return 1

    if not frames:
        print("ERROR: no frames loaded from frames.csv", file=sys.stderr)
        return 1

    # Strict validation of timestamps, plus duplicate detection.
    seen_ts: dict = {}
    duplicate_count = 0
    for idx, ts in frames:
        if not math.isfinite(ts):
            print(
                f"ERROR: non-finite timestamp for frame {idx}: {ts!r}",
                file=sys.stderr,
            )
            return 1
        if ts < 0.0:
            print(
                f"ERROR: negative timestamp for frame {idx}: {ts!r}",
                file=sys.stderr,
            )
            return 1
        if ts in seen_ts:
            duplicate_count += 1
        else:
            seen_ts[ts] = idx

    print(f"Loaded {len(frames)} frame timestamps from frames.csv.")
    if duplicate_count:
        print(f"Detected {duplicate_count} duplicate-timestamp row(s).")

    # Build config using the existing module.
    try:
        config = build_advio22_config(DATASET_ROOT)
    except Exception as exc:
        print(f"ERROR building ADVIO-22 config: {exc}", file=sys.stderr)
        return 1

    # Initialize the existing pipeline.
    try:
        pipeline = ImuPipeline(config)
        pipeline.load()
    except Exception as exc:
        print(f"ERROR initializing IMU pipeline: {exc}", file=sys.stderr)
        return 1

    # Surface any rows dropped by the CSV readers inside the pipeline.
    for key, value in pipeline.diagnostics.items():
        if key.endswith("_dropped_rows") and value:
            print(f"WARNING: {key} = {value}")

    # The estimator is stateful and requires non-decreasing timestamps,
    # so query in chronological order. Preserve original frame indices.
    sorted_frames = sorted(frames, key=lambda p: p[1])

    results: List[dict] = []
    exception_count = 0
    for idx, ts in sorted_frames:
        try:
            sample = pipeline.orientation_at(ts)
        except Exception as exc:
            print(
                f"WARNING: orientation_at({ts}) raised for frame {idx}: "
                f"{exc}",
                file=sys.stderr,
            )
            exception_count += 1
            sample = None

        results.append(
            {
                "frame_index": idx,
                "timestamp": ts,
                "orientation_valid": bool(
                    sample is not None and sample.orientation_valid
                ),
                "orientation": (
                    sample.orientation
                    if sample is not None and sample.orientation_valid
                    else None
                ),
                "accel_valid": bool(
                    sample is not None and sample.accel_valid
                ),
                "accel": (
                    sample.accel
                    if sample is not None and sample.accel_valid
                    else None
                ),
                "gyro_valid": bool(
                    sample is not None and sample.gyro_valid
                ),
                "gyro": (
                    sample.gyro
                    if sample is not None and sample.gyro_valid
                    else None
                ),
            }
        )

    # Write output in original frame-index order.
    results.sort(key=lambda r: r["frame_index"])

    try:
        write_output_csv(OUTPUT_PATH, results)
    except Exception as exc:
        print(f"ERROR writing output CSV: {exc}", file=sys.stderr)
        return 1

    # --- Summary -----------------------------------------------------
    n_total = len(results)
    n_orient = sum(1 for r in results if r["orientation_valid"])
    n_no_orient = n_total - n_orient
    n_accel = sum(1 for r in results if r["accel_valid"])
    n_gyro = sum(1 for r in results if r["gyro_valid"])
    ts_list = [r["timestamp"] for r in results]

    print()
    print("=== Execution summary ===")
    print(f"Video timestamps loaded:     {n_total}")
    print(f"Duplicate timestamp rows:    {duplicate_count}")
    print(f"Valid orientation estimates: {n_orient}")
    print(f"Unavailable estimates:       {n_no_orient}")
    print(f"Pipeline exceptions:         {exception_count}")
    print(f"Frames with valid accel:     {n_accel}")
    print(f"Frames with valid gyro:      {n_gyro}")
    print(f"First video timestamp: {min(ts_list):.6f} s")
    print(f"Last video timestamp:  {max(ts_list):.6f} s")
    print(f"Output CSV: {OUTPUT_PATH}")

    # Initialization / synchronization warnings.
    if n_orient == 0:
        print(
            "WARNING: orientation estimator never produced an estimate. "
            "Most likely it never initialized (no accelerometer sample "
            "within the gravity tolerance was available for any of the "
            "requested video timestamps)."
        )
    elif n_orient < n_total - exception_count:
        print(
            "WARNING: some frames have no orientation estimate. "
            "See 'orientation_valid' column in the output CSV."
        )

    if n_accel == 0:
        print("WARNING: no frames had valid accelerometer data.")
    if n_gyro == 0:
        print("WARNING: no frames had valid gyroscope data.")

    if exception_count > 0:
        print(
            f"WARNING: {exception_count} frame(s) raised exceptions in "
            f"orientation_at(); diagnostic CSV was still written. See "
            f"stderr for the per-frame messages."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())