"""
Export BlindAssist YOLO + ByteTrack person tracks to a CVAT MOT 1.1 ZIP.

Run from the BlindAssistv2 project root:
    python backend/export_cvat_mot.py path\to\video.mp4

The detector and tracker call sequence intentionally matches backend/main.py:
    detections = detector.detect(frame)
    tracked_objects = tracker.update(...)
Person filtering is performed AFTER tracking, as in main.py.
"""

import argparse
import csv
import math
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from detection.detector import ObjectDetector
from detection.tracker import ByteTrackTracker


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export BlindAssist person tracks as CVAT MOT 1.1 annotations."
    )
    parser.add_argument("video", type=Path, help="Input video path")
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models" / "yolo26n.pt"),
        help="YOLO detection model (default: models/yolo26n.pt)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output ZIP path (default: <video_stem>_cvat_mot.zip beside video)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=300,
        help="Print progress every N frames (default: 300)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    video_path = args.video.expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")

    output_zip = (
        args.output.expanduser().resolve()
        if args.output
        else video_path.with_name(f"{video_path.stem}_cvat_mot.zip")
    )
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    detector = ObjectDetector(str(model_path))

    # Match main.py exactly: it currently configures ByteTrack at 30 FPS.
    tracker = ByteTrackTracker(
        class_names=detector.model.names,
        frame_rate=30,
    )

    frame_index = 0
    person_rows = 0
    unique_track_ids = set()

    try:
        with TemporaryDirectory(prefix="blindassist_mot_") as temp_dir:
            gt_path = Path(temp_dir) / "gt" / "gt.txt"
            labels_path = Path(temp_dir) / "gt" / "labels.txt"
            gt_path.parent.mkdir(parents=True, exist_ok=True)

            # CVAT MOT class_id is 1-based; the only exported label is person.
            labels_path.write_text("person\n", encoding="utf-8")

            with gt_path.open("w", newline="", encoding="utf-8") as gt_file:
                writer = csv.writer(gt_file, lineterminator="\n")

                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break

                    timestamp = frame_index / fps

                    # Same full-detection -> ByteTrack order as main.py.
                    detections = detector.detect(frame)
                    tracked_objects = tracker.update(
                        detections=detections,
                        frame_index=frame_index,
                        timestamp=timestamp,
                    )

                    height, width = frame.shape[:2]

                    # Match main.py: select person tracks AFTER ByteTrack.
                    for obj in tracked_objects:
                        class_name = str(
                            getattr(obj, "class_name", "")
                        ).strip().lower()
                        if class_name != "person":
                            continue

                        try:
                            track_id = int(obj.track_id)
                            x1, y1, x2, y2 = (
                                float(obj.bbox[0]),
                                float(obj.bbox[1]),
                                float(obj.bbox[2]),
                                float(obj.bbox[3]),
                            )
                        except (TypeError, ValueError, IndexError, AttributeError):
                            continue

                        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                            continue

                        # Clip to image bounds and reject empty boxes.
                        x1 = max(0.0, min(x1, float(width)))
                        y1 = max(0.0, min(y1, float(height)))
                        x2 = max(0.0, min(x2, float(width)))
                        y2 = max(0.0, min(y2, float(height)))
                        box_w = x2 - x1
                        box_h = y2 - y1
                        if track_id < 0 or box_w <= 0 or box_h <= 0:
                            continue

                        # CVAT MOT 1.1:
                        # frame, track, x, y, w, h, not_ignored, class_id, visibility
                        # CVAT frame numbering starts at 1.
                        writer.writerow([
                            frame_index + 1,
                            track_id,
                            f"{x1:.3f}",
                            f"{y1:.3f}",
                            f"{box_w:.3f}",
                            f"{box_h:.3f}",
                            1,
                            1,
                            1.0,
                        ])
                        person_rows += 1
                        unique_track_ids.add(track_id)

                    # The tracker's history is diagnostic bookkeeping only;
                    # the underlying ByteTrack state is maintained separately.
                    # This exporter does not need historical object lists.
                    history = getattr(tracker, "history", None)
                    if isinstance(history, dict):
                        history.clear()

                    frame_index += 1
                    if args.progress_every > 0 and frame_index % args.progress_every == 0:
                        print(
                            f"[EXPORT] {frame_index}/{total_frames or '?'} frames | "
                            f"{person_rows} person boxes | "
                            f"{len(unique_track_ids)} track IDs"
                        )

            # Only gt/ is needed for CVAT annotation upload.
            with zipfile.ZipFile(
                output_zip, "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                archive.write(gt_path, "gt/gt.txt")
                archive.write(labels_path, "gt/labels.txt")

    finally:
        cap.release()

    print("\n[COMPLETE]")
    print(f"Video frames processed : {frame_index}")
    print(f"Person boxes exported  : {person_rows}")
    print(f"Unique person track IDs: {len(unique_track_ids)}")
    print(f"CVAT annotation ZIP    : {output_zip}")


if __name__ == "__main__":
    main()
