"""
Configuration for BlindAssistv2 MOT evaluation.

This module holds pure configuration data consumed by
``backend.evaluation.mot_loader`` and ``backend.evaluation.evaluator``.
It performs no loading, no matching, and no metric computation.

Three public dataclasses each target one side of the evaluation:

- ``EvaluationSettings`` maps 1:1 to the keyword arguments of
  ``evaluate_mot()``.
- ``GroundTruthSource`` maps 1:1 to the keyword arguments of
  ``load_mot_from_zip()`` (excluding the positional ZIP path).
- ``PredictionSource`` describes where MOT-format prediction annotations
  are expected to be written by downstream code.

Typical usage
-------------
::

    from backend.evaluation.config import (
        EvaluationSettings, GroundTruthSource,
    )
    from backend.evaluation.mot_loader import load_mot_from_zip
    from backend.evaluation.evaluator import evaluate_mot

    gt_source = GroundTruthSource(
        zip_path="data/ground_truth/advio-22-ground-truth.zip",
        frame_count=2640,
    )
    settings = EvaluationSettings()  # 0.5 IoU, policy='ignore', MOT person

    gt = load_mot_from_zip(gt_source.zip_path, **gt_source.to_loader_kwargs())
    predictions = ...  # MOTSequence of BlindAssist predictions
    result = evaluate_mot(gt, predictions, **settings.to_evaluator_kwargs())

Class-ID conventions (IMPORTANT)
--------------------------------
The evaluator's ``class_filter`` operates on **MOT annotation class
IDs**, not on raw YOLO class IDs. These two conventions differ:

- ``YOLO_PERSON_CLASS_ID = 0``
    The COCO/YOLO class ID for "person", as produced by the detector
    (``models/yolo26n.pt``) and consumed by ByteTrack. Raw detector
    output carries class 0 for people.

- ``MOT_PERSON_CLASS_ID = 1``
    The class ID for "person" inside MOT 1.1 annotation files. The
    current CVAT ground-truth export uses ``class_id = 1`` for every
    person row, and the accompanying ``labels.txt`` maps ``1 -> person``.

Therefore:

- ``DEFAULT_CLASS_FILTER = MOT_PERSON_CLASS_ID``, so that a default
  ``EvaluationSettings`` selects person rows from both the ground-truth
  ``MOTSequence`` and any prediction ``MOTSequence`` built in the same
  MOT 1.1 format.
- Downstream prediction-export code MUST convert YOLO person detections
  (class 0) into MOT person annotations (class 1) when writing the MOT
  file. Otherwise the evaluator's ``class_filter = 1`` will exclude
  every prediction and produce zero true positives by construction.

Annotation scope
----------------
The CVAT ground truth for this project covers only prominent, close-range
people. That is why ``unmatched_prediction_policy`` defaults to
``'ignore'``: unmatched predictions are not counted as false positives.
Under this policy the evaluator reports precision and F1 as ``None``
(with a warning) and marks IDF1 as conditional.

Assumptions
-----------
- The ground-truth ZIP follows the CVAT MOT export layout: a ``gt/``
  directory containing ``gt.txt`` and, optionally, ``labels.txt``.
- ``frame_count=2640`` is specific to the current ADVIO-22 sequence and
  must be overridden for other videos.
- The prediction file path is expected to be a MOT 1.1 text file whose
  ``class_id`` column uses ``MOT_PERSON_CLASS_ID`` (= 1) for people.
  This module only records the intended location; writing the file is
  downstream code's responsibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional


# --------------------------------------------------------------------------- #
# Module-level constants
# --------------------------------------------------------------------------- #

DEFAULT_IOU_THRESHOLD: float = 0.5

# Policy values understood by ``evaluate_mot``. Kept in sync with
# ``evaluator.py`` without importing it, so this configuration module
# remains a leaf dependency and does not participate in any import cycle.
POLICY_IGNORE: str = "ignore"
POLICY_COUNT: str = "count"
VALID_POLICIES: frozenset = frozenset({POLICY_IGNORE, POLICY_COUNT})

DEFAULT_UNMATCHED_PREDICTION_POLICY: str = POLICY_IGNORE

# ---------------------------------------------------------------------------
# Person class IDs
#
# Two distinct conventions are used in this project. Do not conflate them.
#
#   YOLO_PERSON_CLASS_ID
#       The class ID emitted by the YOLO detector (and consumed by
#       ByteTrack). This is the COCO class 0.
#
#   MOT_PERSON_CLASS_ID
#       The class ID written in MOT 1.1 annotation files. The current
#       CVAT export for this project uses class_id=1 for every person
#       row, and labels.txt maps 1 -> "person".
#
# The evaluator filters MOT annotation class IDs. Prediction-export code
# must therefore convert YOLO class 0 -> MOT class 1.
# ---------------------------------------------------------------------------
YOLO_PERSON_CLASS_ID: int = 0
MOT_PERSON_CLASS_ID: int = 1

# ``class_filter`` in ``evaluate_mot`` operates on MOT class IDs, so the
# default is the MOT person class ID, not the YOLO person class ID.
DEFAULT_CLASS_FILTER: Optional[int] = MOT_PERSON_CLASS_ID

# Default MOT entry paths inside the ground-truth ZIP (CVAT export layout).
DEFAULT_GT_ENTRY_PATH: str = "gt/gt.txt"
DEFAULT_LABELS_ENTRY_PATH: Optional[str] = "gt/labels.txt"

# ADVIO-22 sequence length. Override via ``GroundTruthSource`` for other
# sequences.
ADVIO22_FRAME_COUNT: int = 2640
DEFAULT_GT_FRAME_COUNT: Optional[int] = ADVIO22_FRAME_COUNT

DEFAULT_ENCODING: str = "utf-8-sig"

# Suggested filename for the MOT-format predictions file written by
# downstream code. Callers typically override with a full path.
DEFAULT_PREDICTION_OUTPUT_PATH: str = "predictions_mot.txt"


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #

def _require_non_empty_str(value: str, name: str) -> None:
    if not isinstance(value, str):
        raise ValueError(
            f"{name} must be a string, got {type(value).__name__}"
        )
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_bool(value: bool, name: str) -> None:
    """Strict boolean check. ``1``/``0`` are rejected — only ``True`` and
    ``False`` pass, since ``bool`` is a subclass of ``int`` but not the
    reverse."""
    if not isinstance(value, bool):
        raise ValueError(
            f"{name} must be a bool (True or False), "
            f"got {type(value).__name__}"
        )


def _require_optional_non_negative_int(
    value: Optional[int], name: str
) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{name} must be an int or None, got {type(value).__name__}"
        )
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _require_optional_positive_int(
    value: Optional[int], name: str
) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{name} must be an int or None, got {type(value).__name__}"
        )
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #

@dataclass
class EvaluationSettings:
    """Keyword arguments for ``evaluate_mot()``.

    Attributes
    ----------
    iou_threshold
        Minimum IoU for a valid match, in ``(0, 1]``. Default 0.5.
    unmatched_prediction_policy
        ``'ignore'`` (default) or ``'count'``. Under ``'ignore'``,
        unmatched predictions do not count as false positives, and the
        evaluator reports precision and F1 as ``None`` with a warning.
    class_filter
        Optional **MOT** class id filter. Default is
        ``MOT_PERSON_CLASS_ID`` (= 1), matching the class id written in
        the CVAT MOT ground-truth export. This is NOT the YOLO person
        class id (0); prediction-export code must convert YOLO class 0
        to MOT class 1 when writing the prediction MOT file. Set to
        ``None`` to disable class filtering entirely.
    start_frame, end_frame
        Optional inclusive 1-based frame window. ``None`` means the
        evaluator infers the window from the ground-truth sequence's
        ``frame_count`` when available.
    """

    iou_threshold: float = DEFAULT_IOU_THRESHOLD
    unmatched_prediction_policy: str = (
        DEFAULT_UNMATCHED_PREDICTION_POLICY
    )
    class_filter: Optional[int] = DEFAULT_CLASS_FILTER
    start_frame: Optional[int] = None
    end_frame: Optional[int] = None

    def __post_init__(self) -> None:
        # iou_threshold
        if isinstance(self.iou_threshold, bool) or not isinstance(
            self.iou_threshold, (int, float)
        ):
            raise ValueError(
                f"iou_threshold must be a number, "
                f"got {type(self.iou_threshold).__name__}"
            )
        t = float(self.iou_threshold)
        if not math.isfinite(t):
            raise ValueError(
                f"iou_threshold must be finite, "
                f"got {self.iou_threshold!r}"
            )
        if not (0.0 < t <= 1.0):
            raise ValueError(
                f"iou_threshold must be in (0, 1], "
                f"got {self.iou_threshold!r}"
            )

        # unmatched_prediction_policy
        if self.unmatched_prediction_policy not in VALID_POLICIES:
            raise ValueError(
                f"unmatched_prediction_policy must be one of "
                f"{sorted(VALID_POLICIES)}, "
                f"got {self.unmatched_prediction_policy!r}"
            )

        # class_filter
        _require_optional_non_negative_int(
            self.class_filter, "class_filter"
        )

        # start_frame / end_frame
        _require_optional_positive_int(self.start_frame, "start_frame")
        _require_optional_positive_int(self.end_frame, "end_frame")
        if (
            self.start_frame is not None
            and self.end_frame is not None
            and self.end_frame < self.start_frame
        ):
            raise ValueError(
                f"end_frame ({self.end_frame}) must be >= "
                f"start_frame ({self.start_frame})"
            )

    def to_evaluator_kwargs(self) -> Dict[str, object]:
        """Return keyword arguments suitable for ``evaluate_mot()``."""
        return {
            "iou_threshold": self.iou_threshold,
            "unmatched_prediction_policy": (
                self.unmatched_prediction_policy
            ),
            "class_filter": self.class_filter,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
        }


@dataclass
class GroundTruthSource:
    """Where and how to load MOT ground-truth annotations.

    Attributes
    ----------
    zip_path
        Path to the ground-truth ZIP archive. Required; must be non-empty.
        Typically supplied by the caller (e.g. the CVAT MOT export).
    gt_entry_path
        Entry path inside the archive for the MOT annotation file.
        Default ``'gt/gt.txt'`` (CVAT MOT export layout).
    labels_entry_path
        Entry path inside the archive for the labels file, or ``None``
        to skip label loading. Default ``'gt/labels.txt'``.
    frame_count
        Total number of frames in the annotated video. Default is the
        ADVIO-22 sequence length (2640). Set to ``None`` if unknown;
        set to a different integer for other sequences.
    encoding
        Text encoding for both entries. Default ``'utf-8-sig'``, which
        transparently handles plain UTF-8 and UTF-8 with a BOM.
    strict_labels
        When ``True``, a missing labels file is treated as an error
        during loading. Default ``False`` (labels optional). Must be a
        boolean; ``1``/``0`` are rejected.
    """

    zip_path: str
    gt_entry_path: str = DEFAULT_GT_ENTRY_PATH
    labels_entry_path: Optional[str] = DEFAULT_LABELS_ENTRY_PATH
    frame_count: Optional[int] = DEFAULT_GT_FRAME_COUNT
    encoding: str = DEFAULT_ENCODING
    strict_labels: bool = False

    def __post_init__(self) -> None:
        _require_non_empty_str(self.zip_path, "zip_path")
        _require_non_empty_str(self.gt_entry_path, "gt_entry_path")
        if self.labels_entry_path is not None:
            _require_non_empty_str(
                self.labels_entry_path, "labels_entry_path"
            )
        _require_optional_positive_int(self.frame_count, "frame_count")
        _require_non_empty_str(self.encoding, "encoding")
        _require_bool(self.strict_labels, "strict_labels")

    def to_loader_kwargs(self) -> Dict[str, object]:
        """Return kwargs for ``load_mot_from_zip()``, excluding the
        positional ``zip_path`` argument."""
        return {
            "gt_path": self.gt_entry_path,
            "labels_path": self.labels_entry_path,
            "encoding": self.encoding,
            "frame_count": self.frame_count,
            "strict_labels": self.strict_labels,
        }


@dataclass
class PredictionSource:
    """Where MOT-format prediction annotations are expected to be saved.

    The evaluator neither reads nor writes this file. Downstream code is
    expected to convert BlindAssist's detector + ByteTrack output into
    MOT 1.1 rows, **remapping YOLO person detections (class 0) to MOT
    person annotations (class 1)**, writing them to ``output_path``, and
    then loading the file via ``load_mot_from_files`` before calling
    ``evaluate_mot``.

    Attributes
    ----------
    output_path
        Filesystem path for the MOT-format predictions. Default is a
        bare filename; callers should normally supply a full path such
        as ``'data/logs/advio-22/predictions_mot.txt'``.
    encoding
        Text encoding for the file. Default ``'utf-8-sig'``.
    """

    output_path: str = DEFAULT_PREDICTION_OUTPUT_PATH
    encoding: str = DEFAULT_ENCODING

    def __post_init__(self) -> None:
        _require_non_empty_str(self.output_path, "output_path")
        _require_non_empty_str(self.encoding, "encoding")


__all__ = [
    # Constants
    "DEFAULT_IOU_THRESHOLD",
    "DEFAULT_UNMATCHED_PREDICTION_POLICY",
    "POLICY_IGNORE",
    "POLICY_COUNT",
    "VALID_POLICIES",
    "YOLO_PERSON_CLASS_ID",
    "MOT_PERSON_CLASS_ID",
    "DEFAULT_CLASS_FILTER",
    "DEFAULT_GT_ENTRY_PATH",
    "DEFAULT_LABELS_ENTRY_PATH",
    "ADVIO22_FRAME_COUNT",
    "DEFAULT_GT_FRAME_COUNT",
    "DEFAULT_ENCODING",
    "DEFAULT_PREDICTION_OUTPUT_PATH",
    # Dataclasses
    "EvaluationSettings",
    "GroundTruthSource",
    "PredictionSource",
]