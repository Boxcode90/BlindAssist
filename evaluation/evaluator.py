"""
MOT evaluator for BlindAssistv2.

Compares ground-truth MOT annotations (produced by CVAT and exported as
MOT 1.1) against BlindAssist's detector + ByteTrack predictions, both
represented as :class:`backend.evaluation.mot_loader.MOTSequence`.

Scope
-----
- Pure in-memory evaluation: no file loading, no video processing, no
  detector / tracker execution.
- Uses only the public API of ``mot_loader.py`` (``MOTSequence``,
  ``MOTAnnotation``).
- Compatible with Python 3.8+ and requires no third-party library.

Design summary
--------------
- The evaluation window is determined from ``start_frame`` /
  ``end_frame`` if supplied, otherwise from ``ground_truth.frame_count``
  when available, otherwise from the union of observed frames (with a
  warning). The full inclusive window is iterated frame-by-frame, so
  frames with neither annotations nor predictions still count towards
  ``evaluated_frames``. No frame count is fabricated when neither the
  caller nor the ground-truth sequence supplies one.
- Per-frame optimal bipartite matching via a pure-Python Hungarian
  algorithm. Valid matches require ``IoU >= iou_threshold``. Among valid
  matches, the assignment first maximises the number of matches, then
  the sum of matched IoUs.
- Ground-truth annotations with ``not_ignored = False`` are excluded from
  matching. They still appear in the result as ``gt_annotations_ignored``
  and do not suppress predictions or act as ignore regions.
- Detection metrics (TP, FN, FP, recall, precision, F1, mean IoU) are
  reported. Under the default ``ignore`` unmatched-prediction policy,
  unmatched predictions are NOT counted as false positives, and
  precision and F1 are therefore reported as ``None`` — the policy makes
  those metrics undefined, not implicitly 1.0. Under ``count`` standard
  precision, F1, and MOTA are reported.
- Tracking metrics (ID switches, IDF1) are computed. MOTA is only
  reported under the ``count`` policy because MOTA's FP term is
  otherwise undefined.
- All metrics handle degenerate cases (no GT, no predictions, no
  matches, division by zero) and return ``None`` where a value is not
  meaningful, with the reason surfaced via ``warnings``.

Definitions used
----------------
- ``IoU(a, b) = |A ∩ B| / |A ∪ B|`` on ``(x, y, w, h)`` boxes. Degenerate
  boxes contribute IoU 0.
- ``TP``: number of frame-level ``(GT, prediction)`` pairs matched with
  IoU >= threshold.
- ``FN``: number of ``not_ignored=True`` GT annotations within the
  evaluated frame range that were not matched.
- ``FP``: number of predictions within the evaluated frame range that
  were not matched, under ``count`` policy. Under ``ignore`` policy FP is
  0 by construction; the true number of unmatched predictions is
  recoverable from the result as
  ``predictions_considered - true_positives`` but is not treated as a
  false-positive count.
- ``ID switches``: "matched-observation rule". For each GT track,
  consider the ordered sequence of frames in which that GT track was
  matched to a prediction. A switch is counted each time the matched
  prediction track ID differs from the previous matched prediction ID.
  Frames in between two matched observations — whether the GT was
  present but missed (detection FN) or absent from the annotations
  entirely — do not break this sequence and do not themselves
  contribute a switch; only a change in the *matched* prediction ID
  across such gaps does. This differs from strict CLEAR-MOT (Bernardin
  & Stiefelhagen, 2008), which resets the "previous matched identity"
  on each present-but-unmatched GT frame; the matched-observation rule
  does not reset, so a change across an unmatched gap still counts. The
  matched-observation rule is used here because it does not require the
  loader to distinguish "present but unmatched" from "absent" between
  matched frames, which it does not guarantee in sparse-annotation
  regimes, and it produces a stable, policy-independent count that pairs
  cleanly with the conditional IDF1 reported under ``ignore``.
- ``IDF1``: ``2*IDTP / (2*IDTP + IDFP + IDFN)`` after a global
  bipartite assignment between GT track IDs and prediction track IDs
  that maximises ``IDTP`` (the total number of frames where the
  assigned (GT, prediction) track pair co-occurs with IoU >= threshold).
  Under ``ignore`` policy, ``IDFP`` counts only predictions belonging to
  prediction tracks that were assigned to some GT track in the global
  assignment; this makes IDF1 conditional in the same way as precision.
- ``MOTA``: ``1 - (FN + FP + IDS) / total_GT``. Only reported under
  ``count`` policy.

Public API
----------
``evaluate_mot(ground_truth, predictions, *, iou_threshold=0.5,
              unmatched_prediction_policy='ignore', class_filter=None,
              start_frame=None, end_frame=None) -> EvaluationResult``

``EvaluationResult.to_dict()`` renders the whole result as a JSON-ready
``dict``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .mot_loader import MOTAnnotation, MOTSequence


# --------------------------------------------------------------------------- #
# Constants and exceptions
# --------------------------------------------------------------------------- #

POLICY_IGNORE = "ignore"
POLICY_COUNT = "count"
VALID_POLICIES = frozenset({POLICY_IGNORE, POLICY_COUNT})

DEFAULT_IOU_THRESHOLD = 0.5

# Large value used to discourage invalid matches inside the Hungarian
# assignment. Any IoU contributes at most 1.0 to the total "gain", and the
# maximum number of pairs in a single frame is bounded by the number of
# annotations per frame, which in this dataset is well under 100. 1e6 is
# therefore far larger than any possible legitimate cost difference and
# guarantees that maximising the number of valid matches dominates any
# sub-optimisation of total IoU.
_BIG_COST = 1e6


class EvaluatorConfigError(ValueError):
    """Raised when ``evaluate_mot`` receives invalid configuration."""


# --------------------------------------------------------------------------- #
# Result structures
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class EvaluationConfig:
    """Snapshot of the configuration actually applied by an evaluation."""
    iou_threshold: float
    unmatched_prediction_policy: str
    class_filter: Optional[int]
    start_frame: Optional[int]
    end_frame: Optional[int]


@dataclass
class DetectionMetrics:
    """Frame-level detection metrics.

    Counts are always reported, even under ``ignore`` policy where FP is
    forced to 0 by the policy. ``precision`` and ``f1`` are ``None`` under
    ``ignore`` because unmatched predictions are not counted as false
    positives, so precision (and therefore F1) is not well-defined — the
    numeric value would be an artefact of the policy rather than a
    measurement. Under ``count`` both fields carry standard definitions.
    """
    true_positives: int
    false_negatives: int
    false_positives: int
    recall: Optional[float]
    precision: Optional[float]
    f1: Optional[float]
    mean_matched_iou: Optional[float]
    precision_is_conditional: bool
    f1_is_conditional: bool


@dataclass
class TrackingMetrics:
    """Identity-tracking metrics.

    ``id_switches`` is computed under the matched-observation rule (see
    module docstring). ``mota`` is only populated under
    ``unmatched_prediction_policy='count'``.
    """
    id_switches: int
    idtp: int
    idfp: int
    idfn: int
    idf1: Optional[float]
    mota: Optional[float]
    mota_is_standard: bool
    idf1_is_conditional: bool


@dataclass
class EvaluationResult:
    """Complete evaluation result.

    Consumed by downstream reporting modules via ``to_dict()``.
    """
    config: EvaluationConfig
    frame_range: Optional[Tuple[int, int]]
    evaluated_frames: int
    detection: DetectionMetrics
    tracking: TrackingMetrics
    gt_annotations_total: int
    gt_annotations_ignored: int
    gt_annotations_considered: int
    predictions_considered: int
    matched_pairs: int
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return a JSON-ready representation of this result."""
        return {
            "config": {
                "iou_threshold": self.config.iou_threshold,
                "unmatched_prediction_policy": (
                    self.config.unmatched_prediction_policy
                ),
                "class_filter": self.config.class_filter,
                "start_frame": self.config.start_frame,
                "end_frame": self.config.end_frame,
            },
            "frame_range": (
                list(self.frame_range) if self.frame_range else None
            ),
            "evaluated_frames": self.evaluated_frames,
            "detection": {
                "true_positives": self.detection.true_positives,
                "false_negatives": self.detection.false_negatives,
                "false_positives": self.detection.false_positives,
                "recall": self.detection.recall,
                "precision": self.detection.precision,
                "f1": self.detection.f1,
                "mean_matched_iou": self.detection.mean_matched_iou,
                "precision_is_conditional": (
                    self.detection.precision_is_conditional
                ),
                "f1_is_conditional": (
                    self.detection.f1_is_conditional
                ),
            },
            "tracking": {
                "id_switches": self.tracking.id_switches,
                "idtp": self.tracking.idtp,
                "idfp": self.tracking.idfp,
                "idfn": self.tracking.idfn,
                "idf1": self.tracking.idf1,
                "mota": self.tracking.mota,
                "mota_is_standard": self.tracking.mota_is_standard,
                "idf1_is_conditional": self.tracking.idf1_is_conditional,
            },
            "gt_annotations_total": self.gt_annotations_total,
            "gt_annotations_ignored": self.gt_annotations_ignored,
            "gt_annotations_considered": self.gt_annotations_considered,
            "predictions_considered": self.predictions_considered,
            "matched_pairs": self.matched_pairs,
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------- #
# IoU
# --------------------------------------------------------------------------- #

def _iou(a: MOTAnnotation, b: MOTAnnotation) -> float:
    """Compute IoU between two MOT annotations on ``(x, y, w, h)`` boxes.

    Degenerate (non-positive-area) or non-finite boxes contribute IoU 0.
    """
    if a.width <= 0.0 or a.height <= 0.0:
        return 0.0
    if b.width <= 0.0 or b.height <= 0.0:
        return 0.0
    if not (
        math.isfinite(a.x) and math.isfinite(a.y)
        and math.isfinite(a.width) and math.isfinite(a.height)
        and math.isfinite(b.x) and math.isfinite(b.y)
        and math.isfinite(b.width) and math.isfinite(b.height)
    ):
        return 0.0

    ax1, ay1 = a.x, a.y
    ax2, ay2 = a.x + a.width, a.y + a.height
    bx1, by1 = b.x, b.y
    bx2, by2 = b.x + b.width, b.y + b.height

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0

    intersection = iw * ih
    union = a.width * a.height + b.width * b.height - intersection
    if union <= 0.0 or not math.isfinite(union):
        return 0.0
    return intersection / union


# --------------------------------------------------------------------------- #
# Hungarian assignment (min-cost, square matrix)
# --------------------------------------------------------------------------- #

def _hungarian(cost: List[List[float]]) -> List[Tuple[int, int]]:
    """Optimal min-cost assignment for an arbitrary cost matrix.

    Returns a list of ``(row, col)`` pairs. If the matrix is rectangular,
    it is padded to a square matrix with a very large padding cost, so the
    returned pairs may reference padded rows or columns; callers must
    filter any pair whose row or column is out of the original bounds
    (and any pair whose underlying cost is at the padded threshold).

    Uses the classical potentials-based O(n^3) implementation of the
    Hungarian algorithm. Ties are resolved arbitrarily; the caller
    handles post-assignment validation.
    """
    n_rows = len(cost)
    if n_rows == 0:
        return []
    n_cols = len(cost[0])
    if n_cols == 0:
        return []

    # Pad to square.
    if n_rows != n_cols:
        size = max(n_rows, n_cols)
        padded = [[_BIG_COST] * size for _ in range(size)]
        for i in range(n_rows):
            for j in range(n_cols):
                padded[i][j] = cost[i][j]
        cost = padded
        n = size
    else:
        n = n_rows

    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignments = []
    for j in range(1, n + 1):
        if p[j] != 0:
            assignments.append((p[j] - 1, j - 1))
    return assignments


# --------------------------------------------------------------------------- #
# Configuration validation
# --------------------------------------------------------------------------- #

def _validate_config(
    ground_truth,
    predictions,
    iou_threshold,
    unmatched_prediction_policy,
    class_filter,
    start_frame,
    end_frame,
) -> None:
    if not isinstance(ground_truth, MOTSequence):
        raise EvaluatorConfigError(
            f"ground_truth must be a MOTSequence, "
            f"got {type(ground_truth).__name__}"
        )
    if not isinstance(predictions, MOTSequence):
        raise EvaluatorConfigError(
            f"predictions must be a MOTSequence, "
            f"got {type(predictions).__name__}"
        )

    if isinstance(iou_threshold, bool) or not isinstance(
        iou_threshold, (int, float)
    ):
        raise EvaluatorConfigError(
            f"iou_threshold must be a number, "
            f"got {type(iou_threshold).__name__}"
        )
    if not math.isfinite(float(iou_threshold)):
        raise EvaluatorConfigError(
            f"iou_threshold must be finite, got {iou_threshold!r}"
        )
    if not (0.0 < float(iou_threshold) <= 1.0):
        raise EvaluatorConfigError(
            f"iou_threshold must be in (0, 1], got {iou_threshold!r}"
        )

    if unmatched_prediction_policy not in VALID_POLICIES:
        raise EvaluatorConfigError(
            f"unmatched_prediction_policy must be one of "
            f"{sorted(VALID_POLICIES)}, got "
            f"{unmatched_prediction_policy!r}"
        )

    if class_filter is not None:
        if isinstance(class_filter, bool) or not isinstance(class_filter, int):
            raise EvaluatorConfigError(
                f"class_filter must be an int or None, "
                f"got {type(class_filter).__name__}"
            )
        if class_filter < 0:
            raise EvaluatorConfigError(
                f"class_filter must be non-negative, got {class_filter}"
            )

    for name, value in (
        ("start_frame", start_frame),
        ("end_frame", end_frame),
    ):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            raise EvaluatorConfigError(
                f"{name} must be an int or None, "
                f"got {type(value).__name__}"
            )
        if value < 1:
            raise EvaluatorConfigError(
                f"{name} must be >= 1 (1-based), got {value}"
            )

    if (
        start_frame is not None
        and end_frame is not None
        and end_frame < start_frame
    ):
        raise EvaluatorConfigError(
            f"end_frame ({end_frame}) must be >= start_frame "
            f"({start_frame})"
        )


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #

def _safe_div(
    num: Optional[float], den: Optional[float]
) -> Optional[float]:
    """Divide with ``None`` handling. Returns ``None`` if ``den`` is zero."""
    if num is None or den is None:
        return None
    if den == 0:
        return None
    result = num / den
    if not math.isfinite(result):
        return None
    return result


def _resolve_window(
    candidate_frames,
    gt_frame_count: Optional[int],
    start_frame: Optional[int],
    end_frame: Optional[int],
    warnings: List[str],
) -> Tuple[Optional[int], Optional[int]]:
    """Resolve the inclusive 1-based evaluation window.

    Priority for each bound (start, end):
      1. Explicit ``start_frame`` / ``end_frame`` argument.
      2. ``ground_truth.frame_count`` (start -> 1, end -> frame_count).
      3. Observed frames in ``candidate_frames`` (min / max). Emits a
         warning if this fallback is used, because it can undercount the
         true video length when some frames have neither annotations nor
         predictions.
    """
    window_start: Optional[int] = start_frame
    window_end: Optional[int] = end_frame

    if (
        (window_start is None or window_end is None)
        and gt_frame_count is not None
        and gt_frame_count > 0
    ):
        if window_start is None:
            window_start = 1
        if window_end is None:
            window_end = gt_frame_count

    used_fallback = False
    if window_start is None or window_end is None:
        if candidate_frames:
            if window_start is None:
                window_start = min(candidate_frames)
                used_fallback = True
            if window_end is None:
                window_end = max(candidate_frames)
                used_fallback = True

    if used_fallback:
        warnings.append(
            "Evaluation window was inferred from the union of frames "
            "that contain annotations or predictions. If some video "
            "frames contain neither, 'evaluated_frames' will undercount "
            "the true video length. Supply start_frame / end_frame, or "
            "populate ground_truth.frame_count, to obtain an exhaustive "
            "window."
        )

    return window_start, window_end


# --------------------------------------------------------------------------- #
# Main evaluation entry point
# --------------------------------------------------------------------------- #

def evaluate_mot(
    ground_truth: MOTSequence,
    predictions: MOTSequence,
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    unmatched_prediction_policy: str = POLICY_IGNORE,
    class_filter: Optional[int] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
) -> EvaluationResult:
    """Evaluate predictions against ground truth.

    Parameters
    ----------
    ground_truth : MOTSequence
        Ground-truth sequence, typically loaded with
        :func:`backend.evaluation.mot_loader.load_mot_from_zip`. If
        ``ground_truth.frame_count`` is set, it is used to establish the
        evaluation window when no explicit range is requested.
    predictions : MOTSequence
        Predicted sequence, converted to a ``MOTSequence`` by the caller.
        Both sequences should have ``not_ignored = True`` set on
        predictions (the loader sets this by default); the evaluator does
        not re-check that flag on predictions.
    iou_threshold : float, default 0.5
        Minimum IoU for a valid match. Must be in ``(0, 1]``.
    unmatched_prediction_policy : {'ignore', 'count'}, default 'ignore'
        - ``'ignore'``: unmatched predictions are excluded from FP and
          from IDFP. Precision and F1 are reported as ``None`` because
          they cannot be computed without counting unmatched
          predictions as false positives. IDF1 is reported but marked
          conditional.
        - ``'count'``: unmatched predictions are counted as FPs and as
          IDFP. Standard exhaustive-scene precision, F1, IDF1, and MOTA
          are reported.
    class_filter : int or None, default None
        If provided, only annotations with this class ID (on both sides)
        are considered.
    start_frame, end_frame : int or None, default None
        Inclusive 1-based frame window. Resolution priority:

        1. If supplied, the supplied value is used.
        2. Else, ``ground_truth.frame_count`` is used (``start_frame``
           resolves to ``1``, ``end_frame`` to ``frame_count``).
        3. Else, the union of observed frames is used (min / max) with a
           warning — this can undercount the true video length.

        ``evaluated_frames`` is always the full inclusive interval
        ``[window_start, window_end]``, including frames that have
        neither annotations nor predictions.

    Returns
    -------
    EvaluationResult

    Raises
    ------
    EvaluatorConfigError
        If any input or configuration value is invalid.

    Notes
    -----
    Matching is per-frame and optimal (Hungarian algorithm). The
    implementation first maximises the number of valid matches and, among
    equally-many-matched assignments, maximises total matched IoU. This is
    enforced by assigning a very large cost to any below-threshold pair
    inside the cost matrix. Post-assignment filtering removes any
    below-threshold pairs that survive Hungarian's padding.

    Under ``ignore`` policy, ``precision`` and ``f1`` are ``None``, and
    ``precision_is_conditional`` / ``f1_is_conditional`` are ``True`` to
    signal that the metric is unavailable due to the policy, not due to
    a degenerate data case. ``recall`` is still reported because
    unmatched ground-truth annotations count as FN under both policies.
    """
    _validate_config(
        ground_truth=ground_truth,
        predictions=predictions,
        iou_threshold=iou_threshold,
        unmatched_prediction_policy=unmatched_prediction_policy,
        class_filter=class_filter,
        start_frame=start_frame,
        end_frame=end_frame,
    )

    iou_threshold = float(iou_threshold)
    policy = str(unmatched_prediction_policy)

    warnings: List[str] = []

    if policy == POLICY_IGNORE:
        warnings.append(
            "unmatched_prediction_policy='ignore': unmatched predictions "
            "are not counted as false positives because the ground truth "
            "covers only prominent, close-range people. Precision and F1 "
            "are therefore not reported. IDF1 is reported conditionally. "
            "MOTA is not reported."
        )

    # ---- 1. Apply class filter ------------------------------------------ #
    gt_all: List[MOTAnnotation] = [
        a for a in ground_truth.annotations
        if (class_filter is None or a.class_id == class_filter)
    ]
    pred_all: List[MOTAnnotation] = [
        a for a in predictions.annotations
        if (class_filter is None or a.class_id == class_filter)
    ]

    if class_filter is not None:
        if not gt_all:
            warnings.append(
                f"No ground-truth annotations with class_id={class_filter}."
            )
        if not pred_all:
            warnings.append(
                f"No predictions with class_id={class_filter}."
            )

    # ---- 2. Resolve evaluation window ---------------------------------- #
    candidate_frames = (
        {a.frame for a in gt_all} | {a.frame for a in pred_all}
    )

    window_start, window_end = _resolve_window(
        candidate_frames=candidate_frames,
        gt_frame_count=ground_truth.frame_count,
        start_frame=start_frame,
        end_frame=end_frame,
        warnings=warnings,
    )

    if window_start is None or window_end is None:
        warnings.append(
            "No evaluation window could be established: start_frame / "
            "end_frame were not supplied, ground_truth.frame_count is "
            "unknown, and neither sequence contains annotations or "
            "predictions. Returning empty metrics."
        )
        return _empty_result(
            iou_threshold=iou_threshold,
            policy=policy,
            class_filter=class_filter,
            start_frame=start_frame,
            end_frame=end_frame,
            warnings=warnings,
        )

    if window_start > window_end:
        warnings.append(
            f"Resolved evaluation window is empty: "
            f"[{window_start}, {window_end}]. Returning empty metrics."
        )
        return _empty_result(
            iou_threshold=iou_threshold,
            policy=policy,
            class_filter=class_filter,
            start_frame=start_frame,
            end_frame=end_frame,
            warnings=warnings,
        )

    frame_range = (window_start, window_end)
    evaluated_frames = window_end - window_start + 1

    # ---- 3. Filter by window, then split GT ---------------------------- #
    gt_all = [
        a for a in gt_all if window_start <= a.frame <= window_end
    ]
    pred_all = [
        a for a in pred_all if window_start <= a.frame <= window_end
    ]

    gt_considered = [a for a in gt_all if a.not_ignored]
    gt_ignored = [a for a in gt_all if not a.not_ignored]

    gt_by_frame: Dict[int, List[MOTAnnotation]] = defaultdict(list)
    for a in gt_considered:
        gt_by_frame[a.frame].append(a)

    pred_by_frame: Dict[int, List[MOTAnnotation]] = defaultdict(list)
    for a in pred_all:
        pred_by_frame[a.frame].append(a)

    # ---- 4. Per-frame matching over the full window -------------------- #
    total_tp = 0
    total_fn = 0
    total_fp = 0
    total_matched_iou = 0.0

    # For IDF1: (gt_tid, pred_tid) -> co-occurrence count.
    per_track_matches: Dict[int, Dict[int, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    # For ID switches: gt_tid -> list of (frame, pred_tid) pairs at which
    # the GT track was matched. Ordered by insertion, which follows the
    # ascending frame loop below.
    per_gt_track_matched_preds: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    # Iterate the full inclusive window. Frames with neither GT nor
    # predictions contribute nothing to any total but do count towards
    # evaluated_frames (already set above).
    for frame in range(window_start, window_end + 1):
        gt_anns = gt_by_frame.get(frame, [])
        pred_anns = pred_by_frame.get(frame, [])
        n_gt = len(gt_anns)
        n_pred = len(pred_anns)

        if n_gt == 0 and n_pred == 0:
            continue

        if n_gt == 0:
            if policy == POLICY_COUNT:
                total_fp += n_pred
            continue

        if n_pred == 0:
            total_fn += n_gt
            continue

        # IoU matrix.
        iou_matrix: List[List[float]] = [
            [_iou(gt_anns[i], pred_anns[j]) for j in range(n_pred)]
            for i in range(n_gt)
        ]

        # Cost matrix: -IoU for valid pairs, _BIG_COST otherwise.
        cost: List[List[float]] = []
        for i in range(n_gt):
            row: List[float] = []
            for j in range(n_pred):
                iou = iou_matrix[i][j]
                row.append(-iou if iou >= iou_threshold else _BIG_COST)
            cost.append(row)

        assignment = _hungarian(cost)

        frame_matches: List[Tuple[int, int, float]] = []
        for i, j in assignment:
            if i >= n_gt or j >= n_pred:
                continue  # padded pair
            iou = iou_matrix[i][j]
            if iou < iou_threshold:
                continue
            frame_matches.append((i, j, iou))

        matched_gt_count = len(frame_matches)
        total_tp += matched_gt_count
        total_fn += (n_gt - matched_gt_count)
        if policy == POLICY_COUNT:
            total_fp += (n_pred - matched_gt_count)

        for i, j, iou in frame_matches:
            total_matched_iou += iou
            gt_tid = gt_anns[i].track_id
            pred_tid = pred_anns[j].track_id
            per_track_matches[gt_tid][pred_tid] += 1
            per_gt_track_matched_preds[gt_tid].append((frame, pred_tid))

    # ---- 5. Detection metrics ------------------------------------------ #
    total_gt = len(gt_considered)
    total_pred = len(pred_all)

    recall = _safe_div(total_tp, total_gt)

    if policy == POLICY_IGNORE:
        # Precision and F1 are undefined: FP is not counted, so TP/(TP+FP)
        # has no meaningful value. Report None and flag the fields as
        # policy-conditional so downstream consumers know the omission is
        # deliberate, not a degenerate-data case.
        precision: Optional[float] = None
        f1: Optional[float] = None
        warnings.append(
            "Precision and F1 are None under "
            "unmatched_prediction_policy='ignore'. Unmatched predictions "
            "are excluded from FP by policy, so precision cannot be "
            "computed and F1 (which depends on precision) is likewise "
            "undefined. Recall remains valid because unmatched GT "
            "annotations still count as FN. Use policy='count' for "
            "standard precision / F1."
        )
    else:
        precision = _safe_div(total_tp, total_tp + total_fp)
        if precision is not None and recall is not None:
            f1 = _safe_div(2.0 * precision * recall, precision + recall)
        else:
            f1 = None

    precision_conditional = (policy == POLICY_IGNORE)
    f1_conditional = (policy == POLICY_IGNORE)

    mean_matched_iou = (
        total_matched_iou / total_tp if total_tp > 0 else None
    )

    if total_gt == 0:
        warnings.append(
            "No non-ignored ground-truth annotations in the evaluated "
            "window; recall and F1 are undefined."
        )
    if total_pred == 0:
        warnings.append(
            "No predictions in the evaluated window; precision, F1 and "
            "IDF1 are undefined."
        )
    if total_tp == 0 and total_gt > 0 and total_pred > 0:
        warnings.append(
            f"No valid matches at IoU >= {iou_threshold:.3f}; recall, "
            f"precision, F1 and mean_matched_iou are 0 or undefined."
        )

    # ---- 6. ID switches (matched-observation rule) --------------------- #
    # See module docstring for the exact rule. In short: for each GT
    # track, iterate its matched observations in ascending frame order
    # and count transitions where the matched prediction track ID
    # changes. Unmatched frames between two matched observations do not
    # reset the comparison; a change across such a gap still counts.
    id_switches = 0
    for _gt_tid, matched_list in per_gt_track_matched_preds.items():
        if len(matched_list) < 2:
            continue
        matched_sorted = sorted(matched_list, key=lambda x: x[0])
        prev_pred_id = matched_sorted[0][1]
        for _, pred_id in matched_sorted[1:]:
            if pred_id != prev_pred_id:
                id_switches += 1
            prev_pred_id = pred_id

    # ---- 7. IDF1 ------------------------------------------------------- #
    gt_track_ids = sorted({a.track_id for a in gt_considered})
    pred_track_ids = sorted({a.track_id for a in pred_all})

    if gt_track_ids and pred_track_ids:
        n_g = len(gt_track_ids)
        n_p = len(pred_track_ids)
        co_matrix = [
            [
                per_track_matches.get(g_tid, {}).get(p_tid, 0)
                for p_tid in pred_track_ids
            ]
            for g_tid in gt_track_ids
        ]

        id_cost = [[-float(v) for v in row] for row in co_matrix]
        id_assignment = _hungarian(id_cost)

        idtp = 0
        assigned_pred_track_ids = set()
        for gi, pi in id_assignment:
            if gi >= n_g or pi >= n_p:
                continue
            co = co_matrix[gi][pi]
            if co <= 0:
                continue
            idtp += co
            assigned_pred_track_ids.add(pred_track_ids[pi])

        idfn = total_gt - idtp

        if policy == POLICY_IGNORE:
            assigned_pred_dets = sum(
                1 for a in pred_all if a.track_id in assigned_pred_track_ids
            )
            idfp = assigned_pred_dets - idtp
            idf1_is_conditional = True
        else:
            idfp = total_pred - idtp
            idf1_is_conditional = False

        idf1_denom = 2 * idtp + idfp + idfn
        idf1 = (
            (2.0 * idtp) / idf1_denom if idf1_denom > 0 else None
        )
    else:
        idtp = 0
        idfn = total_gt
        idfp = total_pred if policy == POLICY_COUNT else 0
        idf1 = None
        idf1_is_conditional = (policy == POLICY_IGNORE)
        if not gt_track_ids:
            warnings.append("No GT tracks; IDF1 is undefined.")
        elif not pred_track_ids:
            warnings.append("No prediction tracks; IDF1 is undefined.")

    # ---- 8. MOTA ------------------------------------------------------- #
    if policy == POLICY_COUNT:
        if total_gt > 0:
            mota = (
                1.0 - (total_fn + total_fp + id_switches) / total_gt
            )
            if not math.isfinite(mota):
                mota = None
            mota_is_standard = True
        else:
            mota = None
            mota_is_standard = True
            warnings.append(
                "MOTA is undefined because there are no non-ignored GT "
                "annotations in the evaluated window."
            )
    else:
        mota = None
        mota_is_standard = False
        warnings.append(
            "MOTA is not reported under unmatched_prediction_policy="
            "'ignore': its FP term cannot be computed without counting "
            "unmatched predictions. Use policy='count' for standard MOTA."
        )

    # ---- 9. Assemble result -------------------------------------------- #
    return EvaluationResult(
        config=EvaluationConfig(
            iou_threshold=iou_threshold,
            unmatched_prediction_policy=policy,
            class_filter=class_filter,
            start_frame=start_frame,
            end_frame=end_frame,
        ),
        frame_range=frame_range,
        evaluated_frames=evaluated_frames,
        detection=DetectionMetrics(
            true_positives=total_tp,
            false_negatives=total_fn,
            false_positives=total_fp,
            recall=recall,
            precision=precision,
            f1=f1,
            mean_matched_iou=mean_matched_iou,
            precision_is_conditional=precision_conditional,
            f1_is_conditional=f1_conditional,
        ),
        tracking=TrackingMetrics(
            id_switches=id_switches,
            idtp=idtp,
            idfp=idfp,
            idfn=idfn,
            idf1=idf1,
            mota=mota,
            mota_is_standard=mota_is_standard,
            idf1_is_conditional=idf1_is_conditional,
        ),
        gt_annotations_total=len(gt_all),
        gt_annotations_ignored=len(gt_ignored),
        gt_annotations_considered=len(gt_considered),
        predictions_considered=len(pred_all),
        matched_pairs=total_tp,
        warnings=warnings,
    )


def _empty_result(
    iou_threshold: float,
    policy: str,
    class_filter: Optional[int],
    start_frame: Optional[int],
    end_frame: Optional[int],
    warnings: List[str],
) -> EvaluationResult:
    """Result structure for the case where no evaluation window exists."""
    return EvaluationResult(
        config=EvaluationConfig(
            iou_threshold=iou_threshold,
            unmatched_prediction_policy=policy,
            class_filter=class_filter,
            start_frame=start_frame,
            end_frame=end_frame,
        ),
        frame_range=None,
        evaluated_frames=0,
        detection=DetectionMetrics(
            true_positives=0,
            false_negatives=0,
            false_positives=0,
            recall=None,
            precision=None,
            f1=None,
            mean_matched_iou=None,
            precision_is_conditional=(policy == POLICY_IGNORE),
            f1_is_conditional=(policy == POLICY_IGNORE),
        ),
        tracking=TrackingMetrics(
            id_switches=0,
            idtp=0,
            idfp=0,
            idfn=0,
            idf1=None,
            mota=None,
            mota_is_standard=False,
            idf1_is_conditional=(policy == POLICY_IGNORE),
        ),
        gt_annotations_total=0,
        gt_annotations_ignored=0,
        gt_annotations_considered=0,
        predictions_considered=0,
        matched_pairs=0,
        warnings=warnings,
    )