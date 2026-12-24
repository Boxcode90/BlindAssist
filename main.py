import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np

from input.video_source import VideoSource
from detection.detector import ObjectDetector
from detection.tracker import ByteTrackTracker
from motion.camera_motion import CameraMotionEstimator
from motion.object_motion import ObjectMotionEstimator
from motion.motion_filter import TemporalMotionFilter
from motion.object_optical_flow import ObjectOpticalFlowEstimator
from motion.motion_fusion import MotionFusionAnalyzer
from motion.motion_classifier import (
    MotionClassifier,
    MotionClassification,
    MOTION_LABEL_MOVING,
    MOTION_LABEL_STATIC,
    MOTION_LABEL_UNCERTAIN,
)
from motion.ground_motion import (
    GroundMotionEstimator,
    ReferenceRegionConfig,
)
from motion.pose_estimator import (
    PoseEstimator,
    PoseAssociation,
    PoseGroundContactEstimator,
    PoseTrackManager,
)
from motion.pedestrian_motion import (
    PedestrianMotionEstimator,
    MOVEMENT_STATE_MOVING,
    MOVEMENT_STATE_STATIONARY,
    MOVEMENT_STATE_UNCERTAIN,
)
from ppl_test import (
    GaitTrack,
    LABEL_MOVING as GAIT_LABEL_MOVING,
    LABEL_NOT_MOVING as GAIT_LABEL_NOT_MOVING,
    LABEL_UNCERTAIN as GAIT_LABEL_UNCERTAIN,
)

from imu.advio22_config import (
    build_advio22_config,
    ADVIO_22_T_CAM_IMU,
)
from imu.imu_pipeline import ImuPipeline

from evaluation.config import MOT_PERSON_CLASS_ID

from risks.risk_assessor import (
    RiskAssessor,
    RiskAssessment,
    RISK_LOW,
    RISK_MEDIUM,
    RISK_HIGH,
    RISK_UNCERTAIN,
)

from voice.voice_alert_manager import create_voice_manager

VIDEO_DIR = (
    r"C:\CourseWork\4th Year\Sem 8\Project work\BlindAssistv2"
    r"\datasets\ADVIO\advio-22\trimmed_segment\iphone"
)
MODEL_PATH = "models/yolo26n.pt"
POSE_MODEL_PATH = "models/yolo26n-pose.pt"
LOG_ROOT = "data/logs"

# [VOICE] Voice-alert output mode. "pc" = local pyttsx3 offline TTS.
# "mobile" = reserved for future Android native TTS; silent if the
# mobile backend is not implemented.
VOICE_OUTPUT_MODE = "pc"

ADVIO22_DATASET_ROOT = Path(
    r"C:\CourseWork\4th Year\Sem 8\Project work\BlindAssistv2"
    r"\datasets\ADVIO\advio-22\trimmed_segment"
)

ADVIO22_VIDEO_STEM_ALLOWLIST = frozenset({
    "advio-22",
    "advio_22",
    "advio22",
})

ADVIO22_CAMERA_INTRINSICS_K = (
    (1081.1, 0.0, 359.59),
    (0.0, 1082.1, 640.79),
    (0.0, 0.0, 1.0),
)

PRINT_EVERY_N_FRAMES = 30
WINDOW_NAME = "BlindAssist - YOLO26n"
DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 800
SHOW_REASON_IN_LABEL = True

MOTION_LABEL_COLORS = {
    MOTION_LABEL_MOVING:    (0, 220, 0),
    MOTION_LABEL_STATIC:    (0, 0, 220),
    MOTION_LABEL_UNCERTAIN: (0, 165, 255),
}

# [RISK] Bounding-box outline colours driven by the risk assessor's
# risk_level. Required mapping: LOW=green, MEDIUM=yellow, HIGH=red,
# UNCERTAIN=grey. Missing assessment is handled separately so missing
# data is never silently rendered as LOW.
RISK_BOX_COLORS_BGR = {
    RISK_LOW:       (0, 220, 0),      # green
    RISK_MEDIUM:    (0, 255, 255),    # yellow (BGR)
    RISK_HIGH:      (0, 0, 220),      # red
    RISK_UNCERTAIN: (128, 128, 128),  # grey
}
RISK_BOX_NO_ASSESSMENT_COLOR = (96, 96, 96)

RISK_BOX_THICKNESS = 3

# [DASHBOARD] Left-hand video + right-hand panel. Panel width fits all
# section labels and 2-column value tables. Panel height is adaptive:
# `_build_dashboard_panel` derives per-row spacing and font scales from
# the actual display frame height so that all sections remain visible
# across common aspect ratios (16:9, 4:3, 9:16, 21:9, 32:9).
DASHBOARD_WIDTH = 420
DASHBOARD_BG_COLOR = (0, 0, 0)
DASHBOARD_FG_COLOR = (220, 220, 220)
DASHBOARD_TITLE_COLOR = (255, 255, 255)
DASHBOARD_SEPARATOR_COLOR = (80, 80, 80)
DASHBOARD_HIGH_COLOR = (0, 0, 220)
DASHBOARD_ACCENT_COLOR = (0, 220, 255)

STATIC_THRESHOLD = 0.8
MOVING_THRESHOLD = 2.0

POSE_CROP_INFERENCE = True
POSE_CROP_PADDING_PX = 10
POSE_CROP_MIN_WIDTH = 24
POSE_CROP_MIN_HEIGHT = 48
POSE_CROP_BATCH_SIZE = 8
POSE_CROP_SELECTION_MIN_IOU = 0.3
POSE_CROP_VALIDATION_MIN_CONTAINMENT = 0.5
POSE_CROP_VALIDATION_MIN_IOU = 0.1
POSE_INFERENCE_IMGSZ = 640

POSE_INFERENCE_INTERVAL = 2

GAIT_FALLBACK_FRAMES = 25
GAIT_TRACK_MAX_MISSING_SECONDS = 3.0

_PED_TO_MOTION_LABEL = {
    MOVEMENT_STATE_MOVING:     MOTION_LABEL_MOVING,
    MOVEMENT_STATE_STATIONARY: MOTION_LABEL_STATIC,
    MOVEMENT_STATE_UNCERTAIN:  MOTION_LABEL_UNCERTAIN,
}

_GAIT_VALID_LABELS = frozenset({
    GAIT_LABEL_MOVING,
    GAIT_LABEL_NOT_MOVING,
    GAIT_LABEL_UNCERTAIN,
})


GROUND_REFERENCE_REGIONS = [
    ReferenceRegionConfig(
        name="road",
        polygon_norm=[
            (0.05, 0.55), (0.95, 0.55), (0.95, 0.98), (0.05, 0.98),
        ],
        applies_to_ground_contact=True,
    ),
]

GROUND_MOTION_FIELDS = [
    "frame_index", "timestamp", "track_id", "class_name",
    "ground_contact", "selected_reference", "reference_valid",
    "reference_reason", "reference_inlier_count", "reference_inlier_ratio",
    "reference_reprojection_error", "reference_spatial_coverage",
    "residual_dx", "residual_dy", "residual_magnitude", "bbox_diagonal",
    "normalized_residual", "bbox_width_change", "bbox_height_change",
    "history_length", "valid_observations_in_history",
    "mean_normalized_residual", "motion_label", "confidence", "reason",
    "classification_diagnostic", "last_frame_gap", "scene_cut_detected",
    "reset_reason",
]

GROUND_REFERENCE_DIAGNOSTIC_FIELDS = [
    "frame_index", "timestamp", "reference_name", "valid", "reason",
    "tracked_count", "inlier_count", "inlier_ratio", "reprojection_error",
    "spatial_coverage",
]

PEDESTRIAN_MOTION_FIELDS = [
    "frame_index", "timestamp", "track_id", "source",
    "footpoint_x", "footpoint_y",
    "raw_dx", "raw_dy",
    "compensated_dx", "compensated_dy",
    "displacement_magnitude",
    "velocity_px_per_second",
    "movement_state",
    "measurement_valid",
    "camera_compensation_valid",
    "confidence",
    "reason",
]

POSE_DIAGNOSTIC_FIELDS = [
    "frame_index", "timestamp", "track_id",
    "pose_detection_count", "person_track_count",
    "association_status",
    "association_iou", "best_candidate_iou",
    "ambiguity_rejected",
    "left_ankle_conf", "right_ankle_conf",
    "left_ankle_valid", "right_ankle_valid",
    "left_ankle_reason", "right_ankle_reason",
    "ground_contact_source", "fallback_note",
    "alternative_ious",
    "crop_status", "crop_rejection_reason",
    "crop_width", "crop_height",
    "crop_detection_count", "crop_multi_resolved",
    "crop_selection_iou", "crop_inference_failed",
    "crop_validation_reason",
    "crop_containment",
    "crop_validation_iou",
]

GAIT_MOTION_FIELDS = [
    "frame_index", "timestamp", "track_id", "bbox_height",
    "anchor_x", "anchor_y", "anchor_velocity",
    "gait_classification", "gait_classification_reason",
    "previous_state", "transition_reason",
    "gait_confidence",
    "static_anchor_evaluation", "static_pose_evaluation",
    "static_evidence_score",
    "anchor_median_velocity", "anchor_p90_velocity",
    "anchor_mad_velocity", "anchor_net_displacement",
    "anchor_valid_samples", "anchor_valid_fraction",
    "static_evaluation",
    "static_median_velocity", "static_p90_velocity",
    "static_low_fraction", "static_sample_count", "static_valid_fraction",
    "alternation_score", "vertical_motion_score", "periodicity_score",
    "movement_support_count", "ankle_displacement",
    "contrary_count", "static_confirmation_count", "moving_persistence_count",
    "gait_uncertain_streak", "fallback_activated",
    "final_classification_label", "final_classification_source",
]

PERFORMANCE_FIELDS = [
    "frame_index", "timestamp", "pose_status",
    "yolo_s", "track_s", "camera_s", "motion_s", "flow_s",
    "ground_s", "pose_s", "gait_s", "csv_s", "display_s",
    "total_s", "effective_fps", "unaccounted_s",
]

RISK_ASSESSMENT_FIELDS = [
    "frame_index", "timestamp", "track_id",
    "risk_level", "risk_score", "risk_reason", "confidence",
    "bbox_valid", "ground_motion_valid",
    "pedestrian_motion_valid", "motion_classification_valid",
    "bbox_diag_px", "bbox_diag_norm",
    "bbox_growth_w", "bbox_growth_h",
    "footpoint_x_norm", "footpoint_y_norm",
    "approach_score", "proximity_score",
    "pedestrian_motion_score", "ground_motion_score",
    "active_feature_count", "time_in_level_frames",
    "reason_codes", "class_name", "source_motion_label",
]

REJECTION_FIELDS = [
    "frame_index", "timestamp", "track_id", "class_name",
    "reason", "reason_category", "result_produced",
    "previous_bbox_status", "previous_bbox", "roi_source_bbox",
    "bbox_width", "bbox_height", "roi_width", "roi_height",
    "error_message",
]

OUTCOME_FIELDS = [
    "frame_index", "timestamp", "track_id", "class_name",
    "outcome", "reason", "roi_alignment",
    "previous_bbox_status", "previous_bbox",
    "flow_pixel_count", "compensated_flow_pixel_count",
    "compensation_valid", "error_message",
]

FLOW_OUTCOMES = (
    "flow_failed",
    "flow_succeeded_compensation_failed",
    "flow_succeeded_compensation_valid",
)


def _of_serialize_bbox(bbox):
    if bbox is None:
        return ""
    try:
        return ";".join(f"{float(v):.4f}" for v in bbox)
    except (TypeError, ValueError):
        return str(bbox)


def _of_serialize_optional_float(v):
    if v is None:
        return ""
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)


def _of_serialize_optional_int(v):
    if v is None:
        return ""
    try:
        return str(int(v))
    except (TypeError, ValueError):
        return str(v)


def _of_serialize_optional_bool(v):
    if v is None:
        return ""
    return "1" if v else "0"


def _pd_fmt_float(v):
    if v is None:
        return ""
    try:
        return f"{float(v):.6f}"
    except (TypeError, ValueError):
        return ""


def _pd_fmt_int(v):
    if v is None:
        return ""
    try:
        return str(int(v))
    except (TypeError, ValueError):
        return ""


def _pd_fmt_bool(v):
    if v is None:
        return ""
    return "1" if v else "0"


def _pd_fmt_ious_list(ious):
    if not ious:
        return ""
    try:
        return ";".join(f"{float(v):.6f}" for v in ious)
    except (TypeError, ValueError):
        return ""


def _gait_record_to_row(rec, extra):
    def _f(v):
        if v is None:
            return ""
        try:
            return format(float(v), ".6f")
        except (TypeError, ValueError):
            return ""

    def _i(v):
        if v is None:
            return 0
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0

    return [
        _i(rec.get("frame_index")),
        _f(rec.get("timestamp")),
        _i(rec.get("track_id")),
        _f(rec.get("bbox_height")),
        _f(rec.get("anchor_x")),
        _f(rec.get("anchor_y")),
        _f(rec.get("anchor_vel")),
        rec.get("classification", GAIT_LABEL_UNCERTAIN),
        rec.get("classification_reason", "") or "",
        rec.get("previous_state", GAIT_LABEL_UNCERTAIN),
        rec.get("transition_reason", "") or "",
        _f(rec.get("gait_confidence")),
        rec.get("static_anchor_evaluation", "") or "",
        rec.get("static_pose_evaluation", "") or "",
        _f(rec.get("static_evidence_score")),
        _f(rec.get("anchor_median_velocity")),
        _f(rec.get("anchor_p90_velocity")),
        _f(rec.get("anchor_mad_velocity")),
        _f(rec.get("anchor_net_displacement")),
        _i(rec.get("anchor_valid_samples")),
        _f(rec.get("anchor_valid_fraction")),
        rec.get("static_evaluation", "") or "",
        _f(rec.get("static_median_velocity")),
        _f(rec.get("static_p90_velocity")),
        _f(rec.get("static_low_fraction")),
        _i(rec.get("static_sample_count")),
        _f(rec.get("static_valid_fraction")),
        _f(rec.get("alternation_score")),
        _f(rec.get("vertical_motion_score")),
        _f(rec.get("periodicity_score")),
        _i(rec.get("movement_support_count")),
        _f(rec.get("ankle_displacement")),
        _i(rec.get("contrary_count")),
        _i(rec.get("static_confirmation_count")),
        _i(rec.get("moving_persistence_count")),
        _i(extra.get("gait_uncertain_streak")),
        _i(extra.get("fallback_activated")),
        extra.get("final_classification_label", MOTION_LABEL_UNCERTAIN),
        extra.get("final_classification_source", "gait_unknown"),
    ]


def _validate_outcomes(tracked_objects, outcomes, frame_index):
    issues = []
    expected_tids = {obj.track_id for obj in tracked_objects}
    flow_records = [r for r in outcomes if r["outcome"] in FLOW_OUTCOMES]
    first_records = [
        r for r in outcomes
        if r["outcome"] == "first_frame_no_previous_image"
    ]
    if frame_index == 0:
        if flow_records:
            issues.append(
                f"frame 0: unexpected flow_* outcomes ({len(flow_records)})"
            )
        seen = {}
        for r in first_records:
            seen[r["track_id"]] = seen.get(r["track_id"], 0) + 1
        for tid, count in seen.items():
            if count > 1:
                issues.append(
                    f"frame 0: duplicate first_frame outcome for "
                    f"track {tid} ({count})"
                )
        for tid in expected_tids:
            if tid not in seen:
                issues.append(
                    f"frame 0: missing first_frame outcome for track {tid}"
                )
        for tid in seen:
            if tid not in expected_tids:
                issues.append(
                    f"frame 0: unexpected track {tid} in outcomes"
                )
    else:
        if first_records:
            issues.append(
                f"frame {frame_index}: unexpected first_frame outcomes "
                f"({len(first_records)})"
            )
        seen = {}
        for r in flow_records:
            seen[r["track_id"]] = seen.get(r["track_id"], 0) + 1
        for tid, count in seen.items():
            if count > 1:
                issues.append(
                    f"frame {frame_index}: duplicate flow_* outcome "
                    f"for track {tid} ({count})"
                )
        for tid in expected_tids:
            if tid not in seen:
                issues.append(
                    f"frame {frame_index}: missing flow_* outcome "
                    f"for track {tid}"
                )
        for tid in seen:
            if tid not in expected_tids:
                issues.append(
                    f"frame {frame_index}: flow_* outcome for "
                    f"unexpected track {tid}"
                )
    return issues


def resize_for_display(frame, max_width=DISPLAY_MAX_WIDTH,
                       max_height=DISPLAY_MAX_HEIGHT):
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return frame
    scale = min(max_width / w, max_height / h, 1.0)
    if scale >= 1.0:
        return frame
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def draw_motion_legend(frame):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    thickness = 1
    pad = 8
    line_h = 18
    swatch = 12
    top = 50
    left = 10
    title = "Motion labels (Gait primary, OpticalFlow fallback)"
    subtitle = "Person: GaitTrack; fallback after 25 UNCERTAIN frames"
    entries = [
        (MOTION_LABEL_MOVING, "compensated flow >= dynamic threshold"),
        (MOTION_LABEL_STATIC, "compensated flow below deadband"),
        (MOTION_LABEL_UNCERTAIN, "invalid camera / missing data / deadband"),
    ]
    (tw_title, th_title), _ = cv2.getTextSize(title, font, scale, thickness)
    (tw_sub, _), _ = cv2.getTextSize(subtitle, font, scale, thickness)
    max_w = max(tw_title, tw_sub)
    for label, desc in entries:
        text = f"{label}   {desc}"
        (w, _), _ = cv2.getTextSize(text, font, scale, thickness)
        max_w = max(max_w, w + swatch + 8)
    panel_w = max_w + 2 * pad
    panel_h = th_title + 2 * pad + line_h + len(entries) * line_h + pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (left, top), (left + panel_w, top + panel_h),
                  (35, 35, 35), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, dst=frame)
    cv2.rectangle(frame, (left, top), (left + panel_w, top + panel_h),
                  (120, 120, 120), 1)
    y = top + pad + th_title
    cv2.putText(frame, title, (left + pad, y),
                font, scale, (220, 220, 220), thickness, cv2.LINE_AA)
    y += line_h
    cv2.putText(frame, subtitle, (left + pad, y),
                font, scale, (200, 200, 200), thickness, cv2.LINE_AA)
    y += line_h
    for label, desc in entries:
        color = MOTION_LABEL_COLORS.get(label, (255, 255, 255))
        cv2.rectangle(frame, (left + pad, y - swatch + 2),
                      (left + pad + swatch, y), color, -1)
        cv2.putText(frame, f"{label}   {desc}",
                    (left + pad + swatch + 6, y),
                    font, scale, color, thickness, cv2.LINE_AA)
        y += line_h


# --------------------------------------------------------------------------- #
# [DASHBOARD] Monitoring panel renderer
# --------------------------------------------------------------------------- #

def _build_dashboard_panel(
    height: int, width: int, metrics: dict,
) -> np.ndarray:
    """Build a black monitoring dashboard panel with four sections:

    PERFORMANCE
        Frames Processed, Avg Latency (ms), Last Frame FPS

    TRACKING
        Active Tracked Objects, Active Pedestrians, Unique Track IDs

    MOVEMENT (two-column ACTIVE / EVER table)
        MOVING, NOT MOVING, UNKNOWN — active counts (left) and
        cumulative unique track IDs (right)

    RISK ASSESSMENT (two-column ACTIVE / UNIQUE table)
        LOW, MEDIUM, HIGH, UNCERTAIN — active and cumulative
        Currently Assessed, Unique Ever Assessed

    Notes
    -----
    * Movement active/ever counts reflect the FINAL post-gait
      `motion_classifications`.
    * Risk active/unique counts reflect `risk_assessments` from
      `RiskAssessor`. Missing assessments are NOT counted as UNCERTAIN.
    * `Unique Ever Assessed` uses the `all_assessed_track_ids` set, not
      the sum of the four per-level sets (a track can move between risk
      levels during the video, so the four sets may overlap).
    * "Last Frame FPS" is `1.0 / last_frame_processing_time` — the
      instantaneous rate of the most recently *completed* frame. It is
      one frame behind the render because the dashboard is drawn before
      the current frame's `frame_processing_time` is recorded. The value
      is accurate; the label reflects that.
    * Colour coding: LOW=green, MEDIUM=yellow, HIGH=red, UNCERTAIN=grey,
      MOVING=accent. Other values in neutral white.

    Adaptive layout
    ---------------
    Row spacing and font scales are derived from the actual ``height``
    argument so that the panel content never exceeds the display height
    for common aspect ratios. At the preferred height (16:9 landscape,
    ~484 px) the layout uses the maximum comfortable spacing. At shorter
    heights (21:9 → ~369 px, 32:9 → ~242 px) the layout progressively
    compresses line spacing, section spacing, title-bar height and font
    scales. The panel remains complete: no metric is dropped to make it
    fit, only the visual density changes.

    Extremely narrow aspect ratios (< ~2.5:1) approach the minimum
    readable font size (0.20); below that the last row could be clipped
    by a few pixels. The formula clamps individual values to sensible
    minimums rather than shrinking without bound.
    """
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # --- Adaptive layout parameters ---------------------------------- #
    # Preferred spacing at the "typical" 16:9 landscape frame height
    # (~484 px after resizing to DISPLAY_MAX_WIDTH - DASHBOARD_WIDTH):
    PREF_LINE_H = 19
    PREF_SECTION_H = 21
    PREF_TITLE_H = 42
    PREF_TITLE_GAP = 14
    BOTTOM_MARGIN = 4
    # Content budget at preferred spacing:
    #   PREF_TITLE_H + PREF_TITLE_GAP
    #   + 4 sections * PREF_SECTION_H
    #   + 17 rows * PREF_LINE_H
    #   + BOTTOM_MARGIN
    # = 42 + 14 + 84 + 323 + 4 = 467
    PREF_TOTAL = (
        PREF_TITLE_H
        + PREF_TITLE_GAP
        + 4 * PREF_SECTION_H
        + 17 * PREF_LINE_H
        + BOTTOM_MARGIN
    )

    # Minimums so the panel stays readable on very short frames.
    MIN_LINE_H = 9
    MIN_SECTION_H = 10
    MIN_TITLE_H = 18
    MIN_TITLE_GAP = 6

    if height >= PREF_TOTAL:
        line_h = PREF_LINE_H
        section_h = PREF_SECTION_H
        title_h = PREF_TITLE_H
        title_gap = PREF_TITLE_GAP
    else:
        scale = height / float(PREF_TOTAL)
        line_h = max(MIN_LINE_H, int(PREF_LINE_H * scale))
        section_h = max(MIN_SECTION_H, int(PREF_SECTION_H * scale))
        title_h = max(MIN_TITLE_H, int(PREF_TITLE_H * scale))
        title_gap = max(MIN_TITLE_GAP, int(PREF_TITLE_GAP * scale))

    start_y = title_h + title_gap

    # Font scale factor relative to preferred line spacing. Preferred
    # fonts are (title 0.55, section 0.46, label 0.44, value 0.46,
    # column-header 0.40). Minimum floors keep very small panels
    # readable rather than illegible.
    font_scale = line_h / float(PREF_LINE_H)

    title_fs = max(0.30, 0.55 * font_scale)
    section_fs = max(0.24, 0.46 * font_scale)
    label_fs = max(0.22, 0.44 * font_scale)
    value_fs = max(0.24, 0.46 * font_scale)
    col_hdr_fs = max(0.20, 0.40 * font_scale)

    # --- Title bar --------------------------------------------------- #
    title_baseline_y = max(title_fs * 28.0, title_h - 12)
    cv2.putText(
        panel, "LIVE MONITOR",
        (12, int(title_baseline_y)), font, title_fs,
        DASHBOARD_TITLE_COLOR, 1, cv2.LINE_AA,
    )
    cv2.line(
        panel, (10, title_h - 2), (width - 10, title_h - 2),
        DASHBOARD_SEPARATOR_COLOR, 1,
    )

    y = start_y

    # Two-column table anchors: values in column 1 right-align to
    # ``COL2_ACTIVE_X``; column 2 values right-align to ``COL2_RIGHT_X``.
    # These are fixed pixel offsets so they never overlap regardless of
    # font scale.
    COL2_ACTIVE_X = width - 100
    COL2_RIGHT_X = width - 14

    def _section(name):
        nonlocal y
        cv2.putText(
            panel, name, (14, y), font, section_fs,
            DASHBOARD_ACCENT_COLOR, 1, cv2.LINE_AA,
        )
        cv2.line(
            panel, (14, y + 3), (width - 14, y + 3),
            DASHBOARD_SEPARATOR_COLOR, 1,
        )
        y += section_h

    def _row(label, value, value_color=None):
        """Single-column metric row: label left, value right."""
        nonlocal y
        vc = value_color if value_color is not None else DASHBOARD_FG_COLOR
        cv2.putText(
            panel, label, (14, y), font, label_fs,
            DASHBOARD_FG_COLOR, 1, cv2.LINE_AA,
        )
        v_str = str(value)
        (tw, _), _ = cv2.getTextSize(v_str, font, value_fs, 1)
        cv2.putText(
            panel, v_str, (width - 14 - tw, y), font, value_fs,
            vc, 1, cv2.LINE_AA,
        )
        y += line_h

    def _col2_header(col1, col2):
        """Column header row for a two-column value table."""
        nonlocal y
        (tw1, _), _ = cv2.getTextSize(col1, font, col_hdr_fs, 1)
        cv2.putText(
            panel, col1, (COL2_ACTIVE_X - tw1, y), font, col_hdr_fs,
            DASHBOARD_FG_COLOR, 1, cv2.LINE_AA,
        )
        (tw2, _), _ = cv2.getTextSize(col2, font, col_hdr_fs, 1)
        cv2.putText(
            panel, col2, (COL2_RIGHT_X - tw2, y), font, col_hdr_fs,
            DASHBOARD_FG_COLOR, 1, cv2.LINE_AA,
        )
        y += line_h

    def _col2_row(label, v1, v2, color=None):
        """Two-column value table row: label left, two right-aligned values."""
        nonlocal y
        vc = color if color is not None else DASHBOARD_FG_COLOR
        cv2.putText(
            panel, label, (14, y), font, label_fs,
            DASHBOARD_FG_COLOR, 1, cv2.LINE_AA,
        )
        s1 = str(v1)
        (tw1, _), _ = cv2.getTextSize(s1, font, value_fs, 1)
        cv2.putText(
            panel, s1, (COL2_ACTIVE_X - tw1, y), font, value_fs,
            vc, 1, cv2.LINE_AA,
        )
        s2 = str(v2)
        (tw2, _), _ = cv2.getTextSize(s2, font, value_fs, 1)
        cv2.putText(
            panel, s2, (COL2_RIGHT_X - tw2, y), font, value_fs,
            vc, 1, cv2.LINE_AA,
        )
        y += line_h

    # ---- PERFORMANCE ----
    _section("PERFORMANCE")
    _row("Frames Processed", metrics["frames_processed"])
    _row("Avg Latency (ms)", f"{metrics['avg_latency_ms']:.1f}")
    _row("Last Frame FPS", f"{metrics['current_fps']:.1f}")

    # ---- TRACKING ----
    _section("TRACKING")
    _row("Active Tracked Objects", metrics["active_tracked_objects"])
    _row("Active Pedestrians", metrics["active_pedestrians"])
    _row("Unique Track IDs", metrics["unique_track_ids"])

    # ---- MOVEMENT ----
    _section("MOVEMENT")
    _col2_header("ACTIVE", "EVER")
    _col2_row(
        "MOVING", metrics["moving"], metrics["unique_moving_ids"],
        DASHBOARD_ACCENT_COLOR if metrics["moving"] > 0 else None,
    )
    _col2_row(
        "NOT MOVING", metrics["not_moving"],
        metrics["unique_not_moving_ids"],
    )
  

    # ---- RISK ASSESSMENT ----
    _section("RISK ASSESSMENT")
    _col2_header("ACTIVE", "UNIQUE")
    _col2_row(
        "LOW", metrics["low_active"], metrics["unique_low_risk_ids"],
        RISK_BOX_COLORS_BGR[RISK_LOW],
    )
    _col2_row(
        "MEDIUM", metrics["medium_active"],
        metrics["unique_medium_risk_ids"],
        RISK_BOX_COLORS_BGR[RISK_MEDIUM],
    )
    _col2_row(
        "HIGH", metrics["high_active"], metrics["unique_high_risk_ids"],
        RISK_BOX_COLORS_BGR[RISK_HIGH],
    )
    

    # Risk summary rows
    y += max(3, int(BOTTOM_MARGIN * font_scale))
    _row("Currently Assessed", metrics["currently_assessed"])
    _row("Unique Ever Assessed", metrics["unique_all_assessed"])

    return panel


# --------------------------------------------------------------------------- #
# [IMU] Helpers
# --------------------------------------------------------------------------- #

def _looks_like_float(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _is_advio22_video(video_path: Path) -> bool:
    if not ADVIO22_DATASET_ROOT.is_dir():
        return False
    if not (ADVIO22_DATASET_ROOT / "iphone" / "frames.csv").is_file():
        return False
    stem = video_path.stem.lower()
    suffix = video_path.suffix.lower()
    if stem == "frames":
        return suffix == ".mov"
    if stem in ADVIO22_VIDEO_STEM_ALLOWLIST:
        return True
    return ("advio" in stem) and ("22" in stem)


def _load_advio22_frames_csv(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"frames.csv not found: {path}")

    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        rows = [row for row in reader if row and any(c.strip() for c in row)]
    if not rows:
        raise ValueError(f"frames.csv is empty: {path}")

    first = rows[0]
    n_cols = len(first)
    has_header = not all(_looks_like_float(c) for c in first)
    data_rows = rows[1:] if has_header else rows
    first_line_no = 2 if has_header else 1

    if not data_rows:
        raise ValueError(f"frames.csv has no data rows: {path}")

    idx_col = -1
    ts_col = 0
    if has_header:
        header_lower = [c.strip().lower() for c in first]
        ts_col = next(
            (i for i, n in enumerate(header_lower)
             if "timestamp" in n or n == "time" or n.endswith("_ts")),
            None,
        )
        idx_col_candidate = next(
            (i for i, n in enumerate(header_lower)
             if "frame" in n or "index" in n or n.endswith("_idx")),
            None,
        )
        if ts_col is None:
            ts_col = n_cols - 1
        if idx_col_candidate is not None:
            idx_col = idx_col_candidate
        elif n_cols == 1:
            idx_col = -1
        else:
            idx_col = 0 if ts_col != 0 else 1
    else:
        if n_cols == 1:
            idx_col, ts_col = -1, 0
        else:
            sample = data_rows[: min(5, len(data_rows))]
            c0_int = all(
                _looks_like_float(r[0]) and float(r[0]) == int(float(r[0]))
                for r in sample if len(r) > 0
            )
            c1_int = all(
                _looks_like_float(r[1]) and float(r[1]) == int(float(r[1]))
                for r in sample if len(r) > 1
            )
            if c0_int and not c1_int:
                idx_col, ts_col = 0, 1
            elif c1_int and not c0_int:
                idx_col, ts_col = 1, 0
            else:
                idx_col, ts_col = 0, 1

    max_col = max(idx_col, ts_col)
    if n_cols <= max_col:
        raise ValueError(
            f"frames.csv first row has {n_cols} column(s) but column "
            f"index {max_col} is required: {first!r}"
        )

    result: dict[int, float] = {}
    for line_no, row in enumerate(data_rows, start=first_line_no):
        try:
            if idx_col == -1:
                idx = line_no - first_line_no
            else:
                if idx_col >= len(row):
                    raise ValueError(
                        f"missing frame-index column {idx_col}"
                    )
                raw_idx = row[idx_col]
                idx_val = float(raw_idx)
                if not np.isfinite(idx_val) or idx_val != int(idx_val):
                    raise ValueError(
                        f"non-integer frame index {raw_idx!r}"
                    )
                idx = int(idx_val)
            if ts_col >= len(row):
                raise ValueError(f"missing timestamp column {ts_col}")
            ts = float(row[ts_col])
            if not np.isfinite(ts) or ts < 0.0:
                raise ValueError(f"non-finite/negative timestamp {ts!r}")
        except (ValueError, IndexError, TypeError) as exc:
            raise ValueError(
                f"Malformed frames.csv row {line_no}: {row!r} ({exc})"
            ) from exc
        result[idx] = ts

    return result


def _build_imu_pipeline_safe(dataset_root: Path):
    try:
        config = build_advio22_config(dataset_root)
        pipeline = ImuPipeline(config)
        pipeline.load()
        return pipeline
    except Exception as exc:
        print(f"[IMU_INIT_WARN] {type(exc).__name__}: {exc}")
        return None


def _iter_frames_with_metadata(source, advio_frame_ts):
    if advio_frame_ts is not None:
        idx = 0
        for frame in source.frames():
            yield frame, advio_frame_ts.get(idx), False
            idx += 1
        return
    if hasattr(source, "frames_with_metadata"):
        for frame, _fidx, ts, approx in source.frames_with_metadata():
            yield frame, ts, approx
        return
    for frame in source.frames():
        yield frame, None, True


# --------------------------------------------------------------------------- #
# Per-video processing
# --------------------------------------------------------------------------- #
def process_video(video_path: Path, detector: ObjectDetector) -> None:
    video_stem = video_path.stem
    output_dir = Path(LOG_ROOT) / video_stem
    output_dir.mkdir(parents=True, exist_ok=True)

    camera_log_path = output_dir / "camera_motion.csv"
    object_log_path = output_dir / "object_motion.csv"
    filtered_log_path = output_dir / "filtered_motion.csv"
    optical_flow_log_path = output_dir / "optical_flow.csv"
    rejection_log_path = output_dir / "optical_flow_rejections.csv"
    outcome_log_path = output_dir / "optical_flow_outcomes.csv"
    fusion_log_path = output_dir / "motion_fusion.csv"
    fusion_summary_path = output_dir / "motion_fusion_summary.csv"
    ground_motion_log_path = output_dir / "ground_motion.csv"
    ground_reference_diagnostics_path = (
        output_dir / "ground_reference_diagnostics.csv"
    )
    pedestrian_motion_log_path = output_dir / "pedestrian_motion.csv"
    pose_diagnostics_log_path = output_dir / "pose_diagnostics.csv"
    gait_motion_log_path = output_dir / "gait_motion.csv"
    performance_log_path = output_dir / "performance.csv"
    prediction_mot_path = output_dir / "predictions_mot.txt"
    risk_assessment_log_path = output_dir / "risk_assessment.csv"
    voice_alert_log_path = output_dir / "voice_alerts.csv"

    _probe = cv2.VideoCapture(str(video_path))
    _fps = _probe.get(cv2.CAP_PROP_FPS)
    _probe.release()
    if not _fps or _fps <= 0:
        _fps = 30.0

    tracker = ByteTrackTracker(
        class_names=detector.model.names, frame_rate=30,
    )
    object_motion = ObjectMotionEstimator(max_age_frames=30)
    motion_filter = TemporalMotionFilter(
        window_size=5, minimum_history=3, max_missing_frames=10,
    )
    optical_flow = ObjectOpticalFlowEstimator(
        roi_margin=5,
        flow_scale=0.375,
        levels=2,
        iterations=2,
    )
    classifier = MotionClassifier(
        static_threshold=STATIC_THRESHOLD,
        moving_threshold=MOVING_THRESHOLD,
    )
    ground_motion = GroundMotionEstimator(
        reference_regions=GROUND_REFERENCE_REGIONS,
    )
    risk_assessor = RiskAssessor()

    pose_track_manager = None
    pedestrian_motion = None
    pose_ground_contact = None
    pose_enabled = False

    pose_failure_logged = False
    pose_bbox_contact_failure_logged = False
    pedestrian_motion_failure_logged = False
    risk_failure_logged = False
    risk_csv_failure_logged = False

    try:
        pose_ground_contact = PoseGroundContactEstimator()
    except Exception as exc:
        pose_ground_contact = None
        print(
            f"[POSE_INIT_ERROR] PoseGroundContactEstimator: "
            f"{type(exc).__name__}: {exc}"
        )

    try:
        pedestrian_motion = PedestrianMotionEstimator()
    except Exception as exc:
        pedestrian_motion = None
        print(
            f"[PED_INIT_ERROR] PedestrianMotionEstimator: "
            f"{type(exc).__name__}: {exc}"
        )

    try:
        pose_track_manager = PoseTrackManager(
            pose_estimator=PoseEstimator(
                model_path=POSE_MODEL_PATH,
                imgsz=POSE_INFERENCE_IMGSZ,
            ),
            association=PoseAssociation(),
            ground_contact=pose_ground_contact,
            max_frame_gap=5,
            crop_inference=POSE_CROP_INFERENCE,
            crop_padding_px=POSE_CROP_PADDING_PX,
            min_crop_width=POSE_CROP_MIN_WIDTH,
            min_crop_height=POSE_CROP_MIN_HEIGHT,
            crop_batch_size=POSE_CROP_BATCH_SIZE,
            crop_selection_min_iou=POSE_CROP_SELECTION_MIN_IOU,
            crop_validation_min_containment=(
                POSE_CROP_VALIDATION_MIN_CONTAINMENT
            ),
            crop_validation_min_iou=POSE_CROP_VALIDATION_MIN_IOU,
        )
        pose_enabled = True
        print(
            f"[POSE_INIT] Pedestrian pose branch enabled for "
            f"{video_path.name} | crop_inference={POSE_CROP_INFERENCE} "
            f"| pose_interval={POSE_INFERENCE_INTERVAL} "
            f"| imgsz={POSE_INFERENCE_IMGSZ} "
            f"| device={pose_track_manager.pose_estimator.device!r} "
            f"| half={pose_track_manager.pose_estimator.half}"
        )
    except Exception as exc:
        print(
            f"[POSE_INIT_ERROR] {video_path.name}: "
            f"{type(exc).__name__}: {exc}"
        )
        pose_track_manager = None
        pose_enabled = False

    if pose_ground_contact is None and pose_track_manager is not None:
        pose_ground_contact = getattr(
            pose_track_manager, "ground_contact", None
        )

    if pedestrian_motion is not None and pose_ground_contact is None:
        print(
            "[PED_INIT_WARN] PedestrianMotionEstimator is active but "
            "PoseGroundContactEstimator is unavailable; pedestrian "
            "motion will report source='unavailable' until this is "
            "resolved."
        )

    gait_tracks: dict[int, GaitTrack] = {}
    gait_uncertain_streak: dict[int, int] = {}
    prev_gait_seen_frame: dict[int, int] = {}

    source = VideoSource(str(video_path))

    imu_pipeline = None
    advio_frame_ts = None
    imu_stats = {
        "queried": 0, "valid": 0, "none": 0, "exceptions": 0,
        "skipped_ts": 0, "missing_advio_ts": 0,
    }
    imu_samples: dict = {}
    imu_last_queried_ts: float | None = None

    if _is_advio22_video(video_path):
        try:
            advio_frame_ts = _load_advio22_frames_csv(
                ADVIO22_DATASET_ROOT / "iphone" / "frames.csv"
            )
            print(
                f"[ADVIO22] {video_path.name}: loaded "
                f"{len(advio_frame_ts)} frame timestamps"
            )
        except Exception as exc:
            print(
                f"[ADVIO22_WARN] failed to load frames.csv: "
                f"{type(exc).__name__}: {exc}"
            )
            advio_frame_ts = None

        if advio_frame_ts is not None:
            imu_pipeline = _build_imu_pipeline_safe(ADVIO22_DATASET_ROOT)
            if imu_pipeline is not None:
                print(f"[IMU_INIT] {video_path.name}: IMU pipeline ready")
            else:
                print(f"[IMU_INIT_WARN] {video_path.name}: IMU disabled")

    has_frames_with_metadata = hasattr(source, "frames_with_metadata")
    use_media_time = (advio_frame_ts is not None) or has_frames_with_metadata
    if use_media_time:
        ts_source = (
            "ADVIO frames.csv" if advio_frame_ts is not None
            else "VideoSource.frames_with_metadata"
        )
        print(f"[TIMESTAMP] {video_path.name}: using media time ({ts_source})")
    else:
        print(
            f"[TIMESTAMP] {video_path.name}: no media timestamp "
            f"interface, using wall-clock fallback"
        )

    if imu_pipeline is not None:
        camera_motion = CameraMotionEstimator(
            camera_intrinsics_K=ADVIO22_CAMERA_INTRINSICS_K,
            T_CAM_IMU_rotation=ADVIO_22_T_CAM_IMU,
        )
        print(
            f"[IMU_CAM] {video_path.name}: CameraMotionEstimator "
            f"configured with ADVIO-22 intrinsics and IMU→camera "
            f"extrinsic; IMU rotation-only fallback available when the "
            f"visual RANSAC estimate fails."
        )
    else:
        camera_motion = CameraMotionEstimator()

    frame_index = 0
    start_time = time.time()
    last_downstream_ts: float | None = None
    prev_seen_frame = {}
    prev_bboxes: dict[int, tuple[float, float, float, float]] = {}

    # [DASHBOARD] Per-video cumulative counters. Local to process_video,
    # so they reset automatically on each new video. All track-ID sets
    # contain ByteTrack IDs (not physical person identities — ByteTrack
    # may reassign IDs across occlusions/re-entries).
    total_frame_processing_time: float = 0.0
    last_frame_processing_time: float = 0.0
    unique_track_ids: set = set()
    ever_moving_ids: set = set()
    ever_not_moving_ids: set = set()
    ever_unknown_ids: set = set()
    unique_low_risk_ids: set = set()
    unique_medium_risk_ids: set = set()
    unique_high_risk_ids: set = set()
    unique_uncertain_risk_ids: set = set()
    all_assessed_track_ids: set = set()

    pose_diag_accum = {
        "frames": 0, "person_tracks": 0, "pose_detections": 0,
        "matches": 0, "unmatched": 0, "ambiguity_rejections": 0,
        "pose_contacts": 0, "bbox_fallbacks": 0,
        "crops_attempted": 0, "crops_extracted": 0, "crops_rejected": 0,
        "inference_failures": 0, "crops_zero_det": 0,
        "crops_multi_det": 0, "crops_multi_resolved": 0,
        "crops_multi_rejected": 0, "crops_single_rejected": 0,
        "pose_frames_ran": 0, "pose_frames_skipped": 0,
        "pose_frames_failed": 0,
    }
    gait_diag_accum = {
        "frames": 0, "gait_moving": 0, "gait_static": 0,
        "gait_uncertain": 0, "gait_failed": 0, "fallbacks": 0,
    }

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    # [VOICE] Manager created inline in the `with` chain. Its __enter__
    # opens voice_alerts.csv and starts the worker thread; its __exit__
    # (via close()) stops the worker, drains pending alerts, and closes
    # the log. This runs on every exit path: normal loop end, q-key
    # break, or any exception — no explicit try/finally needed.
    with create_voice_manager(
        mode=VOICE_OUTPUT_MODE,
        log_path=voice_alert_log_path,
    ) as voice_manager, \
         open(camera_log_path, mode="w", newline="") as cam_csv_file, \
         open(object_log_path, mode="w", newline="") as obj_csv_file, \
         open(filtered_log_path, mode="w", newline="") as filt_csv_file, \
         open(optical_flow_log_path, mode="w", newline="") as of_csv_file, \
         open(rejection_log_path, mode="w", newline="") as rej_csv_file, \
         open(outcome_log_path, mode="w", newline="") as out_csv_file, \
         open(ground_motion_log_path, mode="w", newline="") as gmot_csv_file, \
         open(
             ground_reference_diagnostics_path,
             mode="w", newline="",
         ) as gref_csv_file, \
         open(
             pedestrian_motion_log_path,
             mode="w", newline="",
         ) as ped_csv_file, \
         open(
             pose_diagnostics_log_path,
             mode="w", newline="",
         ) as pd_csv_file, \
         open(
             gait_motion_log_path,
             mode="w", newline="",
         ) as gait_csv_file, \
         open(
             performance_log_path,
             mode="w", newline="",
         ) as perf_csv_file, \
         open(
             prediction_mot_path,
             mode="w", newline="",
         ) as mot_pred_file, \
         open(
             risk_assessment_log_path,
             mode="w", newline="",
         ) as risk_csv_file:

        cam_writer = csv.writer(cam_csv_file)
        obj_writer = csv.writer(obj_csv_file)
        filt_writer = csv.writer(filt_csv_file)
        of_writer = csv.writer(of_csv_file)
        rej_writer = csv.writer(rej_csv_file)
        out_writer = csv.writer(out_csv_file)
        gmot_writer = csv.writer(gmot_csv_file)
        gref_writer = csv.writer(gref_csv_file)
        ped_writer = csv.writer(ped_csv_file)
        pd_writer = csv.writer(pd_csv_file)
        gait_writer = csv.writer(gait_csv_file)
        perf_writer = csv.writer(perf_csv_file)
        mot_pred_writer = csv.writer(mot_pred_file)
        risk_writer = csv.writer(risk_csv_file)

        cam_writer.writerow([
            "frame_index", "timestamp", "valid", "dx", "dy",
            "background_points", "inliers", "inlier_ratio",
        ])
        obj_writer.writerow([
            "frame_index", "timestamp", "track_id", "class_name",
            "previous_cx", "previous_cy", "current_cx", "current_cy",
            "observed_dx", "observed_dy", "observed_speed",
            "camera_dx", "camera_dy",
            "compensated_dx", "compensated_dy", "compensated_speed",
            "camera_compensation_valid",
        ])
        filt_writer.writerow([
            "frame_index", "timestamp", "track_id", "class_name",
            "raw_compensated_dx", "raw_compensated_dy",
            "raw_compensated_speed",
            "filtered_dx", "filtered_dy", "filtered_speed",
            "history_length", "filter_ready",
        ])
        of_writer.writerow([
            "frame_index", "timestamp", "track_id", "class_name",
            "x1", "y1", "x2", "y2",
            "median_flow_dx", "median_flow_dy", "median_flow_magnitude",
            "mean_flow_magnitude", "flow_pixel_count",
            "compensated_median_flow_dx", "compensated_median_flow_dy",
            "compensated_median_flow_magnitude",
            "compensated_mean_flow_magnitude",
            "compensated_flow_pixel_count", "compensation_valid",
            "roi_alignment",
        ])
        rej_writer.writerow(REJECTION_FIELDS)
        out_writer.writerow(OUTCOME_FIELDS)
        gmot_writer.writerow(GROUND_MOTION_FIELDS)
        gref_writer.writerow(GROUND_REFERENCE_DIAGNOSTIC_FIELDS)
        ped_writer.writerow(PEDESTRIAN_MOTION_FIELDS)
        pd_writer.writerow(POSE_DIAGNOSTIC_FIELDS)
        gait_writer.writerow(GAIT_MOTION_FIELDS)
        perf_writer.writerow(PERFORMANCE_FIELDS)
        risk_writer.writerow(RISK_ASSESSMENT_FIELDS)

        for frame, media_ts, ts_is_approx in _iter_frames_with_metadata(
            source, advio_frame_ts
        ):
            frame_start_time = time.perf_counter()

            if use_media_time:
                if (
                    media_ts is not None
                    and math.isfinite(media_ts)
                    and (
                        last_downstream_ts is None
                        or media_ts > last_downstream_ts
                    )
                ):
                    timestamp = float(media_ts)
                elif last_downstream_ts is None:
                    timestamp = 0.0
                else:
                    timestamp = last_downstream_ts + 1.0 / _fps
                last_downstream_ts = timestamp
            else:
                timestamp = time.time() - start_time

            gait_timestamp = frame_index / _fps

            imu_sample = None
            if imu_pipeline is not None:
                ts_ok = (
                    media_ts is not None
                    and math.isfinite(media_ts)
                    and (
                        imu_last_queried_ts is None
                        or media_ts > imu_last_queried_ts
                    )
                )
                if ts_ok:
                    imu_last_queried_ts = float(media_ts)
                    try:
                        imu_sample = imu_pipeline.orientation_at(media_ts)
                        imu_stats["queried"] += 1
                        if getattr(imu_sample, "orientation_valid", False):
                            imu_stats["valid"] += 1
                        else:
                            imu_stats["none"] += 1
                    except Exception as exc:
                        imu_stats["exceptions"] += 1
                        if imu_stats["exceptions"] == 1:
                            print(
                                f"[IMU_ORIENT_WARN] {video_path.name} "
                                f"frame {frame_index}: "
                                f"{type(exc).__name__}: {exc}"
                            )
                        imu_sample = None
                    imu_samples[frame_index] = imu_sample
                else:
                    imu_stats["skipped_ts"] += 1
                    if media_ts is None and advio_frame_ts is not None:
                        imu_stats["missing_advio_ts"] += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            t0 = time.perf_counter()
            detections = detector.detect(frame)
            t_yolo = time.perf_counter() - t0

            t0 = time.perf_counter()
            tracked_objects = tracker.update(
                detections=detections,
                frame_index=frame_index,
                timestamp=timestamp,
            )
            t_track = time.perf_counter() - t0

            _imu_orientation_cam = None
            _imu_timestamp_cam = None
            if (imu_sample is not None
                    and getattr(imu_sample, "orientation_valid", False)
                    and getattr(imu_sample, "timestamp", None) is not None):
                _imu_orientation_cam = imu_sample.orientation
                _imu_timestamp_cam = imu_sample.timestamp

            t0 = time.perf_counter()
            cam_result = camera_motion.update(
                frame, tracked_objects, gray=gray,
                imu_orientation=_imu_orientation_cam,
                imu_timestamp=_imu_timestamp_cam,
            )
            t_cam = time.perf_counter() - t0

            t0 = time.perf_counter()
            for obj in tracked_objects:
                tid = obj.track_id
                prev_frame_seen = prev_seen_frame.get(tid)
                if (prev_frame_seen is not None
                        and prev_frame_seen != frame_index - 1):
                    motion_filter.reset(tid)
                prev_seen_frame[tid] = frame_index
            motion_results = object_motion.update(tracked_objects, cam_result)
            filtered_results = motion_filter.update(motion_results)
            t_motion = time.perf_counter() - t0

            t0 = time.perf_counter()
            cam_homography = (
                getattr(cam_result, "homography", None)
                if cam_result.valid else None
            )
            optical_flow_results = optical_flow.update(
                frame, tracked_objects, frame_index, timestamp,
                gray=gray, homography=cam_homography,
                previous_bboxes=prev_bboxes if prev_bboxes else None,
            )
            t_flow = time.perf_counter() - t0

            t0 = time.perf_counter()
            ground_result = None
            try:
                ground_result = ground_motion.update(
                    frame, tracked_objects, gray=gray,
                )
            except Exception as exc:
                print(
                    f"[GROUND_ERROR] frame {frame_index:04d}: "
                    f"{type(exc).__name__}: {exc}"
                )
            t_ground = time.perf_counter() - t0

            of_outcomes = list(optical_flow.last_outcomes)
            of_rejections = list(optical_flow.last_rejections)
            class_by_track = {
                obj.track_id: getattr(obj, "class_name", "")
                for obj in tracked_objects
            }
            for issue in _validate_outcomes(
                tracked_objects, of_outcomes, frame_index
            ):
                print(f"[OUTCOME_WARN] {issue}")

            if of_outcomes:
                out_writer.writerows([
                    [
                        r["frame_index"], f"{r['timestamp']:.6f}",
                        "" if r["track_id"] is None else r["track_id"],
                        r["class_name"] or class_by_track.get(
                            r["track_id"], ""
                        ),
                        r["outcome"], r["reason"], r["roi_alignment"],
                        r["previous_bbox_status"],
                        _of_serialize_bbox(r["previous_bbox"]),
                        _of_serialize_optional_int(r["flow_pixel_count"]),
                        _of_serialize_optional_int(
                            r["compensated_flow_pixel_count"]
                        ),
                        _of_serialize_optional_bool(r["compensation_valid"]),
                        r["error_message"] or "",
                    ]
                    for r in of_outcomes
                ])

            if frame_index == 0:
                rejection_field_rows = []
                for obj in tracked_objects:
                    row = {
                        "frame_index": frame_index,
                        "timestamp": f"{timestamp:.6f}",
                        "track_id": obj.track_id,
                        "class_name": getattr(obj, "class_name", ""),
                        "reason": "no_previous_frame",
                        "reason_category": "first_frame",
                        "result_produced": 0,
                        "previous_bbox_status": "missing",
                        "previous_bbox": "", "roi_source_bbox": "",
                        "bbox_width": "", "bbox_height": "",
                        "roi_width": "", "roi_height": "",
                        "error_message": "",
                    }
                    rejection_field_rows.append(
                        [row[field] for field in REJECTION_FIELDS]
                    )
                if rejection_field_rows:
                    rej_writer.writerows(rejection_field_rows)
            else:
                rejection_field_rows = []
                for r in of_rejections:
                    tid = r.get("track_id")
                    row = {
                        "frame_index": r.get("frame_index", frame_index),
                        "timestamp": f"{timestamp:.6f}",
                        "track_id": tid if tid is not None else "",
                        "class_name": class_by_track.get(tid, ""),
                        "reason": r.get("reason", ""),
                        "reason_category": "failure",
                        "result_produced": 1 if r.get("result_produced") else 0,
                        "previous_bbox_status": r.get(
                            "previous_bbox_status", ""
                        ),
                        "previous_bbox": _of_serialize_bbox(
                            r.get("previous_bbox")
                        ),
                        "roi_source_bbox": _of_serialize_bbox(
                            r.get("roi_source_bbox")
                        ),
                        "bbox_width": _of_serialize_optional_float(
                            r.get("bbox_width")
                        ),
                        "bbox_height": _of_serialize_optional_float(
                            r.get("bbox_height")
                        ),
                        "roi_width": _of_serialize_optional_float(
                            r.get("roi_width")
                        ),
                        "roi_height": _of_serialize_optional_float(
                            r.get("roi_height")
                        ),
                        "error_message": r.get("error_message") or "",
                    }
                    rejection_field_rows.append(
                        [row[field] for field in REJECTION_FIELDS]
                    )
                if rejection_field_rows:
                    rej_writer.writerows(rejection_field_rows)

            motion_classifications = classifier.update(
                tracked_objects=tracked_objects,
                optical_flow_results=optical_flow_results,
            )

            person_objects = [
                obj for obj in tracked_objects
                if str(getattr(obj, "class_name", "")).strip().lower()
                == "person"
            ]

            if person_objects:
                for obj in person_objects:
                    try:
                        tid_raw = getattr(obj, "track_id", None)
                        if tid_raw is None:
                            continue
                        tid_int = int(tid_raw)
                    except (TypeError, ValueError):
                        continue
                    if tid_int <= 0:
                        continue
                    try:
                        mx1 = float(obj.bbox[0])
                        my1 = float(obj.bbox[1])
                        mx2 = float(obj.bbox[2])
                        my2 = float(obj.bbox[3])
                    except (TypeError, ValueError, IndexError):
                        continue
                    if not (
                        math.isfinite(mx1)
                        and math.isfinite(my1)
                        and math.isfinite(mx2)
                        and math.isfinite(my2)
                    ):
                        continue
                    if mx2 <= mx1 or my2 <= my1:
                        continue
                    mot_pred_writer.writerow([
                        frame_index + 1,
                        tid_int,
                        f"{mx1:.6f}",
                        f"{my1:.6f}",
                        f"{mx2 - mx1:.6f}",
                        f"{my2 - my1:.6f}",
                        1,
                        MOT_PERSON_CLASS_ID,
                        "1.0",
                    ])

            active_person_tids = {int(obj.track_id) for obj in person_objects}
            to_remove = []
            for tid, track in gait_tracks.items():
                if tid in active_person_tids:
                    continue
                last_t = float(getattr(track, "last_seen_time", 0.0) or 0.0)
                if (gait_timestamp - last_t) > GAIT_TRACK_MAX_MISSING_SECONDS:
                    to_remove.append(tid)
            for tid in to_remove:
                gait_tracks.pop(tid, None)
                gait_uncertain_streak.pop(tid, None)
                prev_gait_seen_frame.pop(tid, None)

            t0 = time.perf_counter()
            pose_ran_this_frame = False
            pose_skipped_this_frame = False
            pose_failed_this_frame = False
            pose_contacts = {}
            pose_diagnostics = {}
            bbox_contacts = {}
            pedestrian_results = {}

            if (pose_enabled
                    and pose_track_manager is not None
                    and person_objects):
                should_run_pose = (
                    POSE_INFERENCE_INTERVAL <= 1
                    or (frame_index % POSE_INFERENCE_INTERVAL == 0)
                )
                if should_run_pose:
                    try:
                        (
                            pose_contacts,
                            pose_diagnostics,
                        ) = pose_track_manager.process_frame_with_diagnostics(
                            frame, person_objects, frame_index, timestamp,
                        )
                        pose_ran_this_frame = True
                    except Exception as exc:
                        pose_failed_this_frame = True
                        pose_contacts = {}
                        pose_diagnostics = {}
                        if not pose_failure_logged:
                            print(
                                f"[POSE_ERROR] frame {frame_index:04d}: "
                                f"{type(exc).__name__}: {exc}. "
                                "Continuing this frame with empty pose "
                                "contacts; bbox-only pedestrian motion "
                                "is unaffected."
                            )
                            pose_failure_logged = True
                else:
                    pose_skipped_this_frame = True

            if person_objects and pose_ground_contact is not None:
                for obj in person_objects:
                    try:
                        tid = int(obj.track_id)
                    except (TypeError, ValueError):
                        continue
                    if tid < 0:
                        continue
                    try:
                        bx1 = float(obj.bbox[0])
                        by1 = float(obj.bbox[1])
                        bx2 = float(obj.bbox[2])
                        by2 = float(obj.bbox[3])
                    except (TypeError, ValueError, IndexError):
                        continue
                    if not (
                        math.isfinite(bx1)
                        and math.isfinite(by1)
                        and math.isfinite(bx2)
                        and math.isfinite(by2)
                    ):
                        continue
                    if bx2 <= bx1 or by2 <= by1:
                        continue
                    try:
                        bbox_contacts[tid] = (
                            pose_ground_contact.estimate_from_bbox_only(
                                track_id=tid,
                                frame_index=frame_index,
                                timestamp=timestamp,
                                bbox=(bx1, by1, bx2, by2),
                                note="bbox_only_interval",
                            )
                        )
                    except Exception as exc:
                        if not pose_bbox_contact_failure_logged:
                            print(
                                f"[PED_CONTACT_WARN] frame {frame_index} "
                                f"track {tid}: "
                                f"{type(exc).__name__}: {exc}"
                            )
                            pose_bbox_contact_failure_logged = True
                        continue

            if pedestrian_motion is not None:
                try:
                    pedestrian_results = pedestrian_motion.update(
                        frame_index=frame_index,
                        timestamp=timestamp,
                        tracked_objects=person_objects,
                        pose_contacts=bbox_contacts,
                        camera_motion_result=cam_result,
                    )
                except Exception as exc:
                    if not pedestrian_motion_failure_logged:
                        print(
                            f"[PED_MOTION_ERROR] frame {frame_index:04d}: "
                            f"{type(exc).__name__}: {exc}. Resetting "
                            "pedestrian motion state and retrying next "
                            "frame."
                        )
                        pedestrian_motion_failure_logged = True
                    pedestrian_results = {}
                    try:
                        pedestrian_motion.reset()
                    except Exception:
                        pass
            t_pose = time.perf_counter() - t0

            risk_assessments: dict = {}
            try:
                risk_assessments = risk_assessor.update(
                    tracked_objects=person_objects,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    image_width=frame.shape[1],
                    image_height=frame.shape[0],
                    motion_classifications=motion_classifications,
                    ground_motion_result=ground_result,
                    pedestrian_motion_results=pedestrian_results,
                )
            except Exception as exc:
                if not risk_failure_logged:
                    print(
                        f"[RISK_ERROR] frame {frame_index:04d}: "
                        f"{type(exc).__name__}: {exc}. "
                        "Continuing without risk assessment; movement "
                        "classification is unaffected."
                    )
                    risk_failure_logged = True
                risk_assessments = {}

            # [VOICE] Emit an alert based on the confirmed risk_level
            # from the current frame. Empty/None dicts are handled
            # silently by the manager. Non-blocking (queue put only).
            # frame_index and video_timestamp are passed through so
            # voice_alerts.csv records the same (frame_index, timestamp)
            # that risk_assessment.csv records for this frame — enabling
            # direct cross-CSV correlation.
            voice_manager.update(
                risk_assessments,
                frame_index=frame_index,
                video_timestamp=timestamp,
            )

            try:
                if risk_assessments:
                    for tid, assessment in risk_assessments.items():
                        risk_writer.writerow([
                            frame_index,
                            f"{timestamp:.6f}",
                            tid,
                            assessment.risk_level,
                            f"{assessment.risk_score:.6f}",
                            assessment.risk_reason or "",
                            f"{assessment.confidence:.6f}",
                            int(bool(assessment.bbox_valid)),
                            int(bool(assessment.ground_motion_valid)),
                            int(bool(assessment.pedestrian_motion_valid)),
                            int(bool(
                                assessment.motion_classification_valid
                            )),
                            _of_serialize_optional_float(
                                assessment.bbox_diag_px
                            ),
                            _of_serialize_optional_float(
                                assessment.bbox_diag_norm
                            ),
                            _of_serialize_optional_float(
                                assessment.bbox_growth_w
                            ),
                            _of_serialize_optional_float(
                                assessment.bbox_growth_h
                            ),
                            _of_serialize_optional_float(
                                assessment.footpoint_x_norm
                            ),
                            _of_serialize_optional_float(
                                assessment.footpoint_y_norm
                            ),
                            _of_serialize_optional_float(
                                assessment.approach_score
                            ),
                            _of_serialize_optional_float(
                                assessment.proximity_score
                            ),
                            _of_serialize_optional_float(
                                assessment.pedestrian_motion_score
                            ),
                            _of_serialize_optional_float(
                                assessment.ground_motion_score
                            ),
                            int(assessment.active_feature_count),
                            int(assessment.time_in_level_frames),
                            (
                                ";".join(assessment.reason_codes)
                                if assessment.reason_codes else ""
                            ),
                            assessment.class_name or "",
                            assessment.source_motion_label or "",
                        ])
            except Exception as exc:
                if not risk_csv_failure_logged:
                    print(
                        f"[RISK_CSV_ERROR] frame {frame_index:04d}: "
                        f"{type(exc).__name__}: {exc}. Further RISK CSV "
                        "write errors will be suppressed for this video."
                    )
                    risk_csv_failure_logged = True

            t0 = time.perf_counter()
            gait_records: dict[int, dict] = {}
            gait_failed: dict[int, str] = {}
            for obj in person_objects:
                tid = int(obj.track_id)

                prev_fi = prev_gait_seen_frame.get(tid, -1)
                if prev_fi >= 0 and frame_index - prev_fi > 1:
                    gait_uncertain_streak[tid] = 0
                    track = gait_tracks.get(tid)
                    if track is not None and hasattr(
                        track, "_reset_motion_baseline"
                    ):
                        try:
                            track._reset_motion_baseline()
                        except Exception:
                            pass
                prev_gait_seen_frame[tid] = frame_index

                try:
                    x1 = float(obj.bbox[0])
                    y1 = float(obj.bbox[1])
                    x2 = float(obj.bbox[2])
                    y2 = float(obj.bbox[3])
                except (TypeError, ValueError, IndexError) as exc:
                    gait_failed[tid] = f"bbox_invalid: {exc}"
                    continue
                if (not all(np.isfinite(v) for v in (x1, y1, x2, y2))
                        or x2 <= x1 or y2 <= y1):
                    gait_failed[tid] = "bbox_non_finite_or_empty"
                    continue

                bbox_h = max(1.0, y2 - y1)
                bbox_xyxy = (x1, y1, x2, y2)

                contact = pose_contacts.get(tid)
                kp_xy_attr = getattr(contact, "keypoints_xy", None) \
                    if contact is not None else None
                kp_conf_attr = getattr(contact, "keypoints_conf", None) \
                    if contact is not None else None

                if kp_xy_attr is not None and kp_conf_attr is not None:
                    kp_xy = np.asarray(kp_xy_attr, dtype=np.float64)
                    kp_conf = np.asarray(
                        kp_conf_attr, dtype=np.float64
                    ).reshape(-1)
                    if kp_xy.shape[0] < 17 or kp_conf.shape[0] < 17:
                        kp_xy = np.full((17, 2), np.nan, dtype=np.float64)
                        kp_conf = np.zeros(17, dtype=np.float64)
                else:
                    kp_xy = np.full((17, 2), np.nan, dtype=np.float64)
                    kp_conf = np.zeros(17, dtype=np.float64)

                track = gait_tracks.get(tid)
                if track is None:
                    try:
                        track = GaitTrack(tid, fps=_fps)
                        gait_tracks[tid] = track
                    except Exception as exc:
                        gait_failed[tid] = f"gait_construct: {exc}"
                        continue

                try:
                    rec = track.update(
                        frame_index=frame_index,
                        timestamp=gait_timestamp,
                        bbox_height=bbox_h,
                        bbox_xyxy=bbox_xyxy,
                        kp_xy=kp_xy,
                        kp_conf=kp_conf,
                    )
                except Exception as exc:
                    gait_failed[tid] = f"gait_update: {exc}"
                    continue
                gait_records[tid] = rec
            t_gait = time.perf_counter() - t0

            gait_extra: dict[int, dict] = {}
            for obj in person_objects:
                tid = int(obj.track_id)
                original = motion_classifications.get(tid)
                rec = gait_records.get(tid)
                fallback_activated = 0

                if rec is None:
                    err = gait_failed.get(tid, "no_record")
                    gait_uncertain_streak[tid] = 0
                    motion_classifications[tid] = MotionClassification(
                        label=MOTION_LABEL_UNCERTAIN,
                        reason=f"gait_failed: {err}",
                    )
                    final_label = MOTION_LABEL_UNCERTAIN
                    final_source = "gait_failed"
                else:
                    gait_label = rec.get("classification")
                    gait_reason = rec.get("classification_reason", "") or ""

                    if gait_label == GAIT_LABEL_MOVING:
                        gait_uncertain_streak[tid] = 0
                        motion_classifications[tid] = MotionClassification(
                            label=MOTION_LABEL_MOVING,
                            reason=f"gait: {gait_reason}",
                        )
                        final_label = MOTION_LABEL_MOVING
                        final_source = "gait_moving"
                    elif gait_label == GAIT_LABEL_NOT_MOVING:
                        gait_uncertain_streak[tid] = 0
                        motion_classifications[tid] = MotionClassification(
                            label=MOTION_LABEL_STATIC,
                            reason=f"gait: {gait_reason}",
                        )
                        final_label = MOTION_LABEL_STATIC
                        final_source = "gait_not_moving"
                    elif gait_label == GAIT_LABEL_UNCERTAIN:
                        streak = gait_uncertain_streak.get(tid, 0) + 1
                        gait_uncertain_streak[tid] = streak
                        if (streak >= GAIT_FALLBACK_FRAMES
                                and original is not None):
                            motion_classifications[tid] = MotionClassification(
                                label=original.label,
                                reason=(
                                    f"gait_fallback_{streak}f: "
                                    f"{original.reason}"
                                ),
                            )
                            final_label = original.label
                            final_source = "gait_fallback"
                            fallback_activated = 1
                        else:
                            motion_classifications[tid] = MotionClassification(
                                label=MOTION_LABEL_UNCERTAIN,
                                reason=(
                                    f"gait_uncertain_{streak}f: "
                                    f"{gait_reason}"
                                ),
                            )
                            final_label = MOTION_LABEL_UNCERTAIN
                            final_source = "gait_uncertain"
                    else:
                        gait_uncertain_streak[tid] = 0
                        motion_classifications[tid] = MotionClassification(
                            label=MOTION_LABEL_UNCERTAIN,
                            reason=f"gait_invalid_label: {gait_label!r}",
                        )
                        final_label = MOTION_LABEL_UNCERTAIN
                        final_source = "gait_invalid_label"

                gait_extra[tid] = {
                    "gait_uncertain_streak": gait_uncertain_streak.get(tid, 0),
                    "fallback_activated": fallback_activated,
                    "final_classification_label": final_label,
                    "final_classification_source": final_source,
                }

            prev_bboxes = {
                int(obj.track_id): (
                    float(obj.bbox[0]), float(obj.bbox[1]),
                    float(obj.bbox[2]), float(obj.bbox[3]),
                )
                for obj in tracked_objects
            }

            t0 = time.perf_counter()

            background_points = cam_result.num_background_points
            inliers = cam_result.num_inliers
            inlier_ratio = (
                inliers / background_points if background_points > 0 else 0.0
            )
            if cam_result.valid and cam_result.camera_translation is not None:
                cam_dx, cam_dy = cam_result.camera_translation
            else:
                cam_dx, cam_dy = None, None

            cam_writer.writerow([
                frame_index, f"{timestamp:.6f}", int(cam_result.valid),
                "" if cam_dx is None else f"{cam_dx:.6f}",
                "" if cam_dy is None else f"{cam_dy:.6f}",
                background_points, inliers, f"{inlier_ratio:.6f}",
            ])

            for m in motion_results:
                obj_writer.writerow([
                    m.frame_index, f"{m.timestamp:.6f}",
                    m.track_id, m.class_name,
                    f"{m.previous_centroid[0]:.6f}",
                    f"{m.previous_centroid[1]:.6f}",
                    f"{m.current_centroid[0]:.6f}",
                    f"{m.current_centroid[1]:.6f}",
                    f"{m.observed_dx:.6f}", f"{m.observed_dy:.6f}",
                    f"{m.observed_speed:.6f}",
                    "" if m.camera_dx is None else f"{m.camera_dx:.6f}",
                    "" if m.camera_dy is None else f"{m.camera_dy:.6f}",
                    "" if m.compensated_dx is None
                        else f"{m.compensated_dx:.6f}",
                    "" if m.compensated_dy is None
                        else f"{m.compensated_dy:.6f}",
                    "" if m.compensated_speed is None
                        else f"{m.compensated_speed:.6f}",
                    int(m.camera_compensation_valid),
                ])

            for f in filtered_results:
                filt_writer.writerow([
                    f.frame_index, f"{f.timestamp:.6f}",
                    f.track_id, f.class_name,
                    f"{f.raw_compensated_dx:.6f}",
                    f"{f.raw_compensated_dy:.6f}",
                    f"{f.raw_compensated_speed:.6f}",
                    f"{f.filtered_dx:.6f}",
                    f"{f.filtered_dy:.6f}",
                    f"{f.filtered_speed:.6f}",
                    f.history_length, int(f.filter_ready),
                ])

            for of in optical_flow_results:
                of_writer.writerow([
                    of.frame_index, f"{of.timestamp:.6f}",
                    of.track_id, of.class_name,
                    f"{of.bbox[0]:.6f}", f"{of.bbox[1]:.6f}",
                    f"{of.bbox[2]:.6f}", f"{of.bbox[3]:.6f}",
                    f"{of.median_flow_dx:.6f}",
                    f"{of.median_flow_dy:.6f}",
                    f"{of.median_flow_magnitude:.6f}",
                    f"{of.mean_flow_magnitude:.6f}",
                    of.flow_pixel_count,
                    "" if of.compensated_median_flow_dx is None
                        else f"{of.compensated_median_flow_dx:.6f}",
                    "" if of.compensated_median_flow_dy is None
                        else f"{of.compensated_median_flow_dy:.6f}",
                    "" if of.compensated_median_flow_magnitude is None
                        else f"{of.compensated_median_flow_magnitude:.6f}",
                    "" if of.compensated_mean_flow_magnitude is None
                        else f"{of.compensated_mean_flow_magnitude:.6f}",
                    of.compensated_flow_pixel_count,
                    int(bool(of.compensation_valid)),
                    of.roi_alignment,
                ])

            if ground_result is not None:
                for t in ground_result.tracks.values():
                    ref_est = ground_result.references.get(
                        t.selected_reference
                    )
                    if ref_est is None:
                        ref_reason = ref_inlier_count = ""
                        ref_inlier_ratio = ref_reproj_err = ""
                        ref_coverage = ""
                    else:
                        ref_reason = ref_est.reason
                        ref_inlier_count = ref_est.inlier_count
                        ref_inlier_ratio = f"{ref_est.inlier_ratio:.6f}"
                        ref_reproj_err = f"{ref_est.reprojection_error:.6f}"
                        ref_coverage = f"{ref_est.spatial_coverage:.6f}"
                    gmot_writer.writerow([
                        frame_index, f"{timestamp:.6f}",
                        t.track_id, t.class_name,
                        int(bool(t.ground_contact)), t.selected_reference,
                        int(bool(t.reference_valid)),
                        ref_reason, ref_inlier_count, ref_inlier_ratio,
                        ref_reproj_err, ref_coverage,
                        "" if t.residual_dx is None
                            else f"{t.residual_dx:.6f}",
                        "" if t.residual_dy is None
                            else f"{t.residual_dy:.6f}",
                        "" if t.residual_magnitude is None
                            else f"{t.residual_magnitude:.6f}",
                        "" if t.bbox_diag is None
                            else f"{t.bbox_diag:.6f}",
                        "" if t.normalized_residual is None
                            else f"{t.normalized_residual:.6f}",
                        "" if t.bbox_width_change is None
                            else f"{t.bbox_width_change:.6f}",
                        "" if t.bbox_height_change is None
                            else f"{t.bbox_height_change:.6f}",
                        t.history_length, t.valid_observations_in_history,
                        "" if t.mean_normalized_residual is None
                            else f"{t.mean_normalized_residual:.6f}",
                        t.motion_label, f"{t.confidence:.6f}", t.reason,
                        t.classification_diagnostic,
                        "" if t.last_frame_gap is None else t.last_frame_gap,
                        int(bool(ground_result.scene_cut_detected)),
                        ground_result.reset_reason or "",
                    ])
                for ref_est in ground_result.references.values():
                    gref_writer.writerow([
                        frame_index, f"{timestamp:.6f}",
                        ref_est.name, int(bool(ref_est.valid)),
                        ref_est.reason, ref_est.tracked_count,
                        ref_est.inlier_count,
                        f"{ref_est.inlier_ratio:.6f}",
                        f"{ref_est.reprojection_error:.6f}",
                        f"{ref_est.spatial_coverage:.6f}",
                    ])

            if pedestrian_results:
                for ped in pedestrian_results.values():
                    ped_writer.writerow([
                        ped.frame_index,
                        "" if ped.timestamp is None
                            else f"{ped.timestamp:.6f}",
                        ped.track_id, ped.source,
                        "" if ped.footpoint_x is None
                            else f"{ped.footpoint_x:.6f}",
                        "" if ped.footpoint_y is None
                            else f"{ped.footpoint_y:.6f}",
                        "" if ped.raw_dx is None else f"{ped.raw_dx:.6f}",
                        "" if ped.raw_dy is None else f"{ped.raw_dy:.6f}",
                        "" if ped.compensated_dx is None
                            else f"{ped.compensated_dx:.6f}",
                        "" if ped.compensated_dy is None
                            else f"{ped.compensated_dy:.6f}",
                        "" if ped.displacement_magnitude is None
                            else f"{ped.displacement_magnitude:.6f}",
                        "" if ped.velocity_px_per_second is None
                            else f"{ped.velocity_px_per_second:.6f}",
                        ped.movement_state,
                        int(bool(ped.measurement_valid)),
                        int(bool(ped.camera_compensation_valid)),
                        f"{ped.confidence:.6f}", ped.reason,
                    ])

            try:
                if pose_diagnostics:
                    for tid, d in pose_diagnostics.items():
                        pd_writer.writerow([
                            frame_index, f"{timestamp:.6f}", tid,
                            _pd_fmt_int(d.get("pose_detection_count")),
                            _pd_fmt_int(d.get("person_track_count")),
                            d.get("association_status", "") or "",
                            _pd_fmt_float(d.get("association_iou")),
                            _pd_fmt_float(d.get("best_candidate_iou")),
                            _pd_fmt_bool(d.get("ambiguity_rejected")),
                            _pd_fmt_float(d.get("left_ankle_conf")),
                            _pd_fmt_float(d.get("right_ankle_conf")),
                            _pd_fmt_bool(d.get("left_ankle_valid")),
                            _pd_fmt_bool(d.get("right_ankle_valid")),
                            d.get("left_ankle_reason", "") or "",
                            d.get("right_ankle_reason", "") or "",
                            d.get("ground_contact_source", "") or "",
                            d.get("fallback_note", "") or "",
                            _pd_fmt_ious_list(d.get("alternative_ious")),
                            d.get("crop_status", "") or "",
                            d.get("crop_rejection_reason", "") or "",
                            _pd_fmt_int(d.get("crop_width")),
                            _pd_fmt_int(d.get("crop_height")),
                            _pd_fmt_int(d.get("crop_detection_count")),
                            _pd_fmt_bool(d.get("crop_multi_resolved")),
                            _pd_fmt_float(d.get("crop_selection_iou")),
                            _pd_fmt_bool(d.get("crop_inference_failed")),
                            d.get("crop_validation_reason", "") or "",
                            _pd_fmt_float(d.get("crop_containment")),
                            _pd_fmt_float(d.get("crop_validation_iou")),
                        ])
            except Exception as exc:
                print(
                    f"[POSE_DIAG_ERROR] frame {frame_index:04d}: "
                    f"{type(exc).__name__}: {exc}"
                )

            try:
                if gait_records:
                    for tid, rec in gait_records.items():
                        gait_writer.writerow(
                            _gait_record_to_row(rec, gait_extra.get(tid, {}))
                        )
            except Exception as exc:
                print(
                    f"[GAIT_CSV_ERROR] frame {frame_index:04d}: "
                    f"{type(exc).__name__}: {exc}"
                )

            t_csv = time.perf_counter() - t0

            if pose_failed_this_frame:
                pose_diag_accum["pose_frames_failed"] += 1
            elif pose_ran_this_frame:
                pose_diag_accum["pose_frames_ran"] += 1
            elif pose_skipped_this_frame:
                pose_diag_accum["pose_frames_skipped"] += 1

            if pose_diagnostics:
                pose_diag_accum["frames"] += 1
                first_diag = next(iter(pose_diagnostics.values()))
                for key, src in (
                    ("person_tracks", "person_track_count"),
                    ("pose_detections", "pose_detection_count"),
                    ("crops_attempted", "frame_crops_attempted"),
                    ("crops_extracted", "frame_crops_extracted"),
                    ("crops_rejected", "frame_crops_rejected"),
                    ("inference_failures", "frame_inference_failures"),
                    ("crops_zero_det", "frame_crops_zero_detections"),
                    ("crops_multi_det", "frame_crops_multi_detections"),
                    ("crops_multi_resolved", "frame_crops_multi_resolved"),
                    ("crops_multi_rejected", "frame_crops_multi_rejected"),
                    ("crops_single_rejected",
                     "frame_crops_single_rejected"),
                ):
                    pose_diag_accum[key] += first_diag.get(src) or 0
                for d in pose_diagnostics.values():
                    status = d.get("association_status", "")
                    if status == "matched":
                        pose_diag_accum["matches"] += 1
                    elif status == "ambiguity_rejected":
                        pose_diag_accum["ambiguity_rejections"] += 1
                    elif status == "unmatched":
                        pose_diag_accum["unmatched"] += 1
                    src = d.get("ground_contact_source", "")
                    if src in ("both_ankles", "left_ankle", "right_ankle"):
                        pose_diag_accum["pose_contacts"] += 1
                    elif src == "bbox_fallback":
                        pose_diag_accum["bbox_fallbacks"] += 1

            if person_objects:
                gait_diag_accum["frames"] += 1
                for obj in person_objects:
                    tid = int(obj.track_id)
                    if tid in gait_failed:
                        gait_diag_accum["gait_failed"] += 1
                        continue
                    rec = gait_records.get(tid)
                    if rec is None:
                        continue
                    gl = rec.get("classification")
                    if gl == GAIT_LABEL_MOVING:
                        gait_diag_accum["gait_moving"] += 1
                    elif gl == GAIT_LABEL_NOT_MOVING:
                        gait_diag_accum["gait_static"] += 1
                    elif gl == GAIT_LABEL_UNCERTAIN:
                        gait_diag_accum["gait_uncertain"] += 1
                        if gait_extra.get(tid, {}).get(
                            "fallback_activated"
                        ):
                            gait_diag_accum["fallbacks"] += 1

            if frame_index % PRINT_EVERY_N_FRAMES == 0:
                if (cam_result.valid
                        and cam_result.camera_translation is not None):
                    print(
                        f"Frame {frame_index:03d} | CamMotion OK "
                        f"| dx={cam_dx:+.2f} dy={cam_dy:+.2f} "
                        f"| points={background_points} "
                        f"| inliers={inliers} ({inlier_ratio * 100:.1f}%)"
                    )
                else:
                    print(
                        f"Frame {frame_index:03d} | CamMotion N/A "
                        f"| points={background_points}"
                    )
                if tracked_objects:
                    print(f"Frame {frame_index:03d}")
                    for obj in tracked_objects:
                        tid = obj.track_id
                        cls_res = motion_classifications.get(tid)
                        print(f"ID {tid} {obj.class_name}")
                        if cls_res:
                            print(
                                f"  Label = {cls_res.label} "
                                f"[{cls_res.reason}]"
                            )
                if gait_diag_accum["frames"] > 0:
                    a = gait_diag_accum
                    print(
                        f"[GAIT_DIAG] last {a['frames']} frames | "
                        f"gait_MOVING={a['gait_moving']} "
                        f"gait_STATIC={a['gait_static']} "
                        f"gait_UNCERTAIN={a['gait_uncertain']} "
                        f"gait_FAILED={a['gait_failed']} "
                        f"fallbacks={a['fallbacks']}"
                    )
                    for k in gait_diag_accum:
                        gait_diag_accum[k] = 0
                if (pose_diag_accum["frames"] > 0
                        or pose_diag_accum["pose_frames_ran"] > 0
                        or pose_diag_accum["pose_frames_skipped"] > 0
                        or pose_diag_accum["pose_frames_failed"] > 0):
                    a = pose_diag_accum
                    print(
                        f"[POSE_DIAG] last {a['frames']} pose-ran frames | "
                        f"ran={a['pose_frames_ran']} "
                        f"skipped={a['pose_frames_skipped']} "
                        f"failed={a['pose_frames_failed']} | "
                        f"tracks={a['person_tracks']} "
                        f"pose_dets={a['pose_detections']} "
                        f"matches={a['matches']} "
                        f"unmatched={a['unmatched']} "
                        f"ambig_rej={a['ambiguity_rejections']} "
                        f"pose_contacts={a['pose_contacts']} "
                        f"bbox_fallbacks={a['bbox_fallbacks']} | "
                        f"crops={a['crops_attempted']}"
                        f"/{a['crops_extracted']}ext"
                        f"/{a['crops_rejected']}rej "
                        f"inf_fail={a['inference_failures']} "
                        f"zero_det={a['crops_zero_det']} "
                        f"single_rej={a['crops_single_rejected']} "
                        f"multi_det={a['crops_multi_det']}"
                        f"({a['crops_multi_resolved']}res"
                        f"/{a['crops_multi_rejected']}rej)"
                    )
                    for k in pose_diag_accum:
                        pose_diag_accum[k] = 0

            t0 = time.perf_counter()

            # ---- [DASHBOARD] Per-frame active counts + cumulative
            # updates. Computed from FINAL post-gait
            # `motion_classifications` and the current frame's
            # `risk_assessments`. Only `person_objects` contribute to
            # movement and risk metrics. All cumulative sets live in
            # `process_video`, so they reset per video.
            _active_tracked = len(tracked_objects)
            _active_pedestrians = len(person_objects)

            _moving_count = 0
            _not_moving_count = 0
            _unknown_count = 0
            _low_active = 0
            _medium_active = 0
            _high_active = 0
            _uncertain_active = 0
            _currently_assessed = 0

            for obj in person_objects:
                try:
                    tid = int(obj.track_id)
                except (TypeError, ValueError):
                    continue
                if tid <= 0:
                    continue

                unique_track_ids.add(tid)

                mc = motion_classifications.get(tid)
                if mc is None:
                    _unknown_count += 1
                    ever_unknown_ids.add(tid)
                elif mc.label == MOTION_LABEL_MOVING:
                    _moving_count += 1
                    ever_moving_ids.add(tid)
                elif mc.label == MOTION_LABEL_STATIC:
                    _not_moving_count += 1
                    ever_not_moving_ids.add(tid)
                else:
                    _unknown_count += 1
                    ever_unknown_ids.add(tid)

                ra = risk_assessments.get(tid)
                if ra is not None:
                    _currently_assessed += 1
                    all_assessed_track_ids.add(tid)
                    level = getattr(ra, "risk_level", None)
                    if level == RISK_LOW:
                        _low_active += 1
                        unique_low_risk_ids.add(tid)
                    elif level == RISK_MEDIUM:
                        _medium_active += 1
                        unique_medium_risk_ids.add(tid)
                    elif level == RISK_HIGH:
                        _high_active += 1
                        unique_high_risk_ids.add(tid)
                    elif level == RISK_UNCERTAIN:
                        _uncertain_active += 1
                        unique_uncertain_risk_ids.add(tid)

            # ---- [RISK] Corrected bounding-box drawing --------------- #
            for obj in tracked_objects:
                x1, y1, x2, y2 = map(int, obj.bbox)
                result = motion_classifications.get(obj.track_id)
                if result is None:
                    motion_label = MOTION_LABEL_UNCERTAIN
                    reason = "no_measurement"
                else:
                    motion_label = result.label
                    reason = result.reason

                _is_person = (
                    str(getattr(obj, "class_name", "")).strip().lower()
                    == "person"
                )

                if _is_person:
                    assessment = risk_assessments.get(obj.track_id)
                    if assessment is not None:
                        risk_level = assessment.risk_level
                        if risk_level in RISK_BOX_COLORS_BGR:
                            label_color = RISK_BOX_COLORS_BGR[risk_level]
                        else:
                            label_color = RISK_BOX_COLORS_BGR[
                                RISK_UNCERTAIN
                            ]
                        risk_label_part = f"RISK: {risk_level}"
                    else:
                        label_color = RISK_BOX_NO_ASSESSMENT_COLOR
                        risk_label_part = "RISK: N/A"
                    label = (
                        f"ID: {obj.track_id} | "
                        f"{motion_label} | {risk_label_part}"
                    )
                    if SHOW_REASON_IN_LABEL and reason:
                        label = f"{label} [{reason}]"
                else:
                    label_color = MOTION_LABEL_COLORS.get(
                        motion_label, (255, 255, 255)
                    )
                    if SHOW_REASON_IN_LABEL and reason:
                        label = (
                            f"ID {obj.track_id} | "
                            f"{obj.class_name} | "
                            f"{obj.confidence:.2f} | "
                            f"{motion_label} [{reason}]"
                        )
                    else:
                        label = (
                            f"ID {obj.track_id} | "
                            f"{obj.class_name} | "
                            f"{obj.confidence:.2f} | {motion_label}"
                        )

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2),
                    label_color, RISK_BOX_THICKNESS,
                )
                (tw, th), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
                )
                text_top = max(0, y1 - th - baseline - 2)
                cv2.rectangle(
                    frame, (x1, text_top), (x1 + tw + 4, y1),
                    label_color, -1,
                )
                cv2.putText(
                    frame, label, (x1 + 2, y1 - baseline - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1,
                    cv2.LINE_AA,
                )

            if cam_result.valid and cam_result.camera_translation is not None:
                cam_label = (
                    f"CamMotion OK | dx={cam_dx:+.1f} dy={cam_dy:+.1f} "
                    f"inl={inliers}/{background_points}"
                )
                cam_color = (0, 255, 255)
            else:
                cam_label = f"CamMotion N/A | pts={background_points}"
                cam_color = (0, 0, 255)
            cv2.putText(
                frame, cam_label, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, cam_color, 2, cv2.LINE_AA,
            )
            draw_motion_legend(frame)

            # ---- [DASHBOARD] Resize video, build panel, concatenate -- #
            display_frame = resize_for_display(
                frame,
                max_width=DISPLAY_MAX_WIDTH - DASHBOARD_WIDTH,
                max_height=DISPLAY_MAX_HEIGHT,
            )

            dashboard_metrics = {
                "frames_processed": frame_index + 1,
                "avg_latency_ms": (
                    (1000.0 * total_frame_processing_time / frame_index)
                    if frame_index > 0 else 0.0
                ),
                "current_fps": (
                    (1.0 / last_frame_processing_time)
                    if last_frame_processing_time > 0 else 0.0
                ),
                "active_tracked_objects": _active_tracked,
                "active_pedestrians": _active_pedestrians,
                "unique_track_ids": len(unique_track_ids),
                "moving": _moving_count,
                "not_moving": _not_moving_count,
                "unknown": _unknown_count,
                "unique_moving_ids": len(ever_moving_ids),
                "unique_not_moving_ids": len(ever_not_moving_ids),
                "unique_unknown_ids": len(ever_unknown_ids),
                "low_active": _low_active,
                "medium_active": _medium_active,
                "high_active": _high_active,
                "uncertain_active": _uncertain_active,
                "unique_low_risk_ids": len(unique_low_risk_ids),
                "unique_medium_risk_ids": len(unique_medium_risk_ids),
                "unique_high_risk_ids": len(unique_high_risk_ids),
                "unique_uncertain_risk_ids": len(unique_uncertain_risk_ids),
                "currently_assessed": _currently_assessed,
                "unique_all_assessed": len(all_assessed_track_ids),
            }
            dashboard_panel = _build_dashboard_panel(
                display_frame.shape[0], DASHBOARD_WIDTH, dashboard_metrics,
            )
            combined = np.hstack([display_frame, dashboard_panel])
            cv2.imshow(WINDOW_NAME, combined)
            key = cv2.waitKey(1) & 0xFF
            t_display = time.perf_counter() - t0
            if key == ord("q"):
                break

            frame_processing_time = time.perf_counter() - frame_start_time
            last_frame_processing_time = frame_processing_time
            total_frame_processing_time += frame_processing_time

            if pose_failed_this_frame:
                pose_sched_marker = "F"
            elif pose_ran_this_frame:
                pose_sched_marker = "R"
            elif pose_skipped_this_frame:
                pose_sched_marker = "S"
            else:
                pose_sched_marker = "-"

            sum_measured = (
                t_yolo + t_track + t_cam + t_motion + t_flow
                + t_ground + t_pose + t_gait + t_csv + t_display
            )
            unaccounted_s = max(0.0, frame_processing_time - sum_measured)
            effective_fps = (
                1.0 / frame_processing_time
                if frame_processing_time > 0 else 0.0
            )
            try:
                perf_writer.writerow([
                    frame_index,
                    f"{timestamp:.6f}",
                    pose_sched_marker,
                    f"{t_yolo:.6f}",
                    f"{t_track:.6f}",
                    f"{t_cam:.6f}",
                    f"{t_motion:.6f}",
                    f"{t_flow:.6f}",
                    f"{t_ground:.6f}",
                    f"{t_pose:.6f}",
                    f"{t_gait:.6f}",
                    f"{t_csv:.6f}",
                    f"{t_display:.6f}",
                    f"{frame_processing_time:.6f}",
                    f"{effective_fps:.6f}",
                    f"{unaccounted_s:.6f}",
                ])
                if frame_index % PRINT_EVERY_N_FRAMES == 0:
                    perf_csv_file.flush()
            except Exception as exc:
                print(
                    f"[PERF_CSV_ERROR] frame {frame_index:04d}: "
                    f"{type(exc).__name__}: {exc}"
                )

            print(
                f"[PERF] Frame {frame_index:04d} | "
                f"YOLO={t_yolo:.3f}s | "
                f"TRACK={t_track:.3f}s | "
                f"CAM={t_cam:.3f}s | "
                f"MOTION={t_motion:.3f}s | "
                f"FLOW={t_flow:.3f}s | "
                f"GROUND={t_ground:.3f}s | "
                f"POSE={t_pose:.3f}s({pose_sched_marker}) | "
                f"GAIT={t_gait:.3f}s | "
                f"CSV={t_csv:.3f}s | "
                f"DISPLAY={t_display:.3f}s | "
                f"TOTAL={frame_processing_time:.3f}s"
            )
            frame_index += 1

    cv2.destroyAllWindows()

    if imu_pipeline is not None or advio_frame_ts is not None:
        print(
            f"[IMU_SUMMARY] {video_path.name} | "
            f"queried={imu_stats['queried']} "
            f"valid={imu_stats['valid']} "
            f"none={imu_stats['none']} "
            f"exceptions={imu_stats['exceptions']} "
            f"skipped_ts={imu_stats['skipped_ts']} "
            f"missing_advio_ts={imu_stats['missing_advio_ts']}"
        )

    fusion = MotionFusionAnalyzer()
    fusion.run(
        camera_csv=str(camera_log_path),
        filtered_motion_csv=str(filtered_log_path),
        optical_flow_csv=str(optical_flow_log_path),
        output_csv=str(fusion_log_path),
        summary_csv=str(fusion_summary_path),
    )


def main():
    video_dir = Path(VIDEO_DIR)
    if not video_dir.is_dir():
        raise FileNotFoundError(f"Video directory not found: {VIDEO_DIR}")
    video_paths = sorted(
        (p for p in video_dir.iterdir()
         if p.is_file() and p.suffix.lower() in (".mp4", ".mov")),
        key=lambda p: p.name,
    )
    if not video_paths:
        print(f"No .mp4 or .mov files found in {VIDEO_DIR}")
        return
    detector = ObjectDetector(MODEL_PATH)
    total = len(video_paths)
    successful = 0
    failed = 0
    for video_path in video_paths:
        print("=" * 50)
        print(f"Processing: {video_path.name}")
        print("=" * 50)
        try:
            process_video(video_path, detector)
            successful += 1
            print(f"Video complete: {video_path.name}")
            print(f"Output directory: {Path(LOG_ROOT) / video_path.stem}")
            print(
                f"Predictions (MOT): "
                f"{Path(LOG_ROOT) / video_path.stem / 'predictions_mot.txt'}"
            )
            print(
                f"Risk assessments: "
                f"{Path(LOG_ROOT) / video_path.stem / 'risk_assessment.csv'}"
            )
            print()
        except Exception as exc:
            failed += 1
            print(f"[ERROR] Video failed: {video_path.name}")
            print(f"        Reason: {exc}")
            print()
    print("=" * 50)
    print("ALL TEST VIDEOS COMPLETE")
    print("=" * 50)
    print()
    print(f"Total videos: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()