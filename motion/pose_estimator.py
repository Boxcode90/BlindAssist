"""
Secondary pose-estimation branch for BlindAssist.

Modules
-------
PoseEstimator              — thin wrapper around Ultralytics YOLO26-Pose.
PoseAssociation            — one-to-one IoU matcher, global assignment when
                             SciPy is available, else greedy.
PoseGroundContactEstimator — pure function from a PoseDetection (or its
                             absence) to a ground-contact point.
PoseTrackManager           — orchestrates the three above and maintains
                             per-track footpoint state keyed by the
                             existing ByteTrack track_id.

Design constraints:
  * Never modify ByteTrack IDs or tracker state.
  * Never trust pose-model IDs.
  * Missing keypoint confidence is treated as "unavailable", never as 1.0.
  * Stale state is dropped immediately on a missed match.
  * Bbox fallback is never labelled as a pose-derived estimate.

[v7] PoseGroundContact now carries the matched pose's full
keypoints_xy / keypoints_conf so downstream consumers (e.g. GaitTrack)
can access the COCO-17 arrays without another inference pass. Both
fields default to None; the bbox-only construction leaves them None.
No other behaviour is changed.

[v8] PoseEstimator now resolves the inference device and half-precision
flag explicitly, rather than relying on Ultralytics' automatic device
selection:

    * If the caller passes device=... to the constructor, that value is
      honoured verbatim. The device is only classified (CUDA / non-CUDA)
      for deciding FP16 eligibility.

    * If device=None, CUDA device 0 is selected when torch reports CUDA
      as available; otherwise "cpu" is selected. The resolved
      self.device is then passed explicitly to Ultralytics on every
      inference call — device=None is never forwarded downstream.

    * half=None (default) enables FP16 only when the resolved device is
      a CUDA identifier AND CUDA is actually available. half=False
      forces FP32. half=True on a non-CUDA device is downgraded to FP32
      with a one-line log so CPU inference is never silently switched
      to half precision.

    * Both the full-frame estimate() and the crop-batch
      _run_batch_inference() paths pass self.device and self.half
      explicitly, so the two pose paths cannot diverge.

No other behaviour is changed; crop inference, batching, association,
keypoint validation and diagnostics are byte-identical to v7.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from ultralytics import YOLO
except ImportError as _ultra_exc:  # pragma: no cover
    YOLO = None
    _ULTRALYTICS_IMPORT_ERROR = _ultra_exc
else:
    _ULTRALYTICS_IMPORT_ERROR = None

try:
    from scipy.optimize import linear_sum_assignment as _lsa
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    _lsa = None
    _HAS_SCIPY = False

# [v8] torch is a hard dependency of Ultralytics and is imported here
# only to decide whether CUDA is available for optional FP16 inference.
# Guarded so a partial install does not break this module at import time
# (PoseEstimator.__init__ already raises when YOLO is unavailable).
try:
    import torch as _torch
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _torch = None
    _TORCH_AVAILABLE = False


# COCO-17 ankle indices (Ultralytics pose docs).
COCO_LEFT_ANKLE = 15
COCO_RIGHT_ANKLE = 16
COCO_REQUIRED_KEYPOINTS = 17

# Ground-contact source labels.
SOURCE_BOTH_ANKLES = "both_ankles"
SOURCE_LEFT_ANKLE = "left_ankle"
SOURCE_RIGHT_ANKLE = "right_ankle"
SOURCE_BBOX_FALLBACK = "bbox_fallback"


# --------------------------------------------------------------------------- #
# [v8] Device classification helper
# --------------------------------------------------------------------------- #
def _device_is_cuda(device) -> bool:
    """Best-effort classification of a device identifier as CUDA.

    Returns True for int indices, ``"cuda"``, ``"cuda:N"``, and numeric
    strings such as ``"0"`` (Ultralytics treats those as CUDA indices).
    Returns False for ``"cpu"``, ``"mps"``, and any other string.
    """
    if isinstance(device, bool):
        return False
    if isinstance(device, int):
        return True
    if isinstance(device, str):
        s = device.strip().lower()
        if s in ("cpu", "mps"):
            return False
        if s.startswith("cuda"):
            return True
        try:
            int(s)
            return True
        except ValueError:
            return False
    return False


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
@dataclass
class PoseDetection:
    bbox: Tuple[float, float, float, float]
    keypoints_xy: np.ndarray
    keypoints_conf: np.ndarray
    pose_confidence: Optional[float]
    class_id: int = 0
    class_name: str = "person"
    has_keypoint_conf: bool = True


@dataclass
class PoseAssociationResult:
    matched: Dict[int, PoseDetection] = field(default_factory=dict)
    unmatched_track_ids: List[int] = field(default_factory=list)
    rejected_pose_indices: List[int] = field(default_factory=list)
    ious: Dict[int, float] = field(default_factory=dict)
    # --- Diagnostics (additive; all default-filled) -------------------- #
    person_track_count: int = 0
    pose_detection_count: int = 0
    candidate_match_count: int = 0
    accepted_match_count: int = 0
    ambiguity_rejected_track_ids: List[int] = field(default_factory=list)
    best_iou_per_track: Dict[int, float] = field(default_factory=dict)
    ambiguity_rejected_ious: Dict[int, float] = field(default_factory=dict)
    ambiguity_alternatives: Dict[int, List[float]] = field(default_factory=dict)


@dataclass
class PoseGroundContact:
    track_id: int
    frame_index: int
    timestamp: float
    bbox: Tuple[float, float, float, float]
    footpoint_x: float
    footpoint_y: float
    source: str
    confidence: float
    association_iou: Optional[float]
    pose_valid: bool
    left_ankle_conf: Optional[float] = None
    right_ankle_conf: Optional[float] = None
    note: str = ""
    left_ankle_valid: Optional[bool] = None
    right_ankle_valid: Optional[bool] = None
    left_ankle_reason: str = ""
    right_ankle_reason: str = ""
    # [v7] Raw matched keypoints (frame coordinates); None on bbox-only.
    keypoints_xy: Optional[np.ndarray] = None
    keypoints_conf: Optional[np.ndarray] = None


@dataclass
class CropExtractionResult:
    track_id: int
    crop: Optional[np.ndarray] = None
    offset_x: int = 0
    offset_y: int = 0
    crop_width: int = 0
    crop_height: int = 0
    padding: int = 0
    reason: str = ""


# --------------------------------------------------------------------------- #
# PoseEstimator — Ultralytics wrapper
# --------------------------------------------------------------------------- #
class PoseEstimator:
    def __init__(
        self,
        model_path: str = "models/yolo26n-pose.pt",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        max_det: int = 30,
        device=None,
        verbose: bool = False,
        half: Optional[bool] = None,
    ):
        if YOLO is None:
            raise ImportError(
                "Ultralytics is required for pose estimation. "
                f"Original import error: {_ULTRALYTICS_IMPORT_ERROR}"
            )
        self.model_path = model_path
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.max_det = int(max_det)
        self.verbose = bool(verbose)

        # [v8] Resolve device and half-precision explicitly.
        #
        #   device=None  -> 0 (CUDA:0) if CUDA is available, else "cpu".
        #   device=...   -> caller-supplied value is honoured verbatim.
        #
        # self.device is then passed explicitly to Ultralytics on every
        # inference call; Ultralytics automatic selection (device=None)
        # is never forwarded downstream.
        cuda_available = bool(
            _TORCH_AVAILABLE
            and _torch is not None
            and _torch.cuda.is_available()
        )

        if device is None:
            self.device = 0 if cuda_available else "cpu"
        else:
            self.device = device

        # FP16 eligibility depends on the final resolved device, not on
        # CUDA availability alone. A caller-supplied device='cpu' on a
        # CUDA host therefore correctly resolves to half=False.
        _can_use_half = _device_is_cuda(self.device) and cuda_available

        if half is None:
            self.half = _can_use_half
        else:
            self.half = bool(half) and _can_use_half
            if bool(half) and not _can_use_half:
                print(
                    f"[POSE_INIT_WARN] half=True was requested but the "
                    f"resolved device {self.device!r} is not CUDA or "
                    f"CUDA is unavailable; using FP32."
                )

        self.model = YOLO(model_path)

    def estimate(self, frame: np.ndarray) -> List[PoseDetection]:
        if frame is None or not isinstance(frame, np.ndarray):
            return []
        if frame.ndim not in (2, 3):
            return []
        results = self.model(
            frame, verbose=self.verbose, conf=self.conf, iou=self.iou,
            imgsz=self.imgsz, max_det=self.max_det,
            device=self.device, half=self.half,
        )
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        keypoints = getattr(result, "keypoints", None)
        if boxes is None or keypoints is None:
            return []
        try:
            xyxy = _to_numpy(boxes.xyxy)
            confs = _to_numpy(boxes.conf).reshape(-1)
            cls = _to_numpy(boxes.cls).reshape(-1)
            kp_xy = _to_numpy(keypoints.xy)
            kp_conf_raw = getattr(keypoints, "conf", None)
            kp_conf = None if kp_conf_raw is None else _to_numpy(kp_conf_raw)
        except AttributeError:
            return []
        if xyxy.ndim != 2 or xyxy.shape[1] != 4:
            return []
        n = xyxy.shape[0]
        if n == 0:
            return []
        if kp_xy.ndim != 3 or kp_xy.shape[0] != n:
            return []
        if kp_xy.shape[1] < COCO_REQUIRED_KEYPOINTS or kp_xy.shape[2] < 2:
            return []
        if kp_conf is not None:
            if kp_conf.ndim == 3 and kp_conf.shape[2] == 1:
                kp_conf = kp_conf[..., 0]
            if (
                kp_conf.ndim != 2
                or kp_conf.shape[0] != n
                or kp_conf.shape[1] < COCO_REQUIRED_KEYPOINTS
            ):
                kp_conf = None
        detections: List[PoseDetection] = []
        for i in range(n):
            bbox = (
                float(xyxy[i, 0]), float(xyxy[i, 1]),
                float(xyxy[i, 2]), float(xyxy[i, 3]),
            )
            if not all(math.isfinite(v) for v in bbox):
                continue
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            kxy = kp_xy[i, :COCO_REQUIRED_KEYPOINTS, :2].astype(
                np.float32, copy=True
            )
            if not np.isfinite(kxy).any():
                continue
            det_has_conf = False
            if kp_conf is not None:
                kc_raw = kp_conf[i, :COCO_REQUIRED_KEYPOINTS].astype(
                    np.float32, copy=True
                )
                if np.isfinite(kc_raw).all():
                    kc = kc_raw
                    det_has_conf = True
                else:
                    kc = np.zeros(COCO_REQUIRED_KEYPOINTS, dtype=np.float32)
            else:
                kc = np.zeros(COCO_REQUIRED_KEYPOINTS, dtype=np.float32)
            class_id = int(cls[i]) if i < len(cls) else 0
            detections.append(PoseDetection(
                bbox=bbox, keypoints_xy=kxy, keypoints_conf=kc,
                pose_confidence=float(confs[i]) if i < len(confs) else None,
                class_id=class_id, class_name="person",
                has_keypoint_conf=det_has_conf,
            ))
        return detections

    def estimate_person_crops(
        self,
        frame: np.ndarray,
        tracked_objects: Sequence,
        padding_px: int = 10,
        min_crop_width: int = 24,
        min_crop_height: int = 48,
        batch_size: int = 8,
        selection_min_iou: float = 0.3,
        validation_min_containment: float = 0.5,
        validation_min_iou: float = 0.1,
        person_class_names: Sequence[str] = ("person",),
    ) -> Tuple[Dict[int, PoseDetection], Dict[str, Any]]:
        diagnostics: Dict[str, Any] = {
            "person_tracks_received": 0,
            "crops_attempted": 0,
            "crops_extracted": 0,
            "crops_rejected": 0,
            "crops_rejected_reasons": {},
            "inference_batches": 0,
            "inference_failures": 0,
            "crops_with_zero_detections": 0,
            "crops_with_multiple_detections": 0,
            "crops_multi_resolved": 0,
            "crops_multi_rejected": 0,
            "crops_single_rejected": 0,
            "crops_single_rejected_reasons": {},
            "accepted_results": 0,
            "per_track_crop_status": {},
        }
        results: Dict[int, PoseDetection] = {}
        if frame is None or not isinstance(frame, np.ndarray):
            return results, diagnostics
        if frame.ndim not in (2, 3) or not tracked_objects:
            return results, diagnostics
        frame_h, frame_w = frame.shape[:2]
        if frame_w <= 0 or frame_h <= 0:
            return results, diagnostics
        person_names = frozenset(
            str(n).strip().lower() for n in person_class_names
        )
        orig_bboxes: Dict[int, Optional[Tuple[float, float, float, float]]] = {}
        crop_entries: List[CropExtractionResult] = []
        for obj in tracked_objects:
            if not self._is_person_object(obj, person_names):
                continue
            tid = self._safe_track_id(obj)
            if tid is None:
                continue
            diagnostics["person_tracks_received"] += 1
            diagnostics["crops_attempted"] += 1
            bbox = self._safe_bbox(getattr(obj, "bbox", None))
            orig_bboxes[tid] = bbox
            entry = self._extract_crop(
                frame=frame, track_id=tid, bbox=bbox,
                padding_px=padding_px, min_w=min_crop_width,
                min_h=min_crop_height, frame_w=frame_w, frame_h=frame_h,
            )
            crop_entries.append(entry)
            if entry.crop is not None:
                diagnostics["crops_extracted"] += 1
            else:
                diagnostics["crops_rejected"] += 1
                reason = entry.reason or "unknown"
                diagnostics["crops_rejected_reasons"][reason] = (
                    diagnostics["crops_rejected_reasons"].get(reason, 0) + 1
                )
                diagnostics["per_track_crop_status"][tid] = {
                    "crop_status": "rejected",
                    "crop_rejection_reason": reason,
                    "crop_width": entry.crop_width,
                    "crop_height": entry.crop_height,
                    "crop_detection_count": 0,
                    "crop_multi_resolved": None,
                    "crop_selection_iou": None,
                    "crop_validation_reason": "",
                    "crop_containment": None,
                    "crop_validation_iou": None,
                    "inference_failed": False,
                }
        if not crop_entries:
            return results, diagnostics
        valid_entries = [e for e in crop_entries if e.crop is not None]
        if not valid_entries:
            return results, diagnostics
        batch_sz = max(1, int(batch_size))
        for start in range(0, len(valid_entries), batch_sz):
            batch = valid_entries[start : start + batch_sz]
            diagnostics["inference_batches"] += 1
            batch_results = self._run_batch_inference(batch)
            if batch_results is None:
                diagnostics["inference_failures"] += len(batch)
                for entry in batch:
                    diagnostics["per_track_crop_status"][entry.track_id] = {
                        "crop_status": "extracted",
                        "crop_rejection_reason": "",
                        "crop_width": entry.crop_width,
                        "crop_height": entry.crop_height,
                        "crop_detection_count": 0,
                        "crop_multi_resolved": None,
                        "crop_selection_iou": None,
                        "crop_validation_reason": "",
                        "crop_containment": None,
                        "crop_validation_iou": None,
                        "inference_failed": True,
                    }
                continue
            for entry, result in zip(batch, batch_results):
                if result is None:
                    diagnostics["inference_failures"] += 1
                    diagnostics["per_track_crop_status"][entry.track_id] = {
                        "crop_status": "extracted",
                        "crop_rejection_reason": "",
                        "crop_width": entry.crop_width,
                        "crop_height": entry.crop_height,
                        "crop_detection_count": 0,
                        "crop_multi_resolved": None,
                        "crop_selection_iou": None,
                        "crop_validation_reason": "",
                        "crop_containment": None,
                        "crop_validation_iou": None,
                        "inference_failed": True,
                    }
                    continue
                detections = self._parse_crop_result(result, entry)
                if not detections:
                    diagnostics["crops_with_zero_detections"] += 1
                    diagnostics["per_track_crop_status"][entry.track_id] = {
                        "crop_status": "extracted",
                        "crop_rejection_reason": "",
                        "crop_width": entry.crop_width,
                        "crop_height": entry.crop_height,
                        "crop_detection_count": 0,
                        "crop_multi_resolved": None,
                        "crop_selection_iou": None,
                        "crop_validation_reason": "",
                        "crop_containment": None,
                        "crop_validation_iou": None,
                        "inference_failed": False,
                    }
                    continue
                orig_bbox = orig_bboxes.get(entry.track_id)
                if len(detections) == 1:
                    selected = detections[0]
                    accepted, val_reason, containment, val_iou = (
                        self._validate_single_detection(
                            detection=selected, tracker_bbox=orig_bbox,
                            min_containment=validation_min_containment,
                            min_iou=validation_min_iou,
                        )
                    )
                    if accepted:
                        results[entry.track_id] = selected
                        diagnostics["accepted_results"] += 1
                        diagnostics["per_track_crop_status"][entry.track_id] = {
                            "crop_status": "extracted",
                            "crop_rejection_reason": "",
                            "crop_width": entry.crop_width,
                            "crop_height": entry.crop_height,
                            "crop_detection_count": 1,
                            "crop_multi_resolved": False,
                            "crop_selection_iou": val_iou,
                            "crop_validation_reason": "",
                            "crop_containment": containment,
                            "crop_validation_iou": val_iou,
                            "inference_failed": False,
                        }
                    else:
                        diagnostics["crops_single_rejected"] += 1
                        diagnostics["crops_single_rejected_reasons"][val_reason] = (
                            diagnostics["crops_single_rejected_reasons"]
                            .get(val_reason, 0) + 1
                        )
                        diagnostics["per_track_crop_status"][entry.track_id] = {
                            "crop_status": "extracted",
                            "crop_rejection_reason": "",
                            "crop_width": entry.crop_width,
                            "crop_height": entry.crop_height,
                            "crop_detection_count": 1,
                            "crop_multi_resolved": False,
                            "crop_selection_iou": val_iou,
                            "crop_validation_reason": val_reason,
                            "crop_containment": containment,
                            "crop_validation_iou": val_iou,
                            "inference_failed": False,
                        }
                    continue
                diagnostics["crops_with_multiple_detections"] += 1
                selected, sel_iou = self._select_from_multi(
                    detections, orig_bbox, selection_min_iou,
                )
                if selected is None:
                    diagnostics["crops_multi_rejected"] += 1
                    diagnostics["per_track_crop_status"][entry.track_id] = {
                        "crop_status": "extracted",
                        "crop_rejection_reason": "",
                        "crop_width": entry.crop_width,
                        "crop_height": entry.crop_height,
                        "crop_detection_count": len(detections),
                        "crop_multi_resolved": False,
                        "crop_selection_iou": sel_iou,
                        "crop_validation_reason": "",
                        "crop_containment": None,
                        "crop_validation_iou": None,
                        "inference_failed": False,
                    }
                else:
                    results[entry.track_id] = selected
                    diagnostics["accepted_results"] += 1
                    diagnostics["crops_multi_resolved"] += 1
                    diagnostics["per_track_crop_status"][entry.track_id] = {
                        "crop_status": "extracted",
                        "crop_rejection_reason": "",
                        "crop_width": entry.crop_width,
                        "crop_height": entry.crop_height,
                        "crop_detection_count": len(detections),
                        "crop_multi_resolved": True,
                        "crop_selection_iou": sel_iou,
                        "crop_validation_reason": "",
                        "crop_containment": None,
                        "crop_validation_iou": None,
                        "inference_failed": False,
                    }
        return results, diagnostics

    @staticmethod
    def _compute_overlap_metrics(tracker_bbox, pose_bbox):
        try:
            tx1, ty1, tx2, ty2 = (float(v) for v in tracker_bbox)
            px1, py1, px2, py2 = (float(v) for v in pose_bbox)
        except (TypeError, ValueError):
            return 0.0, 0.0
        vals = (tx1, ty1, tx2, ty2, px1, py1, px2, py2)
        if not all(math.isfinite(v) for v in vals):
            return 0.0, 0.0
        ix1 = max(tx1, px1)
        iy1 = max(ty1, py1)
        ix2 = min(tx2, px2)
        iy2 = min(ty2, py2)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        intersection = iw * ih
        tracker_area = max(0.0, tx2 - tx1) * max(0.0, ty2 - ty1)
        pose_area = max(0.0, px2 - px1) * max(0.0, py2 - py1)
        union = tracker_area + pose_area - intersection
        containment = intersection / pose_area if pose_area > 0.0 else 0.0
        iou = intersection / union if union > 0.0 else 0.0
        return float(containment), float(iou)

    @staticmethod
    def _validate_single_detection(
        detection, tracker_bbox, min_containment, min_iou,
    ):
        if tracker_bbox is None:
            return False, "no_tracker_bbox", None, None
        containment, iou = PoseEstimator._compute_overlap_metrics(
            tracker_bbox, detection.bbox,
        )
        if containment >= float(min_containment):
            return True, "", containment, iou
        if iou >= float(min_iou):
            return True, "", containment, iou
        return (False, "single_pose_below_overlap_threshold",
                containment, iou)

    @staticmethod
    def _safe_track_id(obj):
        tid = getattr(obj, "track_id", None)
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
            return None
        return tid

    @staticmethod
    def _safe_bbox(bbox):
        if bbox is None or len(bbox) != 4:
            return None
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def _is_person_object(obj, person_names):
        name = getattr(obj, "class_name", "")
        return str(name).strip().lower() in person_names

    @staticmethod
    def _extract_crop(
        frame, track_id, bbox, padding_px, min_w, min_h, frame_w, frame_h,
    ):
        if bbox is None:
            return CropExtractionResult(
                track_id=track_id, reason="bbox_invalid"
            )
        x1, y1, x2, y2 = bbox
        px1 = max(0, int(math.floor(x1)) - int(padding_px))
        py1 = max(0, int(math.floor(y1)) - int(padding_px))
        px2 = min(int(frame_w), int(math.ceil(x2)) + int(padding_px))
        py2 = min(int(frame_h), int(math.ceil(y2)) + int(padding_px))
        if px2 <= px1 or py2 <= py1:
            return CropExtractionResult(
                track_id=track_id, reason="padded_bbox_empty",
                offset_x=px1, offset_y=py1, padding=int(padding_px),
            )
        crop_w = px2 - px1
        crop_h = py2 - py1
        if crop_w < int(min_w) or crop_h < int(min_h):
            return CropExtractionResult(
                track_id=track_id, reason="crop_too_small",
                offset_x=px1, offset_y=py1,
                crop_width=crop_w, crop_height=crop_h,
                padding=int(padding_px),
            )
        try:
            crop = frame[py1:py2, px1:px2].copy()
        except Exception:  # noqa: BLE001
            return CropExtractionResult(
                track_id=track_id, reason="crop_slice_failed",
                offset_x=px1, offset_y=py1,
                crop_width=crop_w, crop_height=crop_h,
                padding=int(padding_px),
            )
        if crop.size == 0:
            return CropExtractionResult(
                track_id=track_id, reason="crop_empty",
                offset_x=px1, offset_y=py1,
                crop_width=crop_w, crop_height=crop_h,
                padding=int(padding_px),
            )
        return CropExtractionResult(
            track_id=track_id, crop=crop,
            offset_x=px1, offset_y=py1,
            crop_width=crop_w, crop_height=crop_h,
            padding=int(padding_px), reason="",
        )

    def _run_batch_inference(self, batch):
        crops = [entry.crop for entry in batch]
        try:
            results = self.model(
                crops, verbose=self.verbose, conf=self.conf, iou=self.iou,
                imgsz=self.imgsz, max_det=self.max_det,
                device=self.device, half=self.half,
            )
        except Exception:  # noqa: BLE001
            return None
        if results is None:
            return None
        if not isinstance(results, list):
            results = [results]
        while len(results) < len(batch):
            results.append(None)
        return results[: len(batch)]

    def _parse_crop_result(self, result, entry):
        if result is None:
            return []
        boxes = getattr(result, "boxes", None)
        keypoints = getattr(result, "keypoints", None)
        if boxes is None or keypoints is None:
            return []
        try:
            xyxy = _to_numpy(boxes.xyxy)
            confs = _to_numpy(boxes.conf).reshape(-1)
            cls = _to_numpy(boxes.cls).reshape(-1)
            kp_xy = _to_numpy(keypoints.xy)
            kp_conf_raw = getattr(keypoints, "conf", None)
            kp_conf = None if kp_conf_raw is None else _to_numpy(kp_conf_raw)
        except AttributeError:
            return []
        if xyxy.ndim != 2 or xyxy.shape[1] != 4:
            return []
        n = xyxy.shape[0]
        if n == 0:
            return []
        if kp_xy.ndim != 3 or kp_xy.shape[0] != n:
            return []
        if kp_xy.shape[1] < COCO_REQUIRED_KEYPOINTS or kp_xy.shape[2] < 2:
            return []
        if kp_conf is not None:
            if kp_conf.ndim == 3 and kp_conf.shape[2] == 1:
                kp_conf = kp_conf[..., 0]
            if (
                kp_conf.ndim != 2
                or kp_conf.shape[0] != n
                or kp_conf.shape[1] < COCO_REQUIRED_KEYPOINTS
            ):
                kp_conf = None
        ox = int(entry.offset_x)
        oy = int(entry.offset_y)
        detections = []
        for i in range(n):
            bx1 = float(xyxy[i, 0]) + ox
            by1 = float(xyxy[i, 1]) + oy
            bx2 = float(xyxy[i, 2]) + ox
            by2 = float(xyxy[i, 3]) + oy
            bbox = (bx1, by1, bx2, by2)
            if not all(math.isfinite(v) for v in bbox):
                continue
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            kxy = kp_xy[i, :COCO_REQUIRED_KEYPOINTS, :2].astype(
                np.float32, copy=True
            )
            if not np.isfinite(kxy).any():
                continue
            kxy[:, 0] = kxy[:, 0] + float(ox)
            kxy[:, 1] = kxy[:, 1] + float(oy)
            det_has_conf = False
            if kp_conf is not None:
                kc_raw = kp_conf[i, :COCO_REQUIRED_KEYPOINTS].astype(
                    np.float32, copy=True
                )
                if np.isfinite(kc_raw).all():
                    kc = kc_raw
                    det_has_conf = True
                else:
                    kc = np.zeros(COCO_REQUIRED_KEYPOINTS, dtype=np.float32)
            else:
                kc = np.zeros(COCO_REQUIRED_KEYPOINTS, dtype=np.float32)
            class_id = int(cls[i]) if i < len(cls) else 0
            detections.append(PoseDetection(
                bbox=bbox, keypoints_xy=kxy, keypoints_conf=kc,
                pose_confidence=float(confs[i]) if i < len(confs) else None,
                class_id=class_id, class_name="person",
                has_keypoint_conf=det_has_conf,
            ))
        return detections

    @staticmethod
    def _select_from_multi(detections, orig_bbox, min_iou):
        if orig_bbox is None:
            return None, None
        try:
            ious = [bbox_iou(orig_bbox, det.bbox) for det in detections]
        except Exception:  # noqa: BLE001
            return None, None
        if not ious:
            return None, None
        best_idx = int(np.argmax(ious))
        best_iou = float(ious[best_idx])
        if best_iou < float(min_iou):
            return None, best_iou
        return detections[best_idx], best_iou


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class PoseAssociation:
    def __init__(self, min_iou=0.3, ambiguity_margin=0.05,
                 person_class_names=("person",)):
        if not (0.0 <= min_iou <= 1.0):
            raise ValueError(f"min_iou must be in [0, 1]; got {min_iou}")
        if ambiguity_margin < 0.0:
            raise ValueError("ambiguity_margin must be >= 0")
        self.min_iou = float(min_iou)
        self.ambiguity_margin = float(ambiguity_margin)
        self.person_class_names = frozenset(
            str(n).strip().lower() for n in person_class_names
        )

    def associate(self, pose_detections, tracked_objects):
        result = PoseAssociationResult()
        result.pose_detection_count = len(pose_detections)
        if not pose_detections:
            result.unmatched_track_ids = [
                int(obj.track_id) for obj in tracked_objects
                if self._is_person(obj)
            ]
            result.person_track_count = len(result.unmatched_track_ids)
            return result
        person_tracks = []
        for obj in tracked_objects:
            if not self._is_person(obj):
                continue
            bbox = getattr(obj, "bbox", None)
            if bbox is None or len(bbox) != 4:
                continue
            try:
                box = tuple(float(v) for v in bbox)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in box):
                continue
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            person_tracks.append((int(obj.track_id), box))
        result.person_track_count = len(person_tracks)
        if not person_tracks:
            result.rejected_pose_indices = list(range(len(pose_detections)))
            return result
        n_tracks = len(person_tracks)
        n_poses = len(pose_detections)
        iou = np.zeros((n_tracks, n_poses), dtype=np.float32)
        for r, (_tid, tbox) in enumerate(person_tracks):
            for c, det in enumerate(pose_detections):
                iou[r, c] = bbox_iou(tbox, det.bbox)
        for r, (tid, _) in enumerate(person_tracks):
            result.best_iou_per_track[tid] = float(iou[r].max())
        if _HAS_SCIPY and iou.size > 0:
            candidate_pairs = self._global_assign(iou)
        else:
            candidate_pairs = self._greedy_assign(iou)
        kept = []
        used_r = set()
        used_c = set()
        for r, c in candidate_pairs:
            if r in used_r or c in used_c:
                continue
            v = float(iou[r, c])
            if v < self.min_iou:
                continue
            kept.append((r, c, v))
            used_r.add(r)
            used_c.add(c)
        result.candidate_match_count = len(kept)
        ambiguity_diag = {}
        ambiguous = self._is_ambiguous(iou, kept, diag_out=ambiguity_diag)
        for idx, (r, c, v) in enumerate(kept):
            tid = person_tracks[r][0]
            if idx in ambiguous:
                result.ambiguity_rejected_track_ids.append(tid)
                result.ambiguity_rejected_ious[tid] = v
                alt = ambiguity_diag.get(idx, {}).get(
                    "alternative_ious", []
                )
                result.ambiguity_alternatives[tid] = list(alt)
                continue
            result.matched[tid] = pose_detections[c]
            result.ious[tid] = v
        result.accepted_match_count = len(result.matched)
        matched_rows = {
            r for idx, (r, _, _) in enumerate(kept) if idx not in ambiguous
        }
        matched_cols = {
            c for idx, (_, c, _) in enumerate(kept) if idx not in ambiguous
        }
        result.unmatched_track_ids = [
            tid for r, (tid, _) in enumerate(person_tracks)
            if r not in matched_rows
        ]
        result.rejected_pose_indices = sorted(
            set(range(n_poses)) - matched_cols
        )
        return result

    def _is_ambiguous(self, iou, kept, diag_out=None):
        ambiguous = set()
        if not kept:
            return ambiguous
        assigned_rows = {r for r, _, _ in kept}
        assigned_cols = {c for _, c, _ in kept}
        n_rows = int(iou.shape[0])
        n_cols = int(iou.shape[1])
        n = len(kept)
        for i in range(n):
            r_i, c_i, v_i = kept[i]
            for j in range(i + 1, n):
                r_j, c_j, v_j = kept[j]
                if iou[r_i, c_j] < self.min_iou:
                    continue
                if iou[r_j, c_i] < self.min_iou:
                    continue
                loss = (v_i + v_j - float(iou[r_i, c_j])
                        - float(iou[r_j, c_i]))
                if loss <= self.ambiguity_margin:
                    ambiguous.add(i)
                    ambiguous.add(j)
                    if diag_out is not None:
                        pair = [float(iou[r_i, c_j]),
                                float(iou[r_j, c_i])]
                        diag_out.setdefault(
                            i, {"alternative_ious": []}
                        )["alternative_ious"].extend(pair)
                        diag_out.setdefault(
                            j, {"alternative_ious": []}
                        )["alternative_ious"].extend(pair)
            for c_alt in range(n_cols):
                if c_alt in assigned_cols:
                    continue
                alt_v = float(iou[r_i, c_alt])
                if alt_v < self.min_iou:
                    continue
                if (v_i - alt_v) <= self.ambiguity_margin:
                    ambiguous.add(i)
                    if diag_out is not None:
                        diag_out.setdefault(
                            i, {"alternative_ious": []}
                        )["alternative_ious"].append(alt_v)
                    break
            for r_alt in range(n_rows):
                if r_alt in assigned_rows:
                    continue
                alt_v = float(iou[r_alt, c_i])
                if alt_v < self.min_iou:
                    continue
                if (v_i - alt_v) <= self.ambiguity_margin:
                    ambiguous.add(i)
                    if diag_out is not None:
                        diag_out.setdefault(
                            i, {"alternative_ious": []}
                        )["alternative_ious"].append(alt_v)
                    break
        return ambiguous

    @staticmethod
    def _global_assign(iou):
        cost = -iou.astype(np.float64)
        cost[iou < 1e-9] = 1e6
        try:
            r_idx, c_idx = _lsa(cost)
        except Exception:  # pragma: no cover
            return PoseAssociation._greedy_assign(iou)
        return list(zip((int(x) for x in r_idx), (int(x) for x in c_idx)))

    @staticmethod
    def _greedy_assign(iou):
        if iou.size == 0:
            return []
        order = np.argsort(iou.ravel())[::-1]
        pairs = []
        used_r = set()
        used_c = set()
        for idx in order:
            r, c = np.unravel_index(int(idx), iou.shape)
            r, c = int(r), int(c)
            if r in used_r or c in used_c:
                continue
            pairs.append((r, c))
            used_r.add(r)
            used_c.add(c)
        return pairs

    def _is_person(self, obj) -> bool:
        name = getattr(obj, "class_name", "")
        return str(name).strip().lower() in self.person_class_names


# --------------------------------------------------------------------------- #
# Ground-contact computation
# --------------------------------------------------------------------------- #
class PoseGroundContactEstimator:
    def __init__(self, ankle_conf_threshold: float = 0.5):
        if not (0.0 <= ankle_conf_threshold <= 1.0):
            raise ValueError(
                "ankle_conf_threshold must be in [0, 1]; "
                f"got {ankle_conf_threshold}"
            )
        self.ankle_conf_threshold = float(ankle_conf_threshold)

    def estimate_from_pose(
        self, pose, track_id, frame_index, timestamp, bbox,
        association_iou, image_width, image_height,
    ) -> PoseGroundContact:
        if image_width <= 0 or image_height <= 0:
            raise ValueError("image dimensions must be positive")
        kp_valid = self._keypoints_available(pose)
        conf_available = (
            kp_valid
            and bool(pose.has_keypoint_conf)
            and pose.keypoints_conf is not None
            and isinstance(pose.keypoints_conf, np.ndarray)
            and pose.keypoints_conf.ndim == 1
            and pose.keypoints_conf.shape[0] >= COCO_REQUIRED_KEYPOINTS
        )
        if conf_available:
            left_conf = float(pose.keypoints_conf[COCO_LEFT_ANKLE])
            right_conf = float(pose.keypoints_conf[COCO_RIGHT_ANKLE])
        else:
            left_conf = None
            right_conf = None
        left_xy = pose.keypoints_xy[COCO_LEFT_ANKLE] if kp_valid else None
        right_xy = pose.keypoints_xy[COCO_RIGHT_ANKLE] if kp_valid else None
        left_ok, left_reason = self._check_ankle(
            left_conf, left_xy, image_width, image_height
        )
        right_ok, right_reason = self._check_ankle(
            right_conf, right_xy, image_width, image_height
        )
        # [v7] Shared keypoint arrays for all four return branches.
        kp_xy_pass = pose.keypoints_xy
        kp_conf_pass = pose.keypoints_conf

        if left_ok and right_ok:
            lx, ly = float(left_xy[0]), float(left_xy[1])
            rx, ry = float(right_xy[0]), float(right_xy[1])
            return PoseGroundContact(
                track_id=track_id, frame_index=frame_index,
                timestamp=timestamp, bbox=bbox,
                footpoint_x=0.5 * (lx + rx),
                footpoint_y=0.5 * (ly + ry),
                source=SOURCE_BOTH_ANKLES,
                confidence=float(min(left_conf, right_conf)),
                association_iou=association_iou, pose_valid=True,
                left_ankle_conf=left_conf, right_ankle_conf=right_conf,
                left_ankle_valid=True, right_ankle_valid=True,
                left_ankle_reason="", right_ankle_reason="",
                keypoints_xy=kp_xy_pass, keypoints_conf=kp_conf_pass,
            )
        if left_ok:
            lx, ly = float(left_xy[0]), float(left_xy[1])
            return PoseGroundContact(
                track_id=track_id, frame_index=frame_index,
                timestamp=timestamp, bbox=bbox,
                footpoint_x=lx, footpoint_y=ly,
                source=SOURCE_LEFT_ANKLE,
                confidence=float(left_conf),
                association_iou=association_iou, pose_valid=True,
                left_ankle_conf=left_conf, right_ankle_conf=right_conf,
                left_ankle_valid=True, right_ankle_valid=False,
                left_ankle_reason="", right_ankle_reason=right_reason,
                keypoints_xy=kp_xy_pass, keypoints_conf=kp_conf_pass,
            )
        if right_ok:
            rx, ry = float(right_xy[0]), float(right_xy[1])
            return PoseGroundContact(
                track_id=track_id, frame_index=frame_index,
                timestamp=timestamp, bbox=bbox,
                footpoint_x=rx, footpoint_y=ry,
                source=SOURCE_RIGHT_ANKLE,
                confidence=float(right_conf),
                association_iou=association_iou, pose_valid=True,
                left_ankle_conf=left_conf, right_ankle_conf=right_conf,
                left_ankle_valid=False, right_ankle_valid=True,
                left_ankle_reason=left_reason, right_ankle_reason="",
                keypoints_xy=kp_xy_pass, keypoints_conf=kp_conf_pass,
            )
        fallback_conf = (
            pose.pose_confidence if pose.pose_confidence is not None else 0.0
        )
        note = self._fallback_note(
            kp_valid, conf_available, left_reason, right_reason
        )
        return PoseGroundContact(
            track_id=track_id, frame_index=frame_index,
            timestamp=timestamp, bbox=bbox,
            footpoint_x=0.5 * (bbox[0] + bbox[2]),
            footpoint_y=bbox[3],
            source=SOURCE_BBOX_FALLBACK,
            confidence=float(fallback_conf),
            association_iou=association_iou, pose_valid=False,
            left_ankle_conf=left_conf, right_ankle_conf=right_conf,
            note=note,
            left_ankle_valid=False, right_ankle_valid=False,
            left_ankle_reason=left_reason, right_ankle_reason=right_reason,
            keypoints_xy=kp_xy_pass, keypoints_conf=kp_conf_pass,
        )

    def estimate_from_bbox_only(
        self, track_id, frame_index, timestamp, bbox, note="unmatched",
    ) -> PoseGroundContact:
        return PoseGroundContact(
            track_id=track_id, frame_index=frame_index,
            timestamp=timestamp, bbox=bbox,
            footpoint_x=0.5 * (bbox[0] + bbox[2]),
            footpoint_y=bbox[3],
            source=SOURCE_BBOX_FALLBACK,
            confidence=0.0, association_iou=None, pose_valid=False,
            note=note,
        )

    @staticmethod
    def _keypoints_available(pose):
        kp = pose.keypoints_xy
        return (
            isinstance(kp, np.ndarray)
            and kp.ndim == 2
            and kp.shape[0] >= COCO_REQUIRED_KEYPOINTS
            and kp.shape[1] >= 2
        )

    def _check_ankle(self, conf, xy, image_width, image_height):
        if conf is None:
            return False, "conf_missing"
        if not math.isfinite(conf):
            return False, "conf_non_finite"
        if conf < self.ankle_conf_threshold:
            return False, "conf_below_threshold"
        if xy is None:
            return False, "coords_missing"
        try:
            x = float(xy[0])
            y = float(xy[1])
        except (TypeError, ValueError, IndexError):
            return False, "coords_invalid"
        if not (math.isfinite(x) and math.isfinite(y)):
            return False, "coords_non_finite"
        if not (0.0 <= x < image_width and 0.0 <= y < image_height):
            return False, "coords_out_of_bounds"
        return True, ""

    @staticmethod
    def _fallback_note(kp_valid, conf_available, left_reason, right_reason):
        if not kp_valid:
            return "insufficient_keypoints"
        if not conf_available:
            return "no_keypoint_confidence"
        if left_reason == right_reason:
            return f"both_{left_reason}"
        return f"left:{left_reason},right:{right_reason}"


# --------------------------------------------------------------------------- #
# Per-track state manager
# --------------------------------------------------------------------------- #
@dataclass
class _TrackPoseState:
    last_frame_index: int
    contact: PoseGroundContact


class PoseTrackManager:
    def __init__(
        self, pose_estimator, association=None, ground_contact=None,
        max_frame_gap=5, crop_inference=False, crop_padding_px=10,
        min_crop_width=24, min_crop_height=48, crop_batch_size=8,
        crop_selection_min_iou=0.3,
        crop_validation_min_containment=0.5,
        crop_validation_min_iou=0.1,
        person_class_names=("person",),
    ):
        if max_frame_gap < 1:
            raise ValueError("max_frame_gap must be >= 1")
        if crop_padding_px < 0:
            raise ValueError("crop_padding_px must be >= 0")
        if min_crop_width < 1:
            raise ValueError("min_crop_width must be >= 1")
        if min_crop_height < 1:
            raise ValueError("min_crop_height must be >= 1")
        if crop_batch_size < 1:
            raise ValueError("crop_batch_size must be >= 1")
        if not (0.0 <= crop_selection_min_iou <= 1.0):
            raise ValueError("crop_selection_min_iou must be in [0,1]")
        if not (0.0 <= crop_validation_min_containment <= 1.0):
            raise ValueError("crop_validation_min_containment in [0,1]")
        if not (0.0 <= crop_validation_min_iou <= 1.0):
            raise ValueError("crop_validation_min_iou in [0,1]")
        self.pose_estimator = pose_estimator
        self.association = association or PoseAssociation()
        self.ground_contact = ground_contact or PoseGroundContactEstimator()
        self.max_frame_gap = int(max_frame_gap)
        self.crop_inference = bool(crop_inference)
        self.crop_padding_px = int(crop_padding_px)
        self.min_crop_width = int(min_crop_width)
        self.min_crop_height = int(min_crop_height)
        self.crop_batch_size = int(crop_batch_size)
        self.crop_selection_min_iou = float(crop_selection_min_iou)
        self.crop_validation_min_containment = float(
            crop_validation_min_containment
        )
        self.crop_validation_min_iou = float(crop_validation_min_iou)
        self.person_class_names = frozenset(
            str(n).strip().lower() for n in person_class_names
        )
        self._state = {}

    def process_frame(self, frame, tracked_objects, frame_index, timestamp):
        results, _ = self._process_frame_internal(
            frame, tracked_objects, frame_index, timestamp,
        )
        return results

    def process_frame_with_diagnostics(
        self, frame, tracked_objects, frame_index, timestamp,
    ):
        return self._process_frame_internal(
            frame, tracked_objects, frame_index, timestamp,
        )

    def _process_frame_internal(
        self, frame, tracked_objects, frame_index, timestamp,
    ):
        if self.crop_inference:
            return self._process_frame_crop_internal(
                frame, tracked_objects, frame_index, timestamp,
            )
        return self._process_frame_full_internal(
            frame, tracked_objects, frame_index, timestamp,
        )

    def _process_frame_full_internal(
        self, frame, tracked_objects, frame_index, timestamp,
    ):
        stale = [
            tid for tid, s in self._state.items()
            if frame_index - s.last_frame_index > self.max_frame_gap
        ]
        for tid in stale:
            del self._state[tid]
        frame_h, frame_w = frame.shape[:2]
        pose_detections = self.pose_estimator.estimate(frame)
        assoc = self.association.associate(pose_detections, tracked_objects)
        results = {}
        diagnostics = {}

        def _mkdiag(tid, status):
            if status == "matched":
                assoc_iou = assoc.ious.get(tid)
            elif status == "ambiguity_rejected":
                assoc_iou = assoc.ambiguity_rejected_ious.get(tid)
            else:
                assoc_iou = None
            return {
                "pose_detection_count": assoc.pose_detection_count,
                "person_track_count": assoc.person_track_count,
                "association_status": status,
                "association_iou": assoc_iou,
                "best_candidate_iou": assoc.best_iou_per_track.get(tid),
                "ambiguity_rejected": (
                    tid in assoc.ambiguity_rejected_track_ids
                ),
                "alternative_ious": list(
                    assoc.ambiguity_alternatives.get(tid, [])
                ),
                "left_ankle_conf": None, "right_ankle_conf": None,
                "left_ankle_valid": None, "right_ankle_valid": None,
                "left_ankle_reason": "", "right_ankle_reason": "",
                "ground_contact_source": "", "fallback_note": "",
                "crop_status": "", "crop_rejection_reason": "",
                "crop_width": None, "crop_height": None,
                "crop_detection_count": None, "crop_multi_resolved": None,
                "crop_selection_iou": None,
                "crop_validation_reason": "",
                "crop_containment": None, "crop_validation_iou": None,
                "crop_inference_failed": None,
            }

        for tid, pose in assoc.matched.items():
            track_bbox = self._track_bbox(tracked_objects, tid)
            if track_bbox is None:
                continue
            contact = self.ground_contact.estimate_from_pose(
                pose=pose, track_id=tid, frame_index=frame_index,
                timestamp=timestamp, bbox=track_bbox,
                association_iou=assoc.ious.get(tid),
                image_width=frame_w, image_height=frame_h,
            )
            results[tid] = contact
            self._state[tid] = _TrackPoseState(
                last_frame_index=frame_index, contact=contact,
            )
            d = _mkdiag(tid, "matched")
            d["left_ankle_conf"] = contact.left_ankle_conf
            d["right_ankle_conf"] = contact.right_ankle_conf
            d["left_ankle_valid"] = contact.left_ankle_valid
            d["right_ankle_valid"] = contact.right_ankle_valid
            d["left_ankle_reason"] = contact.left_ankle_reason or ""
            d["right_ankle_reason"] = contact.right_ankle_reason or ""
            d["ground_contact_source"] = contact.source
            d["fallback_note"] = contact.note or ""
            diagnostics[tid] = d
        for tid in assoc.unmatched_track_ids:
            track_bbox = self._track_bbox(tracked_objects, tid)
            if track_bbox is None:
                continue
            contact = self.ground_contact.estimate_from_bbox_only(
                track_id=tid, frame_index=frame_index,
                timestamp=timestamp, bbox=track_bbox,
                note="unmatched_pose",
            )
            results[tid] = contact
            self._state.pop(tid, None)
            status = (
                "ambiguity_rejected"
                if tid in assoc.ambiguity_rejected_track_ids
                else "unmatched"
            )
            d = _mkdiag(tid, status)
            d["ground_contact_source"] = contact.source
            d["fallback_note"] = contact.note or ""
            diagnostics[tid] = d
        return results, diagnostics

    def _process_frame_crop_internal(
        self, frame, tracked_objects, frame_index, timestamp,
    ):
        stale = [
            tid for tid, s in self._state.items()
            if frame_index - s.last_frame_index > self.max_frame_gap
        ]
        for tid in stale:
            del self._state[tid]
        person_objects = [
            obj for obj in tracked_objects
            if self._is_person_object(obj, self.person_class_names)
        ]
        frame_h, frame_w = frame.shape[:2]
        pose_by_track, crop_diag = (
            self.pose_estimator.estimate_person_crops(
                frame=frame, tracked_objects=person_objects,
                padding_px=self.crop_padding_px,
                min_crop_width=self.min_crop_width,
                min_crop_height=self.min_crop_height,
                batch_size=self.crop_batch_size,
                selection_min_iou=self.crop_selection_min_iou,
                validation_min_containment=(
                    self.crop_validation_min_containment
                ),
                validation_min_iou=self.crop_validation_min_iou,
                person_class_names=self.person_class_names,
            )
        )
        per_track_crop_status = crop_diag.get("per_track_crop_status", {})
        frame_aggregates = {
            "person_track_count": crop_diag.get("person_tracks_received", 0),
            "pose_detection_count": crop_diag.get("accepted_results", 0),
            "frame_crops_attempted": crop_diag.get("crops_attempted", 0),
            "frame_crops_extracted": crop_diag.get("crops_extracted", 0),
            "frame_crops_rejected": crop_diag.get("crops_rejected", 0),
            "frame_inference_failures": crop_diag.get("inference_failures", 0),
            "frame_crops_zero_detections": crop_diag.get(
                "crops_with_zero_detections", 0
            ),
            "frame_crops_multi_detections": crop_diag.get(
                "crops_with_multiple_detections", 0
            ),
            "frame_crops_multi_resolved": crop_diag.get(
                "crops_multi_resolved", 0
            ),
            "frame_crops_multi_rejected": crop_diag.get(
                "crops_multi_rejected", 0
            ),
            "frame_crops_single_rejected": crop_diag.get(
                "crops_single_rejected", 0
            ),
        }
        results = {}
        diagnostics = {}
        for obj in person_objects:
            tid = getattr(obj, "track_id", None)
            if (isinstance(tid, bool)
                    or not isinstance(tid, int) or tid < 0):
                continue
            track_bbox = self._track_bbox(person_objects, tid)
            if track_bbox is None:
                continue
            pose = pose_by_track.get(tid)
            crop_info = per_track_crop_status.get(tid, {})
            if pose is not None:
                contact = self.ground_contact.estimate_from_pose(
                    pose=pose, track_id=tid, frame_index=frame_index,
                    timestamp=timestamp, bbox=track_bbox,
                    association_iou=None,
                    image_width=frame_w, image_height=frame_h,
                )
                results[tid] = contact
                self._state[tid] = _TrackPoseState(
                    last_frame_index=frame_index, contact=contact,
                )
                status = "matched"
            else:
                contact = self.ground_contact.estimate_from_bbox_only(
                    track_id=tid, frame_index=frame_index,
                    timestamp=timestamp, bbox=track_bbox,
                    note="unmatched_crop",
                )
                results[tid] = contact
                self._state.pop(tid, None)
                crop_det_count = crop_info.get("crop_detection_count") or 0
                multi_resolved = crop_info.get("crop_multi_resolved")
                if crop_det_count > 1 and multi_resolved is False:
                    status = "ambiguity_rejected"
                else:
                    status = "unmatched"
            diagnostics[tid] = {
                **frame_aggregates,
                "association_status": status,
                "association_iou": crop_info.get("crop_selection_iou"),
                "best_candidate_iou": crop_info.get("crop_selection_iou"),
                "ambiguity_rejected": status == "ambiguity_rejected",
                "alternative_ious": [],
                "left_ankle_conf": getattr(contact, "left_ankle_conf", None),
                "right_ankle_conf": getattr(
                    contact, "right_ankle_conf", None
                ),
                "left_ankle_valid": getattr(contact, "left_ankle_valid", None),
                "right_ankle_valid": getattr(
                    contact, "right_ankle_valid", None
                ),
                "left_ankle_reason": getattr(
                    contact, "left_ankle_reason", ""
                ) or "",
                "right_ankle_reason": getattr(
                    contact, "right_ankle_reason", ""
                ) or "",
                "ground_contact_source": contact.source,
                "fallback_note": contact.note or "",
                "crop_status": crop_info.get("crop_status", ""),
                "crop_rejection_reason": crop_info.get(
                    "crop_rejection_reason", ""
                ),
                "crop_width": crop_info.get("crop_width"),
                "crop_height": crop_info.get("crop_height"),
                "crop_detection_count": crop_info.get(
                    "crop_detection_count"
                ),
                "crop_multi_resolved": crop_info.get("crop_multi_resolved"),
                "crop_selection_iou": crop_info.get("crop_selection_iou"),
                "crop_validation_reason": crop_info.get(
                    "crop_validation_reason", ""
                ),
                "crop_containment": crop_info.get("crop_containment"),
                "crop_validation_iou": crop_info.get("crop_validation_iou"),
                "crop_inference_failed": crop_info.get("inference_failed"),
            }
        return results, diagnostics

    @staticmethod
    def _track_bbox(tracked_objects, tid):
        for obj in tracked_objects:
            if int(getattr(obj, "track_id", -1)) != tid:
                continue
            bbox = getattr(obj, "bbox", None)
            if bbox is None or len(bbox) != 4:
                return None
            try:
                box = tuple(float(v) for v in bbox)
            except (TypeError, ValueError):
                return None
            if not all(math.isfinite(v) for v in box):
                return None
            if box[2] <= box[0] or box[3] <= box[1]:
                return None
            return box
        return None

    @staticmethod
    def _is_person_object(obj, person_names):
        name = getattr(obj, "class_name", "")
        return str(name).strip().lower() in person_names

    def get_state(self, track_id):
        entry = self._state.get(track_id)
        return entry.contact if entry is not None else None

    def reset(self):
        self._state.clear()