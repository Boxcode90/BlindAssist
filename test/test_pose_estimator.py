import math
import sys
from pathlib import Path

import numpy as np
import pytest

# Add backend/ to Python's module search path.
BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

import motion.pose_estimator as pe
from motion.pose_estimator import (
    PoseDetection,
    PoseEstimator,
    PoseAssociation,
    PoseGroundContactEstimator,
    PoseTrackManager,
    bbox_iou,
    SOURCE_BBOX_FALLBACK,
    SOURCE_BOTH_ANKLES,
    SOURCE_LEFT_ANKLE,
    SOURCE_RIGHT_ANKLE,
    COCO_LEFT_ANKLE,
    COCO_RIGHT_ANKLE,
)


IMG_W, IMG_H = 100, 100

requires_scipy = pytest.mark.skipif(
    not pe._HAS_SCIPY,
    reason="scipy not installed; scipy-specific path cannot be exercised",
)


# --------------------------------------------------------------------------- #
# Test doubles
# --------------------------------------------------------------------------- #
class _Track:
    def __init__(self, tid, bbox, cls="person"):
        self.track_id = tid
        self.bbox = bbox
        self.class_name = cls


def _pose(
    bbox=(0.0, 0.0, 10.0, 60.0),
    left_xy=(5.0, 50.0),
    right_xy=(15.0, 50.0),
    left_conf=0.9,
    right_conf=0.9,
    pose_conf=0.8,
    has_conf=True,
):
    kp_xy = np.zeros((17, 2), dtype=np.float32)
    kp_conf = np.zeros(17, dtype=np.float32)
    kp_xy[COCO_LEFT_ANKLE] = left_xy
    kp_xy[COCO_RIGHT_ANKLE] = right_xy
    if has_conf:
        kp_conf[COCO_LEFT_ANKLE] = left_conf
        kp_conf[COCO_RIGHT_ANKLE] = right_conf
    return PoseDetection(
        bbox=tuple(bbox),
        keypoints_xy=kp_xy,
        keypoints_conf=kp_conf,
        pose_confidence=pose_conf,
        has_keypoint_conf=has_conf,
    )


class _StubPoseEstimator:
    def __init__(self):
        self.calls = 0
        self.detections = []

    def estimate(self, frame):
        self.calls += 1
        return list(self.detections)


# --- Ultralytics-model fakes ------------------------------------------------ #
class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls


class _FakeKeypoints:
    def __init__(self, xy, conf):
        self.xy = xy
        self.conf = conf


class _FakeResult:
    def __init__(self, boxes, keypoints):
        self.boxes = boxes
        self.keypoints = keypoints


class _FakeModel:
    def __init__(self, results):
        self._results = results

    def __call__(self, *args, **kwargs):
        return self._results


class _BoomModel:
    def __call__(self, *args, **kwargs):
        raise RuntimeError("CUDA OOM")


@pytest.fixture
def inject_fake_model(monkeypatch):
    """Monkeypatch YOLO so PoseEstimator.__init__ uses a fake model."""
    def _inject(results):
        monkeypatch.setattr(pe, "YOLO", lambda _path: _FakeModel(results))
        return PoseEstimator(model_path="fake.pt")
    return _inject


def _valid_ultralytics_output(n=1):
    """Build a well-formed Result-like object with n detections."""
    xyxy = np.array(
        [[0.0, 0.0, 100.0, 200.0]] * n, dtype=np.float32
    )
    conf = np.full((n,), 0.9, dtype=np.float32)
    cls = np.zeros((n,), dtype=np.float32)
    kp_xy = np.zeros((n, 17, 2), dtype=np.float32)
    kp_conf = np.zeros((n, 17), dtype=np.float32)
    for i in range(n):
        kp_xy[i, COCO_LEFT_ANKLE] = [30.0, 190.0]
        kp_xy[i, COCO_RIGHT_ANKLE] = [70.0, 190.0]
        kp_conf[i, COCO_LEFT_ANKLE] = 0.9
        kp_conf[i, COCO_RIGHT_ANKLE] = 0.9
    return _FakeResult(
        boxes=_FakeBoxes(xyxy, conf, cls),
        keypoints=_FakeKeypoints(xy=kp_xy, conf=kp_conf),
    )


# --------------------------------------------------------------------------- #
# IoU
# --------------------------------------------------------------------------- #
def test_bbox_iou_identical_boxes_is_one():
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_bbox_iou_disjoint_is_zero():
    assert bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_bbox_iou_half_overlap():
    assert bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(
        1 / 3, rel=1e-6
    )


# --------------------------------------------------------------------------- #
# Association — baseline behaviour
# --------------------------------------------------------------------------- #
def test_one_to_one_assignment():
    assoc = PoseAssociation(min_iou=0.3)
    tracks = [_Track(1, (0, 0, 10, 10))]
    poses = [_pose(bbox=(0, 0, 10, 10))]
    res = assoc.associate(poses, tracks)
    assert res.matched[1] is poses[0]


def test_two_tracks_two_poses_no_cross_assignment():
    assoc = PoseAssociation(min_iou=0.3)
    tracks = [_Track(1, (0, 0, 10, 10)), _Track(2, (20, 20, 30, 30))]
    poses = [_pose(bbox=(20, 20, 30, 30)), _pose(bbox=(0, 0, 10, 10))]
    res = assoc.associate(poses, tracks)
    assert res.matched[1] is poses[1]
    assert res.matched[2] is poses[0]


def test_each_pose_matches_at_most_one_track():
    assoc = PoseAssociation(min_iou=0.3)
    tracks = [_Track(1, (0, 0, 10, 10)), _Track(2, (0, 0, 10, 10))]
    poses = [_pose(bbox=(0, 0, 10, 10))]
    res = assoc.associate(poses, tracks)
    assert len(res.matched) <= 1


def test_min_iou_rejects_weak_matches():
    assoc = PoseAssociation(min_iou=0.8)
    tracks = [_Track(1, (0, 0, 10, 10))]
    poses = [_pose(bbox=(5, 0, 15, 10))]
    res = assoc.associate(poses, tracks)
    assert 1 not in res.matched


def test_ambiguous_iou_is_rejected():
    assoc = PoseAssociation(min_iou=0.3, ambiguity_margin=0.05)
    tracks = [_Track(1, (0, 0, 10, 10)), _Track(2, (0.1, 0, 10.1, 10))]
    poses = [_pose(bbox=(0, 0, 10, 10))]
    res = assoc.associate(poses, tracks)
    assert len(res.matched) == 0


def test_non_person_tracks_are_ignored():
    assoc = PoseAssociation(min_iou=0.3)
    tracks = [_Track(1, (0, 0, 10, 10), cls="car")]
    poses = [_pose(bbox=(0, 0, 10, 10))]
    res = assoc.associate(poses, tracks)
    assert res.matched == {}


def test_unmatched_tracks_are_reported():
    assoc = PoseAssociation(min_iou=0.3)
    tracks = [_Track(1, (100, 100, 110, 110))]
    poses = [_pose(bbox=(0, 0, 10, 10))]
    res = assoc.associate(poses, tracks)
    assert 1 in res.unmatched_track_ids


def test_two_tracks_one_pose_is_ambiguous():
    assoc = PoseAssociation(min_iou=0.3, ambiguity_margin=0.05)
    tracks = [_Track(1, (0, 0, 10, 10)), _Track(2, (0, 0, 10, 10))]
    poses = [_pose(bbox=(0, 0, 10, 10))]
    res = assoc.associate(poses, tracks)
    assert len(res.matched) == 0
    assert set(res.unmatched_track_ids) == {1, 2}


def test_one_track_two_nearly_identical_poses_is_ambiguous():
    assoc = PoseAssociation(min_iou=0.3, ambiguity_margin=0.05)
    tracks = [_Track(1, (0, 0, 10, 10))]
    poses = [
        _pose(bbox=(0, 0, 10, 10)),
        _pose(bbox=(0.05, 0, 10.05, 10)),
    ]
    res = assoc.associate(poses, tracks)
    assert len(res.matched) == 0


def test_multiple_unambiguous_matches_all_accepted():
    assoc = PoseAssociation(min_iou=0.3, ambiguity_margin=0.05)
    tracks = [
        _Track(1, (0, 0, 10, 10)),
        _Track(2, (100, 0, 110, 10)),
        _Track(3, (200, 0, 210, 10)),
    ]
    poses = [
        _pose(bbox=(200, 0, 210, 10)),
        _pose(bbox=(0, 0, 10, 10)),
        _pose(bbox=(100, 0, 110, 10)),
    ]
    res = assoc.associate(poses, tracks)
    assert res.matched[1] is poses[1]
    assert res.matched[2] is poses[2]
    assert res.matched[3] is poses[0]


# --------------------------------------------------------------------------- #
# Ambiguity regression tests
#
# Scenario (constructed from real bboxes; IoU computed by hand):
#
#     Tracks:  A = (0,0,100,100)      B = (50,0,150,100)
#     Poses:   P0 = (0,0,100,100)     P1 = (10,0,110,100)
#
#     IoU matrix (rounded):
#                P0      P1
#         A  [ 1.000,  0.818 ]    A row has a locally near-equal alternative
#         B  [ 0.333,  0.429 ]    B row has a locally near-equal alternative
#
#     Global optimum:  (A,P0) + (B,P1) = 1.429
#     Alternative:     (A,P1) + (B,P0) = 1.151   (strictly worse by 0.278)
#
# With ambiguity_margin=0.20 the OLD per-pair check rejected *both*
# selected pairs because each had a row-local alternative within the
# margin. The fixed check uses the swap loss (0.278 > 0.20) to
# distinguish "near-tie" from "merely close in one row" and keeps both.
# --------------------------------------------------------------------------- #
def _assert_regression_optimum_preserved(assoc):
    A = _Track(1, (0, 0, 100, 100))
    B = _Track(2, (50, 0, 150, 100))
    P0 = _pose(bbox=(0, 0, 100, 100))
    P1 = _pose(bbox=(10, 0, 110, 100))
    res = assoc.associate([P0, P1], [A, B])

    assert set(res.matched.keys()) == {1, 2}, (
        f"expected both tracks matched, got {list(res.matched)}; "
        f"unmatched={res.unmatched_track_ids}"
    )
    assert res.matched[1] is P0, "track A must match P0"
    assert res.matched[2] is P1, "track B must match P1"
    assert res.ious[1] == pytest.approx(1.0, abs=1e-4)
    assert res.ious[2] == pytest.approx(6000 / 14000, abs=1e-4)


def test_global_optimum_preserved_greedy(monkeypatch):
    """Regression for the _is_ambiguous() fix on the greedy path."""
    monkeypatch.setattr(pe, "_HAS_SCIPY", False)
    assoc = PoseAssociation(min_iou=0.3, ambiguity_margin=0.20)
    _assert_regression_optimum_preserved(assoc)


@requires_scipy
def test_global_optimum_preserved_scipy(monkeypatch):
    """Same regression, exercised on the SciPy Hungarian path."""
    monkeypatch.setattr(pe, "_HAS_SCIPY", True)
    assoc = PoseAssociation(min_iou=0.3, ambiguity_margin=0.20)
    _assert_regression_optimum_preserved(assoc)


def test_greedy_fallback_does_not_misreject_global_optimum(monkeypatch):
    """
    Same regression as above but named for clarity; forces the greedy
    fallback explicitly so it is tested regardless of SciPy presence.
    """
    monkeypatch.setattr(pe, "_HAS_SCIPY", False)
    assoc = PoseAssociation(min_iou=0.3, ambiguity_margin=0.20)
    _assert_regression_optimum_preserved(assoc)


def test_is_ambiguous_synthetic_matrix_does_not_reject_assigned_alternative():
    """
    Synthetic-matrix test of PoseAssociation._is_ambiguous() in isolation.

    This exercises the *internal* ambiguity logic with a hand-crafted IoU
    matrix, independently of bbox geometry. It is deliberately paired with
    the end-to-end regression tests above so that "geometry is tested" and
    "ambiguity logic is tested" are not conflated.

    Matrix:
             c0     c1
       r0 [ 0.90,  0.87 ]   <- r0's cell c1 is near-equal to c0
       r1 [ 0.05,  0.80 ]   <- but c1 is already assigned to r1, and the
                                swap (r0,c1)+(r1,c0) = 0.92 is strictly
                                worse than (r0,c0)+(r1,c1) = 1.70
    """
    assoc = PoseAssociation(min_iou=0.3, ambiguity_margin=0.05)
    iou = np.array(
        [[0.90, 0.87], [0.05, 0.80]], dtype=np.float32
    )
    kept = [(0, 0, 0.90), (1, 1, 0.80)]
    ambiguous = assoc._is_ambiguous(iou, kept)
    assert ambiguous == set(), (
        f"expected no ambiguity for a strictly-better global assignment, "
        f"got {ambiguous}"
    )


# --------------------------------------------------------------------------- #
# Ground contact — both / single ankles
# --------------------------------------------------------------------------- #
def test_both_ankles_valid():
    est = PoseGroundContactEstimator(ankle_conf_threshold=0.5)
    pose = _pose(left_xy=(5, 50), right_xy=(15, 50),
                 left_conf=0.9, right_conf=0.9)
    c = est.estimate_from_pose(
        pose, 1, 0, 0.0, (0, 0, 10, 60), 0.9,
        image_width=IMG_W, image_height=IMG_H,
    )
    assert c.source == SOURCE_BOTH_ANKLES
    assert c.pose_valid is True
    assert c.footpoint_x == pytest.approx(10.0)
    assert c.footpoint_y == pytest.approx(50.0)


def test_left_ankle_only():
    est = PoseGroundContactEstimator(ankle_conf_threshold=0.5)
    pose = _pose(left_xy=(5, 50), right_xy=(15, 50),
                 left_conf=0.9, right_conf=0.1)
    c = est.estimate_from_pose(
        pose, 1, 0, 0.0, (0, 0, 10, 60), 0.9,
        image_width=IMG_W, image_height=IMG_H,
    )
    assert c.source == SOURCE_LEFT_ANKLE
    assert c.pose_valid is True
    assert c.footpoint_x == pytest.approx(5.0)


def test_right_ankle_only():
    est = PoseGroundContactEstimator(ankle_conf_threshold=0.5)
    pose = _pose(left_xy=(5, 50), right_xy=(15, 50),
                 left_conf=0.1, right_conf=0.9)
    c = est.estimate_from_pose(
        pose, 1, 0, 0.0, (0, 0, 10, 60), 0.9,
        image_width=IMG_W, image_height=IMG_H,
    )
    assert c.source == SOURCE_RIGHT_ANKLE
    assert c.pose_valid is True
    assert c.footpoint_x == pytest.approx(15.0)


def test_missing_confidence_array_falls_back():
    est = PoseGroundContactEstimator(ankle_conf_threshold=0.5)
    pose = _pose(has_conf=False)
    c = est.estimate_from_pose(
        pose, 1, 0, 0.0, (0, 0, 10, 60), 0.9,
        image_width=IMG_W, image_height=IMG_H,
    )
    assert c.source == SOURCE_BBOX_FALLBACK
    assert c.pose_valid is False
    assert c.note == "no_keypoint_confidence"
    assert c.left_ankle_conf is None
    assert c.right_ankle_conf is None


def test_both_ankles_below_threshold_falls_back():
    est = PoseGroundContactEstimator(ankle_conf_threshold=0.5)
    pose = _pose(left_conf=0.1, right_conf=0.1)
    c = est.estimate_from_pose(
        pose, 1, 0, 0.0, (0, 0, 10, 60), 0.9,
        image_width=IMG_W, image_height=IMG_H,
    )
    assert c.source == SOURCE_BBOX_FALLBACK
    assert c.pose_valid is False
    assert "conf_below_threshold" in c.note


# --------------------------------------------------------------------------- #
# Ground contact — malformed keypoints
# --------------------------------------------------------------------------- #
def test_fewer_than_17_keypoints_falls_back():
    est = PoseGroundContactEstimator(ankle_conf_threshold=0.5)
    kp_xy = np.zeros((10, 2), dtype=np.float32)
    kp_conf = np.zeros(10, dtype=np.float32)
    pose = PoseDetection(
        bbox=(0, 0, 10, 60),
        keypoints_xy=kp_xy,
        keypoints_conf=kp_conf,
        pose_confidence=0.8,
        has_keypoint_conf=True,
    )
    c = est.estimate_from_pose(
        pose, 1, 0, 0.0, (0, 0, 10, 60), 0.9,
        image_width=IMG_W, image_height=IMG_H,
    )
    assert c.source == SOURCE_BBOX_FALLBACK
    assert c.pose_valid is False
    assert c.note == "insufficient_keypoints"


def test_nan_ankle_coordinates_fall_back():
    est = PoseGroundContactEstimator(ankle_conf_threshold=0.5)
    pose = _pose(left_xy=(math.nan, 50), right_xy=(math.nan, 50),
                 left_conf=0.9, right_conf=0.9)
    c = est.estimate_from_pose(
        pose, 1, 0, 0.0, (0, 0, 10, 60), 0.9,
        image_width=IMG_W, image_height=IMG_H,
    )
    assert c.source == SOURCE_BBOX_FALLBACK
    assert c.pose_valid is False
    assert "coords_non_finite" in c.note


def test_out_of_image_ankles_fall_back():
    est = PoseGroundContactEstimator(ankle_conf_threshold=0.5)
    pose = _pose(left_xy=(150, 50), right_xy=(200, 50),
                 left_conf=0.9, right_conf=0.9)
    c = est.estimate_from_pose(
        pose, 1, 0, 0.0, (0, 0, 10, 60), 0.9,
        image_width=IMG_W, image_height=IMG_H,
    )
    assert c.source == SOURCE_BBOX_FALLBACK
    assert c.pose_valid is False
    assert "coords_out_of_bounds" in c.note


# --------------------------------------------------------------------------- #
# State management
# --------------------------------------------------------------------------- #
def test_unmatched_track_immediately_clears_previous_state():
    stub = _StubPoseEstimator()
    stub.detections = [_pose(bbox=(0, 0, 10, 60),
                             left_xy=(5, 50), right_xy=(5, 50))]
    manager = PoseTrackManager(stub, max_frame_gap=10)
    tracks = [_Track(1, (0, 0, 10, 60))]
    frame = np.zeros((IMG_H, IMG_W, 3), np.uint8)

    r0 = manager.process_frame(frame, tracks, 0, 0.0)
    assert r0[1].pose_valid is True
    assert manager.get_state(1) is not None

    stub.detections = []
    r1 = manager.process_frame(frame, tracks, 1, 0.1)
    assert r1[1].pose_valid is False
    assert r1[1].source == SOURCE_BBOX_FALLBACK
    assert manager.get_state(1) is None, (
        "missed match must clear state on the same frame"
    )


def test_disappear_within_gap_then_reappear():
    stub = _StubPoseEstimator()
    stub.detections = [_pose(bbox=(0, 0, 10, 60),
                             left_xy=(5, 50), right_xy=(5, 50))]
    manager = PoseTrackManager(stub, max_frame_gap=3)
    tracks = [_Track(1, (0, 0, 10, 60))]
    frame = np.zeros((IMG_H, IMG_W, 3), np.uint8)

    manager.process_frame(frame, tracks, 0, 0.0)
    c0 = manager.get_state(1)
    assert c0 is not None and c0.frame_index == 0

    manager.process_frame(frame, [], 1, 0.1)
    manager.process_frame(frame, [], 2, 0.2)
    c_old = manager.get_state(1)
    assert c_old is not None
    assert c_old.frame_index == 0

    r3 = manager.process_frame(frame, tracks, 3, 0.3)
    assert r3[1].pose_valid is True
    c_new = manager.get_state(1)
    assert c_new is not None
    assert c_new.frame_index == 3


def test_state_expires_after_max_frame_gap():
    stub = _StubPoseEstimator()
    stub.detections = [_pose(bbox=(0, 0, 10, 60),
                             left_xy=(5, 50), right_xy=(5, 50))]
    manager = PoseTrackManager(stub, max_frame_gap=2)
    frame = np.zeros((IMG_H, IMG_W, 3), np.uint8)
    tracks = [_Track(1, (0, 0, 10, 60))]

    manager.process_frame(frame, tracks, 0, 0.0)
    assert manager.get_state(1) is not None

    # Gap of 1 and 2: state retained (frame_index - last <= max_frame_gap)
    manager.process_frame(frame, [], 1, 0.1)
    assert manager.get_state(1) is not None
    manager.process_frame(frame, [], 2, 0.2)
    assert manager.get_state(1) is not None

    # Gap of 3 exceeds max_frame_gap=2: state purged.
    manager.process_frame(frame, [], 3, 0.3)
    assert manager.get_state(1) is None


def test_track_id_reuse_after_gap_clears_state():
    stub = _StubPoseEstimator()
    stub.detections = [_pose(bbox=(0, 0, 10, 60),
                             left_xy=(5, 50), right_xy=(5, 50))]
    manager = PoseTrackManager(stub, max_frame_gap=2)
    frame = np.zeros((IMG_H, IMG_W, 3), np.uint8)

    original = [_Track(1, (0, 0, 10, 60))]
    manager.process_frame(frame, original, 0, 0.0)
    assert manager.get_state(1) is not None
    assert manager.get_state(1).frame_index == 0

    # Absent through frames 1, 2, 3.
    for f in (1, 2, 3):
        manager.process_frame(frame, [], f, f * 0.1)
    assert manager.get_state(1) is None

    # ID 1 reappears at a different location; state must be fresh.
    stub.detections = [_pose(
        bbox=(50, 20, 60, 80),
        left_xy=(55, 70), right_xy=(55, 70),
    )]
    reused = [_Track(1, (50, 20, 60, 80))]
    r4 = manager.process_frame(frame, reused, 4, 0.4)
    assert r4[1].pose_valid is True
    c4 = manager.get_state(1)
    assert c4 is not None
    assert c4.frame_index == 4
    assert c4.footpoint_x == pytest.approx(55.0)
    assert c4.bbox == (50.0, 20.0, 60.0, 80.0)


def test_empty_tracked_objects_returns_no_contacts():
    stub = _StubPoseEstimator()
    stub.detections = [_pose()]
    manager = PoseTrackManager(stub, max_frame_gap=5)
    frame = np.zeros((IMG_H, IMG_W, 3), np.uint8)

    result = manager.process_frame(frame, [], 0, 0.0)
    assert result == {}
    assert stub.calls == 1, (
        "pose inference runs on every frame, including frames with no "
        "tracked objects (per spec)"
    )


# --------------------------------------------------------------------------- #
# PoseEstimator — malformed model output
# --------------------------------------------------------------------------- #
def test_pose_estimator_empty_results(inject_fake_model):
    est = inject_fake_model([])
    assert est.estimate(np.zeros((IMG_H, IMG_W, 3), np.uint8)) == []


def test_pose_estimator_none_boxes(inject_fake_model):
    valid = _valid_ultralytics_output()
    result = _FakeResult(boxes=None, keypoints=valid.keypoints)
    est = inject_fake_model([result])
    assert est.estimate(np.zeros((IMG_H, IMG_W, 3), np.uint8)) == []


def test_pose_estimator_none_keypoints(inject_fake_model):
    valid = _valid_ultralytics_output()
    result = _FakeResult(boxes=valid.boxes, keypoints=None)
    est = inject_fake_model([result])
    assert est.estimate(np.zeros((IMG_H, IMG_W, 3), np.uint8)) == []


def test_pose_estimator_short_keypoints(inject_fake_model):
    boxes = _FakeBoxes(
        xyxy=np.array([[0, 0, 100, 200]], dtype=np.float32),
        conf=np.array([0.9], dtype=np.float32),
        cls=np.array([0], dtype=np.float32),
    )
    kp = _FakeKeypoints(
        xy=np.zeros((1, 10, 2), dtype=np.float32),
        conf=np.zeros((1, 10), dtype=np.float32),
    )
    est = inject_fake_model([_FakeResult(boxes=boxes, keypoints=kp)])
    assert est.estimate(np.zeros((IMG_H, IMG_W, 3), np.uint8)) == []


def test_pose_estimator_wrong_keypoint_ndim(inject_fake_model):
    boxes = _FakeBoxes(
        xyxy=np.array([[0, 0, 100, 200]], dtype=np.float32),
        conf=np.array([0.9], dtype=np.float32),
        cls=np.array([0], dtype=np.float32),
    )
    kp = _FakeKeypoints(
        xy=np.zeros((17, 2), dtype=np.float32),
        conf=np.zeros((1, 17), dtype=np.float32),
    )
    est = inject_fake_model([_FakeResult(boxes=boxes, keypoints=kp)])
    assert est.estimate(np.zeros((IMG_H, IMG_W, 3), np.uint8)) == []


def test_pose_estimator_all_nan_keypoints(inject_fake_model):
    boxes = _FakeBoxes(
        xyxy=np.array([[0, 0, 100, 200]], dtype=np.float32),
        conf=np.array([0.9], dtype=np.float32),
        cls=np.array([0], dtype=np.float32),
    )
    kp_xy = np.full((1, 17, 2), np.nan, dtype=np.float32)
    kp = _FakeKeypoints(
        xy=kp_xy,
        conf=np.zeros((1, 17), dtype=np.float32),
    )
    est = inject_fake_model([_FakeResult(boxes=boxes, keypoints=kp)])
    assert est.estimate(np.zeros((IMG_H, IMG_W, 3), np.uint8)) == []


def test_pose_estimator_valid_output(inject_fake_model):
    est = inject_fake_model([_valid_ultralytics_output()])
    dets = est.estimate(np.zeros((480, 640, 3), np.uint8))
    assert len(dets) == 1
    assert dets[0].has_keypoint_conf is True
    assert dets[0].bbox == (0.0, 0.0, 100.0, 200.0)
    assert dets[0].keypoints_xy.shape == (17, 2)


# --------------------------------------------------------------------------- #
# PoseEstimator — missing / malformed keypoint confidence
# --------------------------------------------------------------------------- #
def test_pose_estimator_missing_keypoint_conf(inject_fake_model):
    boxes = _FakeBoxes(
        xyxy=np.array([[0, 0, 100, 200]], dtype=np.float32),
        conf=np.array([0.9], dtype=np.float32),
        cls=np.array([0], dtype=np.float32),
    )
    kp = _FakeKeypoints(
        xy=np.zeros((1, 17, 2), dtype=np.float32),
        conf=None,
    )
    est = inject_fake_model([_FakeResult(boxes=boxes, keypoints=kp)])
    dets = est.estimate(np.zeros((IMG_H, IMG_W, 3), np.uint8))
    assert len(dets) == 1
    assert dets[0].has_keypoint_conf is False
    # Confidence placeholder is zero, not one.
    assert dets[0].keypoints_conf[COCO_LEFT_ANKLE] == 0.0
    assert dets[0].keypoints_conf[COCO_RIGHT_ANKLE] == 0.0


def test_pose_estimator_nan_keypoint_conf(inject_fake_model):
    boxes = _FakeBoxes(
        xyxy=np.array([[0, 0, 100, 200]], dtype=np.float32),
        conf=np.array([0.9], dtype=np.float32),
        cls=np.array([0], dtype=np.float32),
    )
    kp_conf = np.full((1, 17), np.nan, dtype=np.float32)
    kp = _FakeKeypoints(
        xy=np.zeros((1, 17, 2), dtype=np.float32),
        conf=kp_conf,
    )
    est = inject_fake_model([_FakeResult(boxes=boxes, keypoints=kp)])
    dets = est.estimate(np.zeros((IMG_H, IMG_W, 3), np.uint8))
    assert len(dets) == 1
    assert dets[0].has_keypoint_conf is False


def test_pose_estimator_wrong_shape_keypoint_conf(inject_fake_model):
    boxes = _FakeBoxes(
        xyxy=np.array([[0, 0, 100, 200]], dtype=np.float32),
        conf=np.array([0.9], dtype=np.float32),
        cls=np.array([0], dtype=np.float32),
    )
    kp = _FakeKeypoints(
        xy=np.zeros((1, 17, 2), dtype=np.float32),
        conf=np.zeros((1, 10), dtype=np.float32),  # too few columns
    )
    est = inject_fake_model([_FakeResult(boxes=boxes, keypoints=kp)])
    dets = est.estimate(np.zeros((IMG_H, IMG_W, 3), np.uint8))
    assert len(dets) == 1
    assert dets[0].has_keypoint_conf is False


# --------------------------------------------------------------------------- #
# Inference exceptions — document propagation
# --------------------------------------------------------------------------- #
def test_pose_estimator_propagates_inference_exception(monkeypatch):
    """
    PoseEstimator.estimate() does not catch exceptions from the model.
    Exceptions propagate to the caller (main.py wraps in try/except).
    """
    monkeypatch.setattr(pe, "YOLO", lambda _path: _BoomModel())
    est = PoseEstimator(model_path="fake.pt")
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        est.estimate(np.zeros((IMG_H, IMG_W, 3), np.uint8))


def test_pose_track_manager_propagates_inference_exception():
    """
    PoseTrackManager.process_frame() has no try/except around
    pose_estimator.estimate(); exceptions propagate to the caller.
    """
    class _BoomEstimator:
        def estimate(self, frame):
            raise RuntimeError("CUDA OOM")

    manager = PoseTrackManager(_BoomEstimator(), max_frame_gap=5)
    frame = np.zeros((IMG_H, IMG_W, 3), np.uint8)
    tracks = [_Track(1, (0, 0, 10, 10))]
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        manager.process_frame(frame, tracks, 0, 0.0)