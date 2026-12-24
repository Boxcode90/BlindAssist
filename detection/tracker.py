from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import supervision as sv


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2
    centroid: Tuple[float, float]             # cx, cy
    timestamp: float
    frame_index: int


class ByteTrackTracker:
    """
    Wraps supervision.ByteTrack.

    Input:  list of detection dicts produced by ObjectDetector.detect()
            (after DetectionHandler.process()).
    Output: list of TrackedObject with persistent track IDs,
            plus per-track temporal history.
    """

    def __init__(self, class_names: Dict[int, str], frame_rate: int = 30):
        self.class_names = class_names
        self.tracker = sv.ByteTrack(frame_rate=frame_rate)

        # track_id -> list of TrackedObject, ordered in time
        self.history: Dict[int, List[TrackedObject]] = {}

    def update(
        self,
        detections: List[dict],
        frame_index: int,
        timestamp: float,
    ) -> List[TrackedObject]:

        if not detections:
            sv_dets = sv.Detections.empty()
        else:
            xyxy = np.array(
                [d["bbox"] for d in detections], dtype=np.float32
            ).reshape(-1, 4)
            confidence = np.array(
                [d["confidence"] for d in detections], dtype=np.float32
            )
            class_id = np.array(
                [d["class_id"] for d in detections], dtype=int
            )
            sv_dets = sv.Detections(
                xyxy=xyxy,
                confidence=confidence,
                class_id=class_id,
            )

        tracked = self.tracker.update_with_detections(sv_dets)

        tracked_objects: List[TrackedObject] = []

        if tracked.tracker_id is None:
            return tracked_objects

        for i in range(len(tracked)):
            track_id = int(tracked.tracker_id[i])
            cls_id = int(tracked.class_id[i])
            conf = float(tracked.confidence[i])
            x1, y1, x2, y2 = [float(v) for v in tracked.xyxy[i]]

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            obj = TrackedObject(
                track_id=track_id,
                class_id=cls_id,
                class_name=self.class_names.get(cls_id, str(cls_id)),
                confidence=conf,
                bbox=(x1, y1, x2, y2),
                centroid=(cx, cy),
                timestamp=timestamp,
                frame_index=frame_index,
            )

            tracked_objects.append(obj)
            self.history.setdefault(track_id, []).append(obj)

        return tracked_objects

    def get_history(self, track_id: int) -> List[TrackedObject]:
        return self.history.get(track_id, [])

    def get_all_histories(self) -> Dict[int, List[TrackedObject]]:
        return self.history