from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect(self, frame):

        results = self.model(frame, verbose=False)

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append({
                    "class_id": class_id,
                    "class": result.names[class_id],
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2]
                })

        return detections