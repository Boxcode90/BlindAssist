
import cv2
import time
import os
import torch
from ultralytics import YOLO

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

VIDEO = r"C:\CourseWork\4th Year\Project work\BlindAssistv2\data\test_videos\moving_cam_moving_scene.mp4"
MODEL_PATH = "yolo26n-pose.pt"

IMGSZ = 640
CONFIDENCE = 0.35

# Automatically select GPU if CUDA is available
DEVICE = 0 if torch.cuda.is_available() else "cpu"

print("=" * 50)
print("BLINDASSIST - YOLO26 POSE TEST")
print("=" * 50)

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Selected device: {DEVICE}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# --------------------------------------------------
# VALIDATE VIDEO
# --------------------------------------------------

print("\nChecking video...")

if not os.path.exists(VIDEO):
    raise FileNotFoundError(f"Video not found: {VIDEO}")

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
video_fps = cap.get(cv2.CAP_PROP_FPS)

print(f"Video opened successfully")
print(f"Total frames: {total_frames}")
print(f"Video FPS: {video_fps:.2f}")

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("\nLoading YOLO26n-Pose...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully")

# --------------------------------------------------
# PROCESS VIDEO
# --------------------------------------------------

frame_count = 0
total_detections = 0
start = time.perf_counter()

try:
    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=IMGSZ,
            conf=CONFIDENCE,
            device=DEVICE,
            verbose=False
        )

        result = results[0]

        if result.boxes is not None and result.keypoints is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            keypoints = result.keypoints.data.cpu().numpy()

            ids = (
                result.boxes.id.cpu().numpy()
                if result.boxes.id is not None
                else None
            )

            for i, box in enumerate(boxes):

                track_id = int(ids[i]) if ids is not None else -1

                # COCO keypoint indices:
                # 15 = left ankle
                # 16 = right ankle

                left_ankle = keypoints[i][15]
                right_ankle = keypoints[i][16]

                left_x, left_y, left_conf = left_ankle
                right_x, right_y, right_conf = right_ankle

                total_detections += 1

                # Print ankle coordinates only when confidence is sufficient
                if left_conf > 0.3 or right_conf > 0.3:

                    print(
                        f"Frame {frame_count} | "
                        f"ID={track_id} | "
                        f"Left ankle=({left_x:.1f}, {left_y:.1f}) "
                        f"[{left_conf:.2f}] | "
                        f"Right ankle=({right_x:.1f}, {right_y:.1f}) "
                        f"[{right_conf:.2f}]"
                    )

        # Draw bounding boxes and pose skeleton
        annotated = result.plot()

        cv2.imshow("BlindAssist - YOLO26 Pose", annotated)

        frame_count += 1

        if frame_count % 100 == 0:
            elapsed = time.perf_counter() - start
            current_fps = frame_count / elapsed

            print(
                f"\nProcessed {frame_count}/{total_frames} frames | "
                f"Processing FPS: {current_fps:.2f}\n"
            )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("\nProcessing interrupted by user.")

finally:
    elapsed = time.perf_counter() - start

    print("\n" + "=" * 50)
    print("PROCESSING SUMMARY")
    print("=" * 50)

    print(f"Frames processed: {frame_count}")
    print(f"Total detections: {total_detections}")
    print(f"Elapsed time: {elapsed:.2f} seconds")

    if elapsed > 0:
        print(f"Processing FPS: {frame_count / elapsed:.2f}")

    print("=" * 50)

    cap.release()
    cv2.destroyAllWindows()
