"""
Uncalibrated ground-plane distance estimate.
Select the object's floor-contact pixel in the displayed image.
"""
from pathlib import Path
import math
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def estimate_distance(image, camera_height_m, vertical_fov_deg, pitch_down_deg, u, v):
    h, w = image.shape[:2]
    if not (0 < vertical_fov_deg < 180):
        raise ValueError("Vertical FOV must be between 0 and 180 degrees.")
    if camera_height_m <= 0:
        raise ValueError("Camera height must be positive.")

    # Approximate pinhole intrinsics from vertical FOV; assumes square pixels.
    fy = (h / 2.0) / math.tan(math.radians(vertical_fov_deg / 2.0))
    cy = (h - 1) / 2.0

    # Positive pitch_down means the camera optical axis points toward the floor.
    # Pixels below the principal point add downward ray angle.
    ray_offset_deg = math.degrees(math.atan((v - cy) / fy))
    depression_deg = pitch_down_deg + ray_offset_deg

    if depression_deg <= 0:
        raise ValueError(
            f"Selected ray does not point down toward the floor "
            f"(computed depression={depression_deg:.2f}°). Check the point/pitch."
        )
    if depression_deg >= 89.9:
        raise ValueError("Ray is too close to vertical; distance is numerically unstable.")

    distance_m = camera_height_m / math.tan(math.radians(depression_deg))
    return distance_m, depression_deg, ray_offset_deg


def main():
    print("\\nBlindAssist — uncalibrated distance trial\\n")
    raw_path = input("Image path (e.g. dataset/images/trial_01.jpg): ").strip().strip('"')
    image_path = Path(raw_path)
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"Could not open image: {image_path}")

    height = float(input("Camera lens height above floor (metres): "))
    fov = float(input("Approximate vertical FOV in degrees (check phone specs if known; otherwise use a provisional estimate): "))
    pitch = float(input("Camera downward pitch in degrees (0 = level; enter measured/estimated value): "))

    selected = []
    display = image.copy()
    cv2.putText(display, "Click the object's floor-contact point, then press ENTER",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected.clear()
            selected.append((x, y))

    cv2.namedWindow("Select floor-contact point", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Select floor-contact point", on_click)
    while True:
        frame = display.copy()
        if selected:
            cv2.circle(frame, selected[0], 7, (0, 0, 255), -1)
        cv2.imshow("Select floor-contact point", frame)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and selected:
            break
        if key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Cancelled.")
    cv2.destroyAllWindows()

    u, v = selected[0]
    try:
        distance, depression, offset = estimate_distance(
            image, height, fov, pitch, u, v
        )
    except ValueError as exc:
        raise SystemExit(str(exc))

    print("\\n--- Result ---")
    print(f"Selected pixel: ({u}, {v})")
    print(f"Ray depression angle: {depression:.2f} degrees")
    print(f"Estimated horizontal ground distance: {distance:.3f} m")
    actual = input("Actual tape-measured distance in metres (blank to skip): ").strip()
    if actual:
        actual = float(actual)
        error = distance - actual
        pct = abs(error) / actual * 100 if actual else float("nan")
        print(f"Signed error: {error:+.3f} m")
        print(f"Absolute percentage error: {pct:.1f}%")
    print("\\nExploratory result only: approximate FOV and manually entered pitch are not calibrated.")


if __name__ == "__main__":
    main()
