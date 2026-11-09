import math
import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

# Download official model asset if not locally present
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmarker model asset...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# Fingertip landmark indices:
# 4: Thumb, 8: Index, 12: Middle, 16: Ring, 20: Pinky
FINGERTIP_IDS = [4, 8, 12, 16, 20]
PIP_IDS = [2, 6, 10, 14, 18]


def get_extended_fingertips(hand_landmarks, w, h):
    """Returns screen pixel coordinates for extended fingertips of a single hand."""
    extended_tips = []

    # Thumb extension check (distance from pinky knuckle landmark 17)
    thumb_tip = hand_landmarks[4]
    thumb_ip = hand_landmarks[3]
    pinky_mcp = hand_landmarks[17]

    d_tip = math.hypot(thumb_tip.x - pinky_mcp.x, thumb_tip.y - pinky_mcp.y)
    d_ip = math.hypot(thumb_ip.x - pinky_mcp.x, thumb_ip.y - pinky_mcp.y)
    if d_tip > d_ip:
        extended_tips.append((int(thumb_tip.x * w), int(thumb_tip.y * h)))

    # 4 Fingers extension check (Y-coordinate comparison)
    for tip_id, pip_id in zip(FINGERTIP_IDS[1:], PIP_IDS[1:]):
        tip = hand_landmarks[tip_id]
        pip = hand_landmarks[pip_id]
        if tip.y < pip.y:
            extended_tips.append((int(tip.x * w), int(tip.y * h)))

    return extended_tips


def sort_points_clockwise(pts):
    """Sorts points clockwise around their center to prevent self-intersecting polygon lines."""
    if len(pts) <= 2:
        return pts
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def main():
    cap = cv2.VideoCapture(0)

    # Initialize Ultralytics YOLOv8 model
    yolo_model = YOLO("yolov8n.pt")

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,  # Track up to 2 hands simultaneously
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=rgb_frame
            )
            frame_timestamp_ms = int(
                cv2.getTickCount() / cv2.getTickFrequency() * 1000
            )

            results = landmarker.detect_for_video(
                mp_image, frame_timestamp_ms
            )

            # Combined list to store extended fingertips from BOTH hands
            all_extended_tips = []

            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    # Collect extended fingertips for each hand
                    extended_tips = get_extended_fingertips(hand_landmarks, w, h)
                    all_extended_tips.extend(extended_tips)

                    # Highlight all fingertip joints
                    for tip_id in FINGERTIP_IDS:
                        lm = hand_landmarks[tip_id]
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)

            num_tips = len(all_extended_tips)
            detected_in_polygon = []

            # Draw multi-hand shape across all detected fingertips
            if num_tips == 2:
                # CIRCLE: Center at 1st fingertip, radius extending to 2nd fingertip across hands
                p1, p2 = all_extended_tips[0], all_extended_tips[1]
                radius = int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                cv2.circle(frame, p1, radius, (255, 100, 0), 2)

            elif num_tips == 3:
                # TRIANGLE: Spans 3 extended fingertips across both hands
                pts = np.array(all_extended_tips, np.int32)
                cv2.polylines(
                    frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2
                )

            elif num_tips >= 4:
                # POLYGON / QUADRILATERAL: Spans 4+ extended fingertips across both hands
                sorted_tips = sort_points_clockwise(all_extended_tips)
                pts = np.array(sorted_tips, np.int32)
                cv2.polylines(
                    frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2
                )

                # --- YOLO OBJECT DETECTION INSIDE POLYGON ---
                yolo_results = yolo_model(frame, verbose=False)[0]

                for box in yolo_results.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    class_name = yolo_model.names[cls_id]

                    # Skip person class to avoid detecting the user's hands/arms
                    if class_name == "person":
                        continue

                    # Bounding box center coordinates
                    box_cx = (x1 + x2) // 2
                    box_cy = (y1 + y2) // 2

                    # Test if object center lies inside the polygon
                    if cv2.pointPolygonTest(pts, (float(box_cx), float(box_cy)), False) >= 0:
                        detected_in_polygon.append(class_name)

                        # Highlight object inside polygon
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"{class_name} {conf:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )

            # HUD Display
            cv2.putText(
                frame,
                f"Multi-Hand Active Fingertips: {num_tips}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "2 Total Fingers -> Circle Across Hands",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 100, 0),
                1,
            )
            cv2.putText(
                frame,
                "3 Total Fingers -> Triangle Across Hands",
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
            cv2.putText(
                frame,
                "4+ Total Fingers -> Polygon Across Hands + Detect Object",
                (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )

            # Show target object text on screen if detected
            if detected_in_polygon:
                detected_text = ", ".join(set(detected_in_polygon))
                cv2.putText(
                    frame,
                    f"Object inside: {detected_text}",
                    (10, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

            cv2.imshow("Multi-Hand Shape Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
