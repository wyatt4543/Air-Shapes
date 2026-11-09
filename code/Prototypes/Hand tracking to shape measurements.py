import math
import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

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
            current_area = 0

            # Draw multi-hand shape across all detected fingertips
            if num_tips == 2:
                # CIRCLE: Center at 1st fingertip, radius extending to 2nd fingertip across hands
                p1, p2 = all_extended_tips[0], all_extended_tips[1]
                radius = int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                cv2.circle(frame, p1, radius, (255, 100, 0), 2)

                # Line showing the radius and measurement text
                cv2.line(frame, p1, p2, (255, 255, 255), 2, cv2.LINE_AA)
                mid_x, mid_y = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                cv2.putText(
                    frame,
                    f"r: {int(radius)} px",
                    (mid_x, mid_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                # Circle Area
                current_area = math.pi * (radius ** 2)
                cv2.putText(
                    frame,
                    f"Area: {int(current_area)} px sq",
                    (p1[0] - 50, p1[1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            elif num_tips == 3:
                # TRIANGLE: Spans 3 extended fingertips across both hands
                pts = np.array(all_extended_tips, np.int32)
                cv2.polylines(
                    frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2
                )

                # Display edge side lengths
                for i in range(3):
                    p_start = all_extended_tips[i]
                    p_end = all_extended_tips[(i + 1) % 3]
                    side_len = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
                    mid_x, mid_y = (p_start[0] + p_end[0]) // 2, (p_start[1] + p_end[1]) // 2
                    cv2.putText(
                        frame,
                        f"{int(side_len)} px",
                        (mid_x, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                # Triangle Area
                current_area = cv2.contourArea(pts)
                cx = int(sum(p[0] for p in all_extended_tips) / 3)
                cy = int(sum(p[1] for p in all_extended_tips) / 3)
                cv2.putText(
                    frame,
                    f"Area: {int(current_area)} px sq",
                    (cx - 50, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            elif num_tips >= 4:
                # POLYGON / QUADRILATERAL: Spans 4+ extended fingertips across both hands
                sorted_tips = sort_points_clockwise(all_extended_tips)
                pts = np.array(sorted_tips, np.int32)
                cv2.polylines(
                    frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2
                )

                n = len(sorted_tips)
                # Display edge side lengths
                for i in range(n):
                    p_start = sorted_tips[i]
                    p_end = sorted_tips[(i + 1) % n]
                    side_len = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
                    mid_x, mid_y = (p_start[0] + p_end[0]) // 2, (p_start[1] + p_end[1]) // 2
                    cv2.putText(
                        frame,
                        f"{int(side_len)} px",
                        (mid_x, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                # Polygon Area
                current_area = cv2.contourArea(pts)
                cx = int(sum(p[0] for p in sorted_tips) / n)
                cy = int(sum(p[1] for p in sorted_tips) / n)
                cv2.putText(
                    frame,
                    f"Area: {int(current_area)} px sq",
                    (cx - 50, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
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
                f"Active Shape Area: {int(current_area)} px sq",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )

            cv2.imshow("Multi-Hand Shape Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
