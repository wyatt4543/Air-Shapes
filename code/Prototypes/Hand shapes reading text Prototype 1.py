import math
import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
import pytesseract
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Specify tesseract path
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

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

    def clamp_pt(x_val, y_val):
        """Clamp coordinates within the frame dimensions."""
        return max(0, min(w - 1, int(x_val * w))), max(
            0, min(h - 1, int(y_val * h))
        )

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

    detected_text = ""
    frame_counter = 0

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            frame_counter += 1
            #frame = cv2.flip(frame, 1)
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

                # Perform OCR every 10 frames to avoid dropping video framerate
                if frame_counter % 10 == 0:
                    # 1. Create a binary mask matching image dimensions
                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(mask, [pts], 255)

                    # 2. Extract strictly the region inside the polygon
                    masked_frame = cv2.bitwise_and(frame, frame, mask=mask)

                    # 3. Crop bounding box around polygon safely clamped to frame limits
                    bx, by, bw, bh = cv2.boundingRect(pts)
                    bx, by = max(0, bx), max(0, by)
                    bw, bh = min(w - bx, bw), min(h - by, bh)

                    if bw > 0 and bh > 0:
                        polygon_roi = masked_frame[by : by + bh, bx : bx + bw]

                        # 4. Verify ROI is non-empty before OpenCV conversion
                        if polygon_roi is not None and polygon_roi.size > 0:
                            # 5. Preprocess ROI for Tesseract (Grayscale + Thresholding)
                            gray_roi = cv2.cvtColor(
                                polygon_roi, cv2.COLOR_BGR2GRAY
                            )
                            _, thresh_roi = cv2.threshold(
                                gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                            )

                            # 6. Extract text via Tesseract OCR
                            raw_text = pytesseract.image_to_string(
                                thresh_roi, config="--psm 6"
                            )
                            detected_text = raw_text.strip()

                            if detected_text:
                                print(f"[OCR Result]: {detected_text}")

                # Display detected text inside the polygon frame HUD
                if detected_text:
                    cv2.putText(
                        frame,
                        f"Text: {detected_text}",
                        (10, 125),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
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
                "4+ Total Fingers -> Polygon Across Hands",
                (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )

            cv2.imshow("Multi-Hand Shape Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
