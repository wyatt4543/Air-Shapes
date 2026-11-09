import math
import os
import time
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

# Reference Pen Dimensions
PEN_LEN_CM = 14.5
PEN_LEN_IN = 5.70866

# Default wrist (Landmark 0) to Middle Finger MCP (Landmark 9) estimates
ref_dist_cm = 10.0      # cm (overwritten upon calibration)
ref_dist_in = 3.93701   # inches (overwritten upon calibration)

# Exponential Moving Average smoothing factor (0 < alpha <= 1)
# This accounts for micro-tremors of people's hands
EMA_ALPHA = 0.25

def calculate_3d_dist_px(lm1, lm2, w, h):
    """Calculates true 3D pixel distance compensating for hand tilt/rotation."""
    dx = (lm2.x - lm1.x) * w
    dy = (lm2.y - lm1.y) * h
    # MediaPipe scales normalized z similarly to x
    dz = (lm2.z - lm1.z) * w  
    return math.sqrt(dx * dx + dy * dy + dz * dz)

def get_extended_tips_with_depth(hand_landmarks, w, h, ref_dist_real, f_px):
    """Returns extended fingertips with local scale factor k and estimated depth Z."""
    extended_tips = []

    # Calculate 3D wrist-to-MCP distance (Landmark 0 to Landmark 9)
    dist_3d_px = calculate_3d_dist_px(hand_landmarks[0], hand_landmarks[9], w, h)

    if dist_3d_px > 0:
        k_local = ref_dist_real / dist_3d_px
        z_depth = (f_px * ref_dist_real) / dist_3d_px
    else:
        k_local = 0.0
        z_depth = 0.0

    # Thumb extension check (distance from pinky knuckle landmark 17)
    thumb_tip = hand_landmarks[4]
    thumb_ip = hand_landmarks[3]
    pinky_mcp = hand_landmarks[17]

    d_tip = math.hypot(thumb_tip.x - pinky_mcp.x, thumb_tip.y - pinky_mcp.y)
    d_ip = math.hypot(thumb_ip.x - pinky_mcp.x, thumb_ip.y - pinky_mcp.y)
    if d_tip > d_ip:
        pt = (int(thumb_tip.x * w), int(thumb_tip.y * h))
        extended_tips.append({"pt": pt, "k": k_local, "z": z_depth})

    # 4 Fingers extension check (Y-coordinate comparison)
    for tip_id, pip_id in zip(FINGERTIP_IDS[1:], PIP_IDS[1:]):
        tip = hand_landmarks[tip_id]
        pip = hand_landmarks[pip_id]
        if tip.y < pip.y:
            pt = (int(tip.x * w), int(tip.y * h))
            extended_tips.append({"pt": pt, "k": k_local, "z": z_depth})

    return extended_tips, z_depth, dist_3d_px


def sort_tips_clockwise(tips):
    """Sorts tip dictionaries clockwise around their center point."""
    if len(tips) <= 2:
        return tips
    cx = sum(t["pt"][0] for t in tips) / len(tips)
    cy = sum(t["pt"][1] for t in tips) / len(tips)
    return sorted(tips, key=lambda t: math.atan2(t["pt"][1] - cy, t["pt"][0] - cx))


def main():
    global ref_dist_cm, ref_dist_in
    
    cap = cv2.VideoCapture(0)

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,  # Track up to 2 hands simultaneously
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    # Unit Toggle State: True = cm, False = inches
    use_metric = True
    is_calibrated = False
    smoothed_area = None
    smoothed_depth = None

    # Countdown state variables
    calib_start_time = None
    COUNTDOWN_DURATION = 5.0  # seconds

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Approximate focal length in pixels for typical 60-degree FOV webcam
            f_px = 0.8 * w
            ref_real_dist = ref_dist_cm if use_metric else ref_dist_in

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            frame_timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)

            results = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

            # Combined list to store extended fingertips from BOTH hands
            all_tips = []
            hand_depths = []
            hand_mcp_px_list = []
            index_landmarks = []

            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    # Collect extended fingertips for each hand and their depths
                    tips, z_depth, mcp_3d_px = get_extended_tips_with_depth(
                        hand_landmarks, w, h, ref_real_dist, f_px
                    )
                    all_tips.extend(tips)
                    if z_depth > 0:
                        hand_depths.append(z_depth)
                    if mcp_3d_px > 0:
                        hand_mcp_px_list.append(mcp_3d_px)

                    # Store full 3D index fingertip landmark (landmark 8)
                    index_landmarks.append(hand_landmarks[8])

                    # Draw joint markers
                    for tip_id in FINGERTIP_IDS:
                        lm = hand_landmarks[tip_id]
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)

            # Check for calibration opportunity (2 index fingers detected)
            can_calibrate = len(index_landmarks) == 2 and len(hand_mcp_px_list) > 0
            pen_3d_px = 0.0

            if can_calibrate:
                # Compute 3D distance for pen calibration
                lm1, lm2 = index_landmarks[0], index_landmarks[1]
                pen_3d_px = calculate_3d_dist_px(lm1, lm2, w, h)
                
                p1 = (int(lm1.x * w), int(lm1.y * h))
                p2 = (int(lm2.x * w), int(lm2.y * h))
                cv2.line(frame, p1, p2, (0, 255, 0), 2, cv2.LINE_AA)

            # Handle Calibration Countdown Timer
            if calib_start_time is not None:
                elapsed = time.time() - calib_start_time
                remaining = COUNTDOWN_DURATION - elapsed

                if remaining > 0:
                    countdown_sec = math.ceil(remaining)
                    # Large countdown overlay on camera feed
                    cv2.putText(
                        frame,
                        f"HOLD PEN STEADY: {countdown_sec}s",
                        (w // 2 - 180, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 255),
                        3,
                        cv2.LINE_AA,
                    )
                else:
                    # 5 Seconds finished -> Execute 3D Calibration
                    if can_calibrate and pen_3d_px > 0:
                        avg_mcp_px = sum(hand_mcp_px_list) / len(hand_mcp_px_list)
                        target_pen_len = PEN_LEN_CM if use_metric else PEN_LEN_IN

                        calibrated_ref = avg_mcp_px * (target_pen_len / pen_3d_px)

                        if use_metric:
                            ref_dist_cm = calibrated_ref
                            ref_dist_in = ref_dist_cm / 2.54
                        else:
                            ref_dist_in = calibrated_ref
                            ref_dist_cm = ref_dist_in * 2.54

                        is_calibrated = True
                        smoothed_area = None
                        smoothed_depth = None
                        print(f"3D Calibration complete! Ref hand size: {ref_dist_cm:.2f} cm / {ref_dist_in:.2f} in")
                    else:
                        print("Calibration failed: Both hands were not tracked properly.")

                    calib_start_time = None

            # Smooth overall camera-to-object distance estimate Z
            if hand_depths:
                avg_z = sum(hand_depths) / len(hand_depths)
                smoothed_depth = (
                    avg_z if smoothed_depth is None
                    else (EMA_ALPHA * avg_z + (1 - EMA_ALPHA) * smoothed_depth)
                )
            else:
                smoothed_depth = 0.0

            unit_label = "cm" if use_metric else "in"
            area_label = "cm sq" if use_metric else "in sq"

            num_tips = len(all_tips)
            raw_area_real = 0.0

            # Draw multi-hand shape across all detected fingertips
            if num_tips == 2:
                # CIRCLE: Center at 1st fingertip, radius extending to 2nd fingertip across hands
                t1, t2 = all_tips[0], all_tips[1]
                p1, p2 = t1["pt"], t2["pt"]

                radius_px = int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                k_edge = (t1["k"] + t2["k"]) / 2.0
                radius_real = radius_px * k_edge

                cv2.circle(frame, p1, int(radius_px), (255, 100, 0), 2)

                # Line showing the radius and measurement text
                cv2.line(frame, p1, p2, (255, 255, 255), 2, cv2.LINE_AA)
                mid_x, mid_y = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                cv2.putText(
                    frame,
                    f"r: {radius_real:.1f} {unit_label}",
                    (mid_x, mid_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                # Circle Area
                raw_area_real = math.pi * (radius_real ** 2)

            elif num_tips == 3:
                # TRIANGLE: Spans 3 extended fingertips across both hands
                pts_px = np.array([t["pt"] for t in all_tips], np.int32)
                cv2.polylines(frame, [pts_px], isClosed=True, color=(0, 255, 0), thickness=2)

                # Display edge side lengths
                for i in range(3):
                    t_start, t_end = all_tips[i], all_tips[(i + 1) % 3]
                    p_start, p_end = t_start["pt"], t_end["pt"]
                    
                    side_px = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
                    k_edge = (t_start["k"] + t_end["k"]) / 2.0
                    side_real = side_px * k_edge

                    mid_x, mid_y = (p_start[0] + p_end[0]) // 2, (p_start[1] + p_end[1]) // 2
                    cv2.putText(
                        frame,
                        f"{side_real:.1f} {unit_label}",
                        (mid_x, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                # Triangle Area
                area_px = cv2.contourArea(pts_px)
                k_avg = sum(t["k"] for t in all_tips) / 3.0
                raw_area_real = area_px * (k_avg ** 2)

            elif num_tips >= 4:
                # POLYGON / QUADRILATERAL: Spans 4+ extended fingertips across both hands
                sorted_tips = sort_tips_clockwise(all_tips)
                pts_px = np.array([t["pt"] for t in sorted_tips], np.int32)
                cv2.polylines(frame, [pts_px], isClosed=True, color=(0, 0, 255), thickness=2)

                n = len(sorted_tips)
                # Display edge side lengths
                for i in range(n):
                    t_start, t_end = sorted_tips[i], sorted_tips[(i + 1) % n]
                    p_start, p_end = t_start["pt"], t_end["pt"]

                    side_px = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
                    k_edge = (t_start["k"] + t_end["k"]) / 2.0
                    side_real = side_px * k_edge

                    mid_x, mid_y = (p_start[0] + p_end[0]) // 2, (p_start[1] + p_end[1]) // 2
                    cv2.putText(
                        frame,
                        f"{side_real:.1f} {unit_label}",
                        (mid_x, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                # Polygon Area
                area_px = cv2.contourArea(pts_px)
                k_avg = sum(t["k"] for t in sorted_tips) / float(n)
                raw_area_real = area_px * (k_avg ** 2)

            # Apply Temporal Smoothing (EMA) to Area Output
            if num_tips >= 2:
                smoothed_area = (
                    raw_area_real if smoothed_area is None
                    else (EMA_ALPHA * raw_area_real + (1 - EMA_ALPHA) * smoothed_area)
                )
            else:
                smoothed_area = 0.0

            # HUD Window
            hud_frame = np.zeros((170, 480, 3), dtype=np.uint8)

            # HUD Display
            cv2.putText(
                hud_frame,
                f"Multi-Hand Active Fingertips: {num_tips}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                hud_frame,
                f"Object Area: {smoothed_area:.2f} {area_label}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                1,
            )
            cv2.putText(
                hud_frame,
                f"Est. Distance to Lens (Z): {smoothed_depth:.1f} {unit_label}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                1,
            )

            # Status display
            if calib_start_time is not None:
                calib_status = "CALIBRATING..."
                status_color = (0, 255, 255)
            elif is_calibrated:
                calib_status = "OK (3D CALIBRATED)"
                status_color = (0, 200, 255)
            else:
                calib_status = "DEFAULT"
                status_color = (0, 100, 255)
            
            cv2.putText(
                hud_frame,
                f"Calibrated Ref Size: {ref_real_dist:.2f} {unit_label} [{calib_status}]",
                (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                status_color,
                1,
            )
            cv2.putText(
                hud_frame,
                "[C] Start 5s Pen Calibration | [U] Toggle Units",
                (10, 135),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1,
            )
            cv2.putText(
                hud_frame,
                "[Q] Quit",
                (10, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1,
            )

            # Show the webcam and HUD
            cv2.imshow("Multi-Hand Shape Tracking", frame)
            cv2.imshow("HUD Dashboard", hud_frame)

            key = cv2.waitKey(1) & 0xFF

            # Press q to close the application
            if key == ord("q"):
                break

            # Press u to toggle the unit mode
            elif key == ord("u"):
                use_metric = not use_metric  # Toggle unit mode
                smoothed_area = None
                smoothed_depth = None

            # Press c to calibrate the distance measurements
            elif key == ord("c"):
                print("Starting 3D calibration in 5s... Hold pen steady between index fingers.")
                calib_start_time = time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
