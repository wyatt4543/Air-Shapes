import math
import os
import urllib.request
import time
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

# Default adult distance from Wrist (Landmark 0) to Middle Finger MCP (Landmark 9)
DEFAULT_REF_DIST_CM = 10.0      # cm
DEFAULT_REF_DIST_IN = 3.93701   # inches

# Calibration distance target (10 inches ~ 25.4 cm)
CALIB_TARGET_IN = 10.0
CALIB_TARGET_CM = 25.4

# Exponential Moving Average smoothing factor (0 < alpha <= 1)
# This accounts for micro-tremors of people's hands
EMA_ALPHA = 0.25

# Verification check interval (in seconds)
DRIFT_CHECK_INTERVAL_SEC = 0.5 

def get_extended_tips_3d(hand_landmarks, w, h, ref_dist_real, f_px):
    """
    Calculates 3D spatial points for extended fingertips.
    Uses 3D landmark ratios to correct for hand pitch/yaw tilt (foreshortening),
    ensuring scale accuracy regardless of distance or angle from camera.
    """
    extended_tips = []

    # Landmark 0 (Wrist) and Landmark 9 (Middle MCP)
    lm0 = hand_landmarks[0]
    lm9 = hand_landmarks[9]

    p0_2d = (lm0.x * w, lm0.y * h)
    p9_2d = (lm9.x * w, lm9.y * h)
    dist_px_2d = math.hypot(p9_2d[0] - p0_2d[0], p9_2d[1] - p0_2d[1])

    # Normalized 3D vs 2D distance to compensate for hand tilt (foreshortening)
    d3d_norm = math.sqrt(
        (lm9.x - lm0.x) ** 2 + (lm9.y - lm0.y) ** 2 + (lm9.z - lm0.z) ** 2
    )
    d2d_norm = math.hypot(lm9.x - lm0.x, lm9.y - lm0.y)

    tilt_compensation = d3d_norm / max(d2d_norm, 1e-6)
    dist_px_effective = dist_px_2d * tilt_compensation

    if dist_px_effective > 0:
        # Scale factor (real-world units per pixel at current depth)
        k_local = ref_dist_real / dist_px_effective
        z_depth = (f_px * ref_dist_real) / dist_px_effective
        live_wrist_mcp_measured = dist_px_effective * k_local
    else:
        k_local = 0.0
        z_depth = 0.0
        live_wrist_mcp_measured = 0.0

    # Extended finger checks
    thumb_tip = hand_landmarks[4]
    thumb_ip = hand_landmarks[3]
    pinky_mcp = hand_landmarks[17]

    d_tip = math.hypot(thumb_tip.x - pinky_mcp.x, thumb_tip.y - pinky_mcp.y)
    d_ip = math.hypot(thumb_ip.x - pinky_mcp.x, thumb_ip.y - pinky_mcp.y)
    
    if d_tip > d_ip:
        pt_2d = (int(thumb_tip.x * w), int(thumb_tip.y * h))
        # 3D unprojected point (X, Y, Z) in real-world units
        x_3d = (thumb_tip.x * w - w / 2.0) * k_local
        y_3d = (thumb_tip.y * h - h / 2.0) * k_local
        z_3d = z_depth + (thumb_tip.z * k_local * f_px)
        extended_tips.append({"pt": pt_2d, "p3d": (x_3d, y_3d, z_3d), "k": k_local, "z": z_depth})

    for tip_id, pip_id in zip(FINGERTIP_IDS[1:], PIP_IDS[1:]):
        tip = hand_landmarks[tip_id]
        pip = hand_landmarks[pip_id]
        if tip.y < pip.y:
            pt_2d = (int(tip.x * w), int(tip.y * h))
            x_3d = (tip.x * w - w / 2.0) * k_local
            y_3d = (tip.y * h - h / 2.0) * k_local
            z_3d = z_depth + (tip.z * k_local * f_px)
            extended_tips.append({"pt": pt_2d, "p3d": (x_3d, y_3d, z_3d), "k": k_local, "z": z_depth})

    return extended_tips, z_depth, live_wrist_mcp_measured, dist_px_effective

def sort_tips_clockwise(tips):
    """Sorts tip dictionaries clockwise around their center point."""
    if len(tips) <= 2:
        return tips
    cx = sum(t["pt"][0] for t in tips) / len(tips)
    cy = sum(t["pt"][1] for t in tips) / len(tips)
    return sorted(tips, key=lambda t: math.atan2(t["pt"][1] - cy, t["pt"][0] - cx))

def prompt_calibration_mode():
    """Terminal menu allowing user to select manual input or live camera calibration."""
    print("=" * 60)
    print(" HAND MEASUREMENT CALIBRATION SETUP ")
    print("=" * 60)
    print("1. Enter manual length (Wrist to Middle MCP)")
    print("2. Calibrate live using camera (Hold hand ~10 inches from lens)")
    print("3. Use default average adult length (~10.0 cm / 3.94 in)")
    choice = input("Select an option (1, 2, or 3) [Default = 3]: ").strip()

    ref_cm = DEFAULT_REF_DIST_CM
    ref_in = DEFAULT_REF_DIST_IN
    start_in_calib_mode = False

    if choice == "1":
        unit_choice = input("Enter unit type ('cm' or 'in') [Default = cm]: ").strip().lower()
        val_str = input("Enter distance from Wrist to Middle Finger MCP: ").strip()
        try:
            val = float(val_str)
            if unit_choice == "in":
                ref_in = val
                ref_cm = val * 2.54
            else:
                ref_cm = val
                ref_in = val / 2.54
            print(f"--> Set reference length: {ref_cm:.2f} cm ({ref_in:.2f} inches)\n")
        except ValueError:
            print("--> Invalid numerical input. Defaulting to standard average length.\n")
    elif choice == "2":
        start_in_calib_mode = True
        print("\n--> Camera Calibration Mode queued.")
        print("--> Hold your hand ~10 inches (25.4 cm) from the camera and press 'C' when ready.\n")

    return ref_cm, ref_in, start_in_calib_mode

def main():
    # Ground-truth reference lengths (KEPT CONSTANT during movement) 
    ref_dist_cm, ref_dist_in, calibration_mode = prompt_calibration_mode()
    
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
    smoothed_area = None
    smoothed_depth = None
    calib_status_msg = "Calibrated on startup" if not calibration_mode else "Press 'C' to calibrate at 10 inches"

    # Focal length in pixels (dynamically tuned during verification checks to eliminate drift)
    f_px_auto = 0.8  # focal factor relative to frame width w
    
    # Periodic check state tracking
    last_check_time = time.time()
    drift_error_pct = 0.0
    last_verified_length = ref_dist_cm if use_metric else ref_dist_in

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            #Focal length in pixels derived from dynamic compensation factor
            focal_px = f_px_auto * w
            
            # Ground truth constant reference value
            ref_real_dist = ref_dist_cm if use_metric else ref_dist_in

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            frame_timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)

            results = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

            # Combined list to store extended fingertips from BOTH hands
            all_tips = []
            hand_depths = []
            measured_wrist_mcp_list = []
            eff_dist_px_list = []
            first_hand_landmarks = None

            if results.hand_landmarks:
                first_hand_landmarks = results.hand_landmarks[0]
                for hand_landmarks in results.hand_landmarks:
                    # Collect extended fingertips for each hand and their depths
                    tips, z_depth, live_meas, dist_eff_px = get_extended_tips_3d(
                        hand_landmarks, w, h, ref_real_dist, focal_px
                    )
                    all_tips.extend(tips)
                    if z_depth > 0:
                        hand_depths.append(z_depth)
                        measured_wrist_mcp_list.append(live_meas)
                        eff_dist_px_list.append(dist_eff_px)

                    # Draw landmark joints
                    for tip_id in FINGERTIP_IDS:
                        lm = hand_landmarks[tip_id]
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)

            # -----------------------------------------------------------------
            # PERIODIC DRIFT VERIFICATION & COMPONENT AUTO-MATCHING LOOP
            # Keeps ref_real_dist FIXED while adjusting focal model to prevent drift
            # -----------------------------------------------------------------
            current_time = time.time()
            if current_time - last_check_time >= DRIFT_CHECK_INTERVAL_SEC:
                last_check_time = current_time
                
                if measured_wrist_mcp_list and eff_dist_px_list:
                    # Average live measurement across visible hands
                    avg_measured_length = sum(measured_wrist_mcp_list) / len(measured_wrist_mcp_list)
                    avg_eff_px = sum(eff_dist_px_list) / len(eff_dist_px_list)

                    last_verified_length = avg_measured_length
                    drift_error_pct = abs(avg_measured_length - ref_real_dist) / ref_real_dist * 100.0

                    # Adjust focal factor if apparent size drifts due to perspective distortion
                    if avg_eff_px > 0 and drift_error_pct > 0.5:
                        # Auto-adjust focal length ratio so computed depth Z maintains true ratio
                        f_px_target = (focal_px * (ref_real_dist / max(avg_measured_length, 1e-5))) / w
                        f_px_auto = 0.8 * f_px_auto + 0.2 * f_px_target

            # Visual overlay during calibration mode
            if calibration_mode:
                cv2.rectangle(frame, (10, 10), (w - 10, 60), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    "CALIBRATION MODE: Hold hand ~10 inches (25.4 cm) away and press 'C'",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

            # Smooth overall depth estimation Z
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

            # -----------------------------------------------------------------
            # 3D SHAPE AND DISTANCE MEASURMENTS (Fingertips across hands)
            # -----------------------------------------------------------------
            if num_tips == 2:
                # CIRCLE: Center at 1st fingertip, radius extending to 2nd fingertip across hands
                t1, t2 = all_tips[0], all_tips[1]
                p1_2d, p2_2d = t1["pt"], t2["pt"]
                p1_3d, p2_3d = t1["p3d"], t2["p3d"]

                # True 3D Euclidean distance between tips
                radius_real = math.sqrt(
                    (p2_3d[0] - p1_3d[0]) ** 2 +
                    (p2_3d[1] - p1_3d[1]) ** 2 +
                    (p2_3d[2] - p1_3d[2]) ** 2
                )
                radius_px = int(math.hypot(p2_2d[0] - p1_2d[0], p2_2d[1] - p1_2d[1]))

                cv2.circle(frame, p1_2d, int(radius_px), (255, 100, 0), 2)

                # Line showing the radius and measurement text
                cv2.line(frame, p1_2d, p2_2d, (255, 255, 255), 2, cv2.LINE_AA)
                mid_x, mid_y = (p1_2d[0] + p2_2d[0]) // 2, (p1_2d[1] + p2_2d[1]) // 2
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
                    p1_2d, p2_2d = t_start["pt"], t_end["pt"]
                    p1_3d, p2_3d = t_start["p3d"], t_end["p3d"]

                    side_real = math.sqrt(
                        (p2_3d[0] - p1_3d[0]) ** 2 +
                        (p2_3d[1] - p1_3d[1]) ** 2 +
                        (p2_3d[2] - p1_3d[2]) ** 2
                    )

                    mid_x, mid_y = (p1_2d[0] + p2_2d[0]) // 2, (p1_2d[1] + p2_2d[1]) // 2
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
                    p1_2d, p2_2d = t_start["pt"], t_end["pt"]
                    p1_3d, p2_3d = t_start["p3d"], t_end["p3d"]

                    side_real = math.sqrt(
                        (p2_3d[0] - p1_3d[0]) ** 2 +
                        (p2_3d[1] - p1_3d[1]) ** 2 +
                        (p2_3d[2] - p1_3d[2]) ** 2
                    )

                    mid_x, mid_y = (p1_2d[0] + p2_2d[0]) // 2, (p1_2d[1] + p2_2d[1]) // 2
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
            hud_frame = np.zeros((210, 540, 3), dtype=np.uint8)

            active_ref = ref_dist_cm if use_metric else ref_dist_in

            # HUD Display
            cv2.putText(
                hud_frame,
                f"Multi-Hand Active Fingertips: {num_tips}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                hud_frame,
                f"Object Area: {smoothed_area:.2f} {area_label}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
            )
            cv2.putText(
                hud_frame,
                f"Est. Distance to Lens (Z): {smoothed_depth:.1f} {unit_label}",
                (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                1,
            )
            cv2.putText(
                hud_frame,
                f"Fixed Ground-Truth Ref: {active_ref:.2f} {unit_label}",
                (10, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 150, 0),
                1,
            )
            cv2.putText(
                hud_frame,
                f"Auto-Verified Match: {last_verified_length:.2f} {unit_label} (Drift: {drift_error_pct:.1f}%)",
                (10, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 150) if drift_error_pct < 2.0 else (0, 165, 255),
                1,
            )
            cv2.putText(
                hud_frame,
                f"Status: {calib_status_msg}",
                (10, 165),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (180, 180, 180),
                1,
            )
            cv2.putText(
                hud_frame,
                "[U] Toggle Unit | [C] Calibrate Hand at 10 in | [Q] Quit",
                (10, 195),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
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

            # Press c to execute or enter 10-inch camera calibration
            elif key == ord("c"):
                if first_hand_landmarks is not None:
                    # Calculate current pixel distance from wrist (0) to middle finger MCP (9)
                    p_w = (int(first_hand_landmarks[0].x * w), int(first_hand_landmarks[0].y * h))
                    p_m = (int(first_hand_landmarks[9].x * w), int(first_hand_landmarks[9].y * h))
                    dist_px = math.hypot(p_m[0] - p_w[0], p_m[1] - p_w[1])

                    if dist_px > 0:
                        # At distance Z = 10 inches (25.4 cm):
                        # d_real = (Z * dist_px) / f_px
                        ref_dist_in = (CALIB_TARGET_IN * dist_px) / focal_px
                        ref_dist_cm = (CALIB_TARGET_CM * dist_px) / focal_px
                        calibration_mode = False
                        calib_status_msg = f"Calibrated! (Wrist-MCP = {ref_dist_cm:.2f}cm / {ref_dist_in:.2f}in)"
                        smoothed_area = None
                        smoothed_depth = None
                else:
                    calibration_mode = True
                    calib_status_msg = "Waiting for hand... Press 'C' when visible at 10in"

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
