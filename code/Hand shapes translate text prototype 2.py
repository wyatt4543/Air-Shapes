import math
import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from paddleocr import PaddleOCR
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from deep_translator import MyMemoryTranslator
from PIL import Image, ImageDraw, ImageFont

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

# Standardized language list supported by both PaddleOCR & MyMemoryTranslator
COMMON_LANGUAGES = [
    {"name": "English", "paddle": "en", "trans": "en-US"},
    {"name": "Spanish", "paddle": "es", "trans": "es-ES"},
    {"name": "French", "paddle": "fr", "trans": "fr-FR"},
    {"name": "German", "paddle": "de", "trans": "de-DE"},
    {"name": "Italian", "paddle": "it", "trans": "it-IT"},
    {"name": "Portuguese", "paddle": "pt", "trans": "pt-PT"},
    {"name": "Chinese (Simplified)", "paddle": "ch", "trans": "zh-CN"},
    {"name": "Japanese", "paddle": "japan", "trans": "ja-JP"},
]

EXTENDED_LANGUAGES = [
    {"name": "Korean", "paddle": "korean", "trans": "ko-KR"},
    {"name": "Russian", "paddle": "ru", "trans": "ru-RU"},
    {"name": "Arabic", "paddle": "ar", "trans": "ar-SA"},
    {"name": "Hindi", "paddle": "hi", "trans": "hi-IN"},
    {"name": "Dutch", "paddle": "nl", "trans": "nl-NL"},
    {"name": "Polish", "paddle": "pl", "trans": "pl-PL"},
    {"name": "Turkish", "paddle": "tr", "trans": "tr-TR"},
    {"name": "Ukrainian", "paddle": "uk", "trans": "uk-UA"},
    {"name": "Vietnamese", "paddle": "vi", "trans": "vi-VN"},
]

def get_font(size=15):
    """Loads a TTF system font supporting Spanish/Unicode characters with fallback."""
    font_candidates = ["arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "calibri.ttf", "Arial.ttf"]
    for font_name in font_candidates:
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()

def prompt_language_selection(header_title, default_idx=1):
    """Displays a numbered menu for selecting a language, with a 'See More' option."""
    while True:
        print("\n" + "=" * 60)
        print(f"{header_title:^60}")
        print("=" * 60)
        
        # Page 1: Common Languages
        for idx, lang in enumerate(COMMON_LANGUAGES, start=1):
            print(f"  {idx:2d}. {lang['name']}")
        
        see_more_idx = len(COMMON_LANGUAGES) + 1
        print(f"  {see_more_idx:2d}. [ See More Languages ]")
        print("=" * 60)
        
        user_input = input(f"Select an option by number [Default: {default_idx}]: ").strip()
        
        if not user_input:
            user_input = str(default_idx)
            
        if user_input.isdigit():
            choice = int(user_input)
            
            # User chose a common language
            if 1 <= choice <= len(COMMON_LANGUAGES):
                return COMMON_LANGUAGES[choice - 1]
            
            # User requested "See More Languages"
            elif choice == see_more_idx:
                full_list = COMMON_LANGUAGES + EXTENDED_LANGUAGES
                full_title = f"{header_title} (FULL LIST)"
                while True:
                    print("\n" + "=" * 60)
                    print(f"{full_title:^60}")
                    print("=" * 60)
                    for idx, lang in enumerate(full_list, start=1):
                        print(f"  {idx:2d}. {lang['name']}")
                    print("=" * 60)
                    
                    sub_input = input("Select a language by number: ").strip()
                    if sub_input.isdigit():
                        sub_choice = int(sub_input)
                        if 1 <= sub_choice <= len(full_list):
                            return full_list[sub_choice - 1]
                    print("Invalid selection. Please enter a valid number from the list.")
        
        print("Invalid selection. Please try again.")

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

def wrap_text(text, max_width, font, draw):
    """Wraps text into multiple lines using PIL font metrics."""
    if not text:
        return []
    words = text.split(" ")
    lines = []
    current_line = []
    
    for word in words:
        test_line = " ".join(current_line + [word])
        bbox = draw.textbbox((0, 0), test_line, font=font)
        w = bbox[2] - bbox[0]
        if w <= max_width:
            current_line.append(word)
        else:
            if current_line:
                lines.append(" ".join(current_line))
                current_line = [word]
            else:
                lines.append(word)
                current_line = []
    if current_line:
        lines.append(" ".join(current_line))
    return lines

def create_text_hud(detected_text, translated_text, source_lang, target_lang, width=480):
    """Creates a dedicated dynamic HUD image for detected and translated text supporting Spanish & UTF-8 characters via PIL."""
    header_font = get_font(15)
    body_font = get_font(14)
    line_height = 20
    padding = 12

    # Dummy canvas for text width measurement
    dummy_img = Image.new("RGB", (width, 100))
    dummy_draw = ImageDraw.Draw(dummy_img)

    det_header = f"Detected Text ({source_lang['name']}):"
    trans_header = f"Translated Text ({target_lang['name']}):"

    # Default state when no text has been captured yet
    if not detected_text and not translated_text:
        img = Image.new("RGB", (width, 80), color=(0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.text((padding, 15), "TEXT OUTPUT HUD", font=header_font, fill=(255, 255, 255))
        draw.text((padding, 45), "Waiting for polygon text detection...", font=body_font, fill=(150, 150, 150))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    det_lines = wrap_text(detected_text, width - 2 * padding, body_font, dummy_draw)
    trans_lines = wrap_text(translated_text, width - 2 * padding, body_font, dummy_draw)

    # Dynamic height calculation to fit all lines cleanly
    total_text_rows = 2 + max(1, len(det_lines)) + max(1, len(trans_lines))
    needed_height = padding * 2 + (total_text_rows * line_height) + 15
    hud_height = max(120, needed_height)

    img = Image.new("RGB", (width, hud_height), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)

    y = padding + 5

    # 1. Detected Text Section (Yellow)
    draw.text((padding, y), det_header, font=header_font, fill=(200, 200, 200))
    y += line_height
    for line in det_lines:
        draw.text((padding + 10, y), line, font=body_font, fill=(255, 255, 0))
        y += line_height

    y += 10  # Spacing between sections

    # 2. Translated Text Section (Lime Green)
    draw.text((padding, y), trans_header, font=header_font, fill=(200, 200, 200))
    y += line_height
    for line in trans_lines:
        draw.text((padding + 10, y), line, font=body_font, fill=(0, 255, 0))
        y += line_height

    # Convert PIL Image back to OpenCV BGR matrix
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def main():
    # Set source (OCR/Original text) and target (Translation output) languages interactively
    source_lang = prompt_language_selection("SOURCE LANGUAGE (Text to Detect)", default_idx=1)
    target_lang = prompt_language_selection("TARGET LANGUAGE (Text to Translate To)", default_idx=2)
    
    print(f"\n[Config] Source Language: {source_lang['name']} (OCR: '{source_lang['paddle']}', Trans: '{source_lang['trans']}')")
    print(f"[Config] Target Language: {target_lang['name']} (Trans: '{target_lang['trans']}')\n")

    # Initialize PaddleOCR with user-selected source language
    ocr = PaddleOCR(use_textline_orientation=True, lang=source_lang["paddle"], enable_mkldnn=False)

    # Initialize translator with user-selected source and target languages
    translator = MyMemoryTranslator(source=source_lang["trans"], target=target_lang["trans"])
    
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
    translated_text = ""
    frame_counter = 0

    # Cache and throttling trackers
    translation_cache = {}
    last_translation_time = 0.0
    MIN_TRANSLATE_INTERVAL = 2.0  # Minimum 2 seconds between network calls

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            frame_counter += 1

            # Save a clean frame BEFORE drawing fingertips, HUD, or polylines
            clean_frame = frame.copy()
            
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

                # Perform OCR every 15 frames reduce redundant processing
                if frame_counter % 15 == 0:
                    # 1. Calculate bounding box directly around fingertip points
                    bx, by, bw, bh = cv2.boundingRect(pts)
                    margin = 10
                    bx, by = max(0, bx - margin), max(0, by - margin)
                    bw, bh = min(w - bx, bw + 2 * margin), min(h - by, bh + 2 * margin)

                    if bw > 30 and bh > 30:
                       # Crop directly from clean_frame without filling polygon with white.
                       # This prevents sharp mask edges from being misidentified as text boundaries.
                       polygon_roi = clean_frame[by : by + bh, bx : bx + bw]

                       # 2. Upscale small ROI crops to help PaddleOCR process webcam text
                       if bh < 100 or bw < 100:
                            polygon_roi = cv2.resize(polygon_roi, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

                       # Save snapshot of what the OCR sees in prototype directory
                       cv2.imwrite("ocr_snapshot.png", polygon_roi)

                       # 3. Use modern ocr.predict() to predict the text in the ROI
                       ocr_results = ocr.predict(polygon_roi)

                       lines = []
                       if ocr_results:
                           for res in ocr_results:
                               # Handle PaddleOCR 3.x Result/Dict output format
                               if hasattr(res, "get") or isinstance(res, dict):
                                   texts = res.get("rec_texts", res.get("rec_text", []))
                                   scores = res.get("rec_scores", res.get("rec_score", []))
                                   for text, confidence in zip(texts, scores):
                                       clean_text = str(text).strip()
                                       if confidence > 0.65 and len(clean_text) > 1:
                                           lines.append(clean_text)
                                            
                               # Fallback parser for legacy list/tuple format
                               elif isinstance(res, (list, tuple)):
                                   for line in res:
                                       if line and len(line) >= 2 and isinstance(line[1], (tuple, list)):
                                           text, confidence = line[1][0], line[1][1]
                                           clean_text = str(text).strip()
                                           if confidence > 0.65 and len(clean_text) > 1:
                                               lines.append(clean_text)

                       current_detected = " ".join(lines).strip()

                       if current_detected:
                           detected_text = current_detected
                           curr_time = time.time()

                           # 1. Use cached result if available
                           if detected_text in translation_cache:
                               translated_text = translation_cache[detected_text]
                           # 2. Throttle network requests
                           elif (curr_time - last_translation_time) >= MIN_TRANSLATE_INTERVAL:
                               try:
                                   translated_text = translator.translate(detected_text)
                                   translation_cache[detected_text] = translated_text
                                   last_translation_time = curr_time
                               except Exception as e:
                                   print(f"[Translation API Error]: {e}")
                                   translated_text = detected_text

                               print(f"[PaddleOCR Result ({source_lang['name']})]: {detected_text}")
                               print(f"[Translated ({target_lang['name']})]: {translated_text}")

            # Control HUD Display
            hud_frame = np.zeros((140, 450, 3), dtype=np.uint8)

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
                "2 Total Fingers -> Circle Across Hands",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 100, 0),
                1,
            )
            cv2.putText(
                hud_frame,
                "3 Total Fingers -> Triangle Across Hands",
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
            cv2.putText(
                hud_frame,
                "4+ Total Fingers -> Polygon Across Hands",
                (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )
            cv2.putText(
                hud_frame,
                "[L] Change Languages | [Q] Quit",
                (10, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (200, 200, 200),
                1,
            )

            # Create the detected and translated text HUD frame
            text_hud_frame = create_text_hud(detected_text, translated_text, source_lang, target_lang)

            # Show the webcam and both HUDs
            cv2.imshow("Multi-Hand Shape Tracking", frame)
            cv2.imshow("HUD Dashboard", hud_frame)
            cv2.imshow("Text Output HUD", text_hud_frame)

            key = cv2.waitKey(1) & 0xFF
            # Press q to close the application
            if key == ord("q"):
                break

            # Press l to change language at any point during runtime
            elif key == ord("l"):
                cv2.destroyAllWindows()
                print("\n[Pause] Changing Language Configuration...")
                source_lang = prompt_language_selection("SOURCE LANGUAGE (Text to Detect)", default_idx=1)
                target_lang = prompt_language_selection("TARGET LANGUAGE (Text to Translate To)", default_idx=2)
                
                print(f"\n[Config Updated] Source Language: {source_lang['name']}")
                print(f"[Config Updated] Target Language: {target_lang['name']}\n")

                # Re-initialize PaddleOCR and Translator with new languages
                ocr = PaddleOCR(use_textline_orientation=True, lang=source_lang["paddle"], enable_mkldnn=False)
                translator = MyMemoryTranslator(source=source_lang["trans"], target=target_lang["trans"])
                
                # Clear translation cache and active text outputs
                translation_cache.clear()
                detected_text = ""
                translated_text = ""

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
