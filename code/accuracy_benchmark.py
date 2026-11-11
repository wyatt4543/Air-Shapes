import os
import time
import math
import difflib
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# Imports matching the existing prototypes
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from paddleocr import PaddleOCR
from deep_translator import MyMemoryTranslator


# =====================================================================
# UTILITY FUNCTIONS: ACCURACY METRICS
# =====================================================================

def levenshtein_distance(s1: str, s2: str) -> int:
    """Computes Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def calculate_character_accuracy(pred: str, gt: str) -> float:
    """
    Calculates Character Accuracy % using normalized Levenshtein distance:
    Accuracy % = max(0, 1 - (EditDistance / GroundTruthLength)) * 100
    """
    pred_clean = pred.strip()
    gt_clean = gt.strip()

    if not gt_clean and not pred_clean:
        return 100.0
    if not gt_clean:
        return 0.0

    edit_dist = levenshtein_distance(pred_clean, gt_clean)
    accuracy = max(0.0, 1.0 - (edit_dist / max(len(gt_clean), 1))) * 100.0
    return accuracy


def calculate_string_similarity(pred: str, gt: str) -> float:
    """Calculates fuzzy string matching similarity percentage."""
    return difflib.SequenceMatcher(None, pred.strip().lower(), gt.strip().lower()).ratio() * 100.0


def calculate_measurement_accuracy(measured: float, ground_truth: float) -> float:
    """
    Calculates physical measurement accuracy % based on relative error:
    Accuracy % = max(0, 100 - (|measured - ground_truth| / ground_truth * 100))
    """
    if ground_truth <= 0:
        return 0.0
    relative_error = abs(measured - ground_truth) / ground_truth
    return max(0.0, (1.0 - relative_error) * 100.0)


# =====================================================================
# 1. PADDLEOCR ACCURACY BENCHMARK
# =====================================================================

def generate_ocr_test_image(text: str, width=400, height=100) -> np.ndarray:
    """Generates a synthetic image containing test text rendered on a realistic background."""
    img = Image.new("RGB", (width, height), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except OSError:
        font = ImageFont.load_default()

    draw.text((20, 30), text, fill=(10, 10, 10), font=font)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def benchmark_paddleocr(lang="en"):
    """Evaluates stock PaddleOCR accuracy against known ground-truth text samples."""
    print("\n" + "=" * 60)
    print(" 1. BENCHMARKING PADDLEOCR ACCURACY ")
    print("=" * 60)

    ocr = PaddleOCR(use_textline_orientation=True, lang=lang, enable_mkldnn=False)

    test_samples = [
        "HELLO WORLD",
        "PADDLE OCR TEST 2026",
        "OPEN CV IMAGE RECOGNITION",
        "ACCURACY TEST COMPLETE",
        "1234567890",
    ]

    char_accuracies = []
    exact_matches = 0

    for idx, gt_text in enumerate(test_samples, start=1):
        img_np = generate_ocr_test_image(gt_text)
        
        # Inference using PaddleOCR predict
        ocr_results = ocr.predict(img_np)
        detected_text = ""

        if ocr_results:
            lines = []
            for res in ocr_results:
                if hasattr(res, "get") or isinstance(res, dict):
                    texts = res.get("rec_texts", res.get("rec_text", []))
                    scores = res.get("rec_scores", res.get("rec_score", []))
                    for text, conf in zip(texts, scores):
                        if conf > 0.5:
                            lines.append(str(text).strip())
                elif isinstance(res, (list, tuple)):
                    for line in res:
                        if line and len(line) >= 2 and isinstance(line[1], (tuple, list)):
                            text, conf = line[1][0], line[1][1]
                            if conf > 0.5:
                                lines.append(str(text).strip())
            detected_text = " ".join(lines).strip()

        char_acc = calculate_character_accuracy(detected_text, gt_text)
        char_accuracies.append(char_acc)

        if detected_text.strip().upper() == gt_text.strip().upper():
            exact_matches += 1

        print(f" Sample {idx}: GT='{gt_text}' | Pred='{detected_text}' | Accuracy={char_acc:.2f}%")

    avg_char_acc = float(np.mean(char_accuracies))
    exact_match_pct = (exact_matches / len(test_samples)) * 100.0

    print(f"\n --> Average Character Accuracy: {avg_char_acc:.2f}%")
    print(f" --> Exact Match Rate:           {exact_match_pct:.2f}%")

    return {
        "char_accuracy": avg_char_acc,
        "exact_match_rate": exact_match_pct,
    }


# =====================================================================
# 2. MEDIAPIPE HAND LANDMARKER BENCHMARK
# =====================================================================

def benchmark_mediapipe(model_path="hand_landmarker.task", video_filename="MediaPipe Benchmark Video.mp4"):
    """
    Evaluates stock MediaPipe Hand Landmarker accuracy:
    1. Detection Rate %: Success rate in detecting expected hands across test frames.
    2. Landmark Distance Accuracy %: Spatial consistency of landmark positioning vs reference scale.
    """
    print("\n" + "=" * 60)
    print(" 2. BENCHMARKING MEDIAPIPE HAND LANDMARKER ACCURACY ")
    print("=" * 60)

    # 1. Download model asset if missing
    if not os.path.exists(model_path):
        print(f" Error: Model file '{model_path}' not found. Downloading...")
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        urllib.request.urlretrieve(url, model_path)

    # 2. Check if the benchmark video exists in the working directory
    if not os.path.exists(video_filename):
        print(f" Error: Video file '{video_filename}' not found in the current folder.")
        return {"detection_rate": 0.0, "spatial_accuracy": 0.0}

    # 3. Configure MediaPipe for VIDEO running mode
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
    )

    image_paths = []
    if test_image_dir and os.path.exists(test_image_dir):
        image_paths = [
            os.path.join(test_image_dir, f)
            for f in os.listdir(test_image_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        if image_paths:
            print(f" Found {len(image_paths)} custom test images in '{test_image_dir}'.")
            detected_count = 0
            measurement_accuracies = []

            for img_path in image_paths:
                mp_img = mp.Image.create_from_file(img_path)
                results = landmarker.detect(mp_img)

                if results.hand_landmarks and len(results.hand_landmarks) > 0:
                    detected_count += 1
                    # Ground truth wrist-to-middle-MCP reference comparison
                    lm = results.hand_landmarks[0]
                    p0 = np.array([lm[0].x, lm[0].y, lm[0].z])
                    p9 = np.array([lm[9].x, lm[9].y, lm[9].z])
                    dist_3d = np.linalg.norm(p0 - p9)

                    # Theoretical expected normalized distance ~ 0.25-0.35 in standard hand frame
                    expected_norm_dist = 0.30
                    m_acc = calculate_measurement_accuracy(dist_3d, expected_norm_dist)
                    measurement_accuracies.append(m_acc)

            detection_rate = (detected_count / len(image_paths)) * 100.0
            avg_measurement_acc = float(np.mean(measurement_accuracies)) if measurement_accuracies else 0.0

        else:
            print(" No custom hand test directory provided. Testing on live camera capture (5 sample frames)...")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print(" Warning: Webcam unavailable. Returning estimated default metrics.")
                return {"detection_rate": 0.0, "spatial_accuracy": 0.0}

            detected_count = 0
            total_frames = 10
            measurement_accuracies = []

            for _ in range(total_frames):
                ret, frame = cap.read()
                if not ret:
                    continue

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                results = landmarker.detect(mp_img)

                if results.hand_landmarks and len(results.hand_landmarks) > 0:
                    detected_count += 1
                    lm = results.hand_landmarks[0]
                    p0 = np.array([lm[0].x, lm[0].y, lm[0].z])
                    p9 = np.array([lm[9].x, lm[9].y, lm[9].z])
                    dist_3d = float(np.linalg.norm(p0 - p9))
                    
                    # Prototype 3 reference wrist-to-MCP scale validation (~10.0 cm / 3.94 in normalized)
                    expected_ref = 0.28
                    m_acc = calculate_measurement_accuracy(dist_3d, expected_ref)
                    measurement_accuracies.append(m_acc)

                time.sleep(0.1)

            cap.release()
            cv2.destroyAllWindows()

            detection_rate = (detected_count / total_frames) * 100.0
            avg_measurement_acc = float(np.mean(measurement_accuracies)) if measurement_accuracies else 0.0

    print(f"\n --> Hand Detection Success Rate:  {detection_rate:.2f}%")
    print(f" --> Spatial Landmark Consistency: {avg_measurement_acc:.2f}%")

    return {
        "detection_rate": detection_rate,
        "spatial_accuracy": avg_measurement_acc,
    }


# =====================================================================
# 3. MYMEMORYTRANSLATOR ACCURACY BENCHMARK
# =====================================================================

def benchmark_mymemorytranslator():
    """Evaluates MyMemoryTranslator accuracy against ground-truth human translations."""
    print("\n" + "=" * 60)
    print(" 3. BENCHMARKING MYMEMORYTRANSLATOR ACCURACY ")
    print("=" * 60)

    # Test pairs: (Source Language, Target Language, Source Text, Ground Truth Target Text)
    test_cases = [
        ("en-US", "es-ES", "Hello, how are you?", "Hola, ¿cómo estás?"),
        ("en-US", "fr-FR", "Welcome to the application", "Bienvenue dans l'application"),
        ("en-US", "de-DE", "Good morning my friend", "Guten Morgen mein Freund"),
        ("es-ES", "en-US", "Gracias por su ayuda", "Thank you for your help"),
        ("fr-FR", "en-US", "C'est une belle journée", "It is a beautiful day"),
    ]

    similarity_scores = []
    exact_matches = 0

    for idx, (src_lang, tgt_lang, src_text, gt_trans) in enumerate(test_cases, start=1):
        try:
            translator = MyMemoryTranslator(source=src_lang, target=tgt_lang)
            pred_trans = translator.translate(src_text)
            
            # Throttle API calls to avoid rate limits
            time.sleep(1.0)
        except Exception as e:
            print(f" API Error on Sample {idx}: {e}")
            pred_trans = ""

        sim_score = calculate_string_similarity(pred_trans, gt_trans)
        similarity_scores.append(sim_score)

        if pred_trans.strip().lower() == gt_trans.strip().lower():
            exact_matches += 1

        print(f" Sample {idx} [{src_lang}->{tgt_lang}]:")
        print(f"    Source: '{src_text}'")
        print(f"    GT:     '{gt_trans}'")
        print(f"    Pred:   '{pred_trans}'")
        print(f"    Similarity: {sim_score:.2f}%\n")

    avg_similarity = float(np.mean(similarity_scores))
    exact_match_pct = (exact_matches / len(test_cases)) * 100.0

    print(f" --> Average Translation Similarity: {avg_similarity:.2f}%")
    print(f" --> Exact Translation Match Rate:  {exact_match_pct:.2f}%")

    return {
        "similarity": avg_similarity,
        "exact_match_rate": exact_match_pct,
    }


# =====================================================================
# MAIN ACCURACY BENCHMARK RUNNER
# =====================================================================

def main():
    print("#" * 60)
    print(" ACCURACY BENCHMARK SUITE FOR PADDLEOCR, MEDIAPIPE & MYMEMORY ")
    print("#" * 60)

    # 1. Test PaddleOCR
    ocr_results = benchmark_paddleocr(lang="en")

    # 2. Test MediaPipe Hand Landmarker
    mp_results = benchmark_mediapipe(model_path="hand_landmarker.task")

    # 3. Test MyMemoryTranslator
    trans_results = benchmark_mymemorytranslator()

    # Overall Summary Table
    print("\n" + "=" * 60)
    print(" FINAL ACCURACY BENCHMARK SUMMARY REPORT ")
    print("=" * 60)
    print(f" 1. PaddleOCR Character Accuracy:    {ocr_results['char_accuracy']:6.2f}%")
    print(f"    PaddleOCR Exact Match Rate:      {ocr_results['exact_match_rate']:6.2f}%")
    print("-" * 60)
    print(f" 2. MediaPipe Hand Detection Rate:   {mp_results['detection_rate']:6.2f}%")
    print(f"    MediaPipe Spatial Scale Accuracy:{mp_results['spatial_accuracy']:6.2f}%")
    print("-" * 60)
    print(f" 3. MyMemory Translation Similarity: {trans_results['similarity']:6.2f}%")
    print(f"    MyMemory Exact Match Rate:       {trans_results['exact_match_rate']:6.2f}%")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
