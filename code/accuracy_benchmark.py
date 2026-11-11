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
