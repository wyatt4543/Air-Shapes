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
