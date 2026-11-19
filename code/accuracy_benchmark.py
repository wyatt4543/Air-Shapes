import os
import re
import time
import difflib
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from collections import Counter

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

def calculate_word_accuracy(pred: str, gt: str) -> float:
    """
    Calculates Word Accuracy % (1 - Word Error Rate) using word-level Levenshtein distance:
    Word Accuracy % = max(0, 1 - (WordEditDistance / GroundTruthWordCount)) * 100
    """
    pred_words = re.findall(r"\w+", pred.lower())
    gt_words = re.findall(r"\w+", gt.lower())

    if not gt_words and not pred_words:
        return 100.0
    if not gt_words:
        return 0.0

    edit_dist = levenshtein_distance(pred_words, gt_words)
    return max(0.0, 1.0 - (edit_dist / len(gt_words))) * 100.0


def calculate_chrf_score(pred: str, gt: str, max_n: int = 6, beta: float = 2.0) -> float:
    """
    Calculates chrF (Character n-gram F-score) percentage.
    Evaluates character-level n-gram precision and recall across n = 1..max_n,
    accounting for partial word matches, morphological variants, and punctuation spacing.
    """
    pred_clean = "".join(pred.strip().lower().split())
    gt_clean = "".join(gt.strip().lower().split())

    if not gt_clean and not pred_clean:
        return 100.0
    if not gt_clean or not pred_clean:
        return 0.0

    effective_max_n = min(max_n, max(len(pred_clean), len(gt_clean)))
    precisions = []
    recalls = []

    for n in range(1, effective_max_n + 1):
        pred_ngrams = Counter(
            pred_clean[i : i + n] for i in range(max(0, len(pred_clean) - n + 1))
        )
        gt_ngrams = Counter(
            gt_clean[i : i + n] for i in range(max(0, len(gt_clean) - n + 1))
        )

        total_pred = sum(pred_ngrams.values())
        total_gt = sum(gt_ngrams.values())
        matches = sum((pred_ngrams & gt_ngrams).values())

        precisions.append(matches / total_pred if total_pred > 0 else 0.0)
        recalls.append(matches / total_gt if total_gt > 0 else 0.0)

    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)

    if avg_p == 0.0 and avg_r == 0.0:
        return 0.0

    beta_sq = beta ** 2
    chrf = ((1.0 + beta_sq) * avg_p * avg_r) / ((beta_sq * avg_p) + avg_r)
    return chrf * 100.0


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

def generate_ocr_test_image(
    text: str,
    max_width: int = 700,
    min_height: int = 100,
    padding: int = 25,
    font_size: int = 20,
    line_spacing: int = 8,
) -> np.ndarray:
    """Generates a synthetic test image with word-wrapping and dynamic height so text never clips."""
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()

    # Dummy draw context to measure exact pixel dimensions of words
    dummy_img = Image.new("RGB", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)
    usable_width = max_width - (2 * padding)

    # Word-wrap text based on rendered pixel width
    words = text.split(" ")
    wrapped_lines = []
    current_line = []

    for word in words:
        test_line = " ".join(current_line + [word])
        bbox = dummy_draw.textbbox((0, 0), test_line, font=font)
        line_width = bbox[2] - bbox[0]

        if line_width <= usable_width or not current_line:
            current_line.append(word)
        else:
            wrapped_lines.append(" ".join(current_line))
            current_line = [word]

    if current_line:
        wrapped_lines.append(" ".join(current_line))

    wrapped_text = "\n".join(wrapped_lines)

    # Calculate required height for all wrapped lines
    text_bbox = dummy_draw.multiline_textbbox(
        (0, 0), wrapped_text, font=font, spacing=line_spacing
    )
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]

    img_width = max(400, min(max_width, text_width + 2 * padding))
    img_height = max(min_height, text_height + 2 * padding)

    # Render final image
    img = Image.new("RGB", (img_width, img_height), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.multiline_text(
        (padding, padding),
        wrapped_text,
        fill=(10, 10, 10),
        font=font,
        spacing=line_spacing,
    )

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def load_corpus_paragraphs(filepath: str) -> list[str]:
    """Reads a text file and returns all non-empty paragraphs in their original order."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Split on blank lines to preserve paragraph boundaries and original order
    raw_paragraphs = re.split(r"\n\s*\n", content.strip())
    return [
        " ".join(paragraph.split())
        for paragraph in raw_paragraphs
        if paragraph.strip()
    ]

def benchmark_paddleocr(
    lang: str = "en",
    corpus_path: str = "Datasets/lstm_next_word_corpus.txt",
    show_preview: bool = False,
):
    """Evaluates stock PaddleOCR character and word accuracy against all paragraphs in a corpus file."""
    print("\n" + "=" * 60)
    print(" 1. BENCHMARKING PADDLEOCR ACCURACY ")
    print("=" * 60)

    if not os.path.exists(corpus_path):
        print(f" Error: Corpus file '{corpus_path}' not found.")
        return {"char_accuracy": 0.0, "word_accuracy": 0.0}

    test_samples = load_corpus_paragraphs(corpus_path)
    print(f" Loaded {len(test_samples)} paragraphs from '{corpus_path}'.")

    ocr = PaddleOCR(use_textline_orientation=True, lang=lang, enable_mkldnn=False)

    char_accuracies = []
    word_accuracies = []

    for idx, gt_text in enumerate(test_samples, start=1):
        img_np = generate_ocr_test_image(gt_text)

        print(f"\n Sample {idx}/{len(test_samples)} - Generated Text for OCR: '{gt_text}'")
        if show_preview:
            cv2.imshow("Generated OCR Test Image", img_np)
            cv2.waitKey(100)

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
        word_acc = calculate_word_accuracy(detected_text, gt_text)

        char_accuracies.append(char_acc)
        word_accuracies.append(word_acc)

        print(
            f" Sample {idx}: GT='{gt_text}' | Pred='{detected_text}' | "
            f"Char Acc={char_acc:.2f}% | Word Acc={word_acc:.2f}%"
        )

    if show_preview:
        cv2.destroyAllWindows()

    avg_char_acc = float(np.mean(char_accuracies)) if char_accuracies else 0.0
    avg_word_acc = float(np.mean(word_accuracies)) if word_accuracies else 0.0

    print(f"\n --> Average Character Accuracy: {avg_char_acc:.2f}%")
    print(f" --> Average Word Accuracy:      {avg_word_acc:.2f}%")

    return {
        "char_accuracy": avg_char_acc,
        "word_accuracy": avg_word_acc,
    }


# =====================================================================
# 2. MEDIAPIPE HAND LANDMARKER BENCHMARK
# =====================================================================

def benchmark_mediapipe(
    model_path: str = "hand_landmarker.task",
    video_dir: str = "Datasets/videos",
):
    """
    Evaluates stock MediaPipe Hand Landmarker accuracy across all videos in a directory:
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

    # 2. Verify directory exists and collect all supported video files in sorted order
    if not os.path.isdir(video_dir):
        print(f" Error: Video directory '{video_dir}' not found.")
        return {"detection_rate": 0.0, "spatial_accuracy": 0.0}

    video_extensions = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
    video_files = sorted(
        [
            os.path.join(video_dir, fname)
            for fname in os.listdir(video_dir)
            if os.path.isfile(os.path.join(video_dir, fname))
            and fname.lower().endswith(video_extensions)
        ]
    )

    if not video_files:
        print(f" Error: No supported video files found in '{video_dir}'.")
        return {"detection_rate": 0.0, "spatial_accuracy": 0.0}

    print(f" Found {len(video_files)} video(s) in '{video_dir}'.")

    # 3. Configure MediaPipe options for VIDEO running mode
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
    )

    overall_total_frames = 0
    overall_detected_count = 0
    overall_measurement_accuracies = []

    for vid_idx, video_path in enumerate(video_files, start=1):
        vid_name = os.path.basename(video_path)
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0  # Fallback FPS if video metadata is missing

        vid_frames = 0
        vid_detected = 0
        vid_measurement_accuracies = []
        frame_idx = 0

        print(f"\n [{vid_idx}/{len(video_files)}] Processing '{vid_name}'...")

        # Initialize a fresh landmarker per video so timestamps and tracking state reset cleanly
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                vid_frames += 1

                # MediaPipe VIDEO mode requires strictly increasing integer timestamps (ms)
                timestamp_ms = int((frame_idx / fps) * 1000)
                frame_idx += 1

                # Convert BGR frame from OpenCV to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # Perform detection for video frame
                results = landmarker.detect_for_video(mp_img, timestamp_ms)

                if results.hand_landmarks and len(results.hand_landmarks) > 0:
                    vid_detected += 1

                    # Ground truth wrist-to-middle-MCP reference comparison
                    lm = results.hand_landmarks[0]
                    p0 = np.array([lm[0].x, lm[0].y, lm[0].z])
                    p9 = np.array([lm[9].x, lm[9].y, lm[9].z])
                    dist_3d = float(np.linalg.norm(p0 - p9))

                    # Expected normalized wrist-to-MCP scale reference (~0.28)
                    expected_ref = 0.28
                    m_acc = calculate_measurement_accuracy(dist_3d, expected_ref)
                    vid_measurement_accuracies.append(m_acc)

        cap.release()

        if vid_frames == 0:
            print(f"    Warning: Could not read frames from '{vid_name}'. Skipping.")
            continue

        vid_det_rate = (vid_detected / vid_frames) * 100.0
        vid_spatial_acc = (
            float(np.mean(vid_measurement_accuracies))
            if vid_measurement_accuracies
            else 0.0
        )
        print(
            f"    Frames: {vid_frames} | Detection Rate: {vid_det_rate:.2f}% | "
            f"Spatial Consistency: {vid_spatial_acc:.2f}%"
        )

        overall_total_frames += vid_frames
        overall_detected_count += vid_detected
        overall_measurement_accuracies.extend(vid_measurement_accuracies)

    if overall_total_frames == 0:
        print("\n Error: Could not read frames from any video in the directory.")
        return {"detection_rate": 0.0, "spatial_accuracy": 0.0}

    detection_rate = (overall_detected_count / overall_total_frames) * 100.0
    avg_measurement_acc = (
        float(np.mean(overall_measurement_accuracies))
        if overall_measurement_accuracies
        else 0.0
    )

    print(f"\n Processed {overall_total_frames} total frames across {len(video_files)} video(s).")
    print(f" --> Overall Hand Detection Success Rate:  {detection_rate:.2f}%")
    print(f" --> Overall Spatial Landmark Consistency: {avg_measurement_acc:.2f}%")

    return {
        "detection_rate": detection_rate,
        "spatial_accuracy": avg_measurement_acc,
    }


# =====================================================================
# 3. MYMEMORYTRANSLATOR ACCURACY BENCHMARK
# =====================================================================

ISO639_3_TO_MYMEMORY = {
    "afr": "af-ZA",
    "ara": "ar-SA",
    "ben": "bn-IN",
    "bul": "bg-BG",
    "cat": "ca-ES",
    "ces": "cs-CZ",
    "cmn": "zh-CN",
    "dan": "da-DK",
    "deu": "de-DE",
    "ell": "el-GR",
    "est": "et-EE",
    "eus": "eu-ES",
    "fas": "fa-IR",
    "fin": "fi-FI",
    "fra": "fr-FR",
    "glg": "gl-ES",
    "heb": "he-IL",
    "hin": "hi-IN",
    "hrv": "hr-HR",
    "hun": "hu-HU",
    "ind": "id-ID",
    "ita": "it-IT",
    "jpn": "ja-JP",
    "kor": "ko-KR",
    "lav": "lv-LV",
    "lit": "lt-LT",
    "mar": "mr-IN",
    "msa": "ms-MY",
    "nld": "nl-NL",
    "nob": "no-NO",
    "nor": "no-NO",
    "pol": "pl-PL",
    "por": "pt-PT",
    "ron": "ro-RO",
    "rus": "ru-RU",
    "slk": "sk-SK",
    "slv": "sl-SI",
    "spa": "es-ES",
    "srp": "sr-RS",
    "swa": "sw-SZ",
    "swe": "sv-SE",
    "tam": "ta-IN",
    "tel": "te-IN",
    "tgl": "tl-PH",
    "tha": "th-TH",
    "tur": "tr-TR",
    "ukr": "uk-UA",
    "urd": "ur-PK",
    "vie": "vi-VN",
    "yue": "zh-HK",
    "zho": "zh-CN",
}

def load_translation_dataset(
    dataset_path: str,
    max_samples: int | None = None,
) -> list[tuple[str, str, str, list[str]]]:
    """
    Loads up to `max_samples` unique English -> Target translation entries per file
    from .txt files formatted as:
        <english_text>\\t<target_text>\\t<attribution>
    Duplicate English source lines are grouped together so all valid target translations
    are preserved, and additional lines are read until `max_samples` distinct English
    phrases are collected per file.
    """
    if max_samples is not None and max_samples <= 0:
        return []

    if os.path.isdir(dataset_path):
        files = sorted(
            os.path.join(dataset_path, fname)
            for fname in os.listdir(dataset_path)
            if os.path.isfile(os.path.join(dataset_path, fname))
            and fname.lower().endswith(".txt")
        )
    elif os.path.isfile(dataset_path) and dataset_path.lower().endswith(".txt"):
        files = [dataset_path]
    else:
        return []

    pairs: list[tuple[str, str, str, list[str]]] = []

    for filepath in files:
        lang_code = os.path.splitext(os.path.basename(filepath))[0].strip().lower()
        tgt_lang = ISO639_3_TO_MYMEMORY.get(lang_code)

        if not tgt_lang:
            print(
                f" Warning: Unrecognized 3-letter language code '{lang_code}' "
                f"in '{os.path.basename(filepath)}'. Skipping."
            )
            continue

        grouped_translations: dict[str, list[str]] = {}
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line.strip():
                    continue

                parts = line.split("\t")
                if len(parts) < 3:
                    continue

                src_text = parts[0].strip()
                gt_text = parts[1].strip()
                if not src_text or not gt_text:
                    continue

                if src_text not in grouped_translations:
                    if max_samples is not None and len(grouped_translations) >= max_samples:
                        break
                    grouped_translations[src_text] = []

                if gt_text not in grouped_translations[src_text]:
                    grouped_translations[src_text].append(gt_text)

        for src_text, gt_list in grouped_translations.items():
            pairs.append(("en-US", tgt_lang, src_text, gt_list))

    return pairs


def benchmark_mymemorytranslator(
    dataset_path: str = "Datasets/translations",
    max_samples: int | None = 50,
    email: str | None = None,
):
    """
    Evaluates MyMemoryTranslator accuracy using up to `max_samples` unique English samples
    per .txt translation file, scoring each prediction against its closest ground-truth match
    via string similarity and chrF score.
    """
    print("\n" + "=" * 60)
    print(" 3. BENCHMARKING MYMEMORYTRANSLATOR ACCURACY ")
    print("=" * 60)

    test_cases = load_translation_dataset(
        dataset_path=dataset_path,
        max_samples=max_samples,
    )

    if not test_cases:
        print(f" Error: No valid translation pairs found at '{dataset_path}'.")
        return {"similarity": 0.0, "chrf_score": 0.0}

    unique_langs = len({tgt_lang for _, tgt_lang, _, _ in test_cases})
    print(
        f" Loaded {len(test_cases)} unique English sample(s) across {unique_langs} language file(s) "
        f"from '{dataset_path}' (max {max_samples} unique per file).\n"
    )

    similarity_scores = []
    chrf_scores = []
    translators: dict[str, MyMemoryTranslator] = {}

    for idx, (src_lang, tgt_lang, src_text, gt_candidates) in enumerate(test_cases, start=1):
        try:
            if tgt_lang not in translators:
                kwargs = {"source": src_lang, "target": tgt_lang}
                if email:
                    kwargs["email"] = email
                translators[tgt_lang] = MyMemoryTranslator(**kwargs)

            pred_trans = translators[tgt_lang].translate(src_text)

            # Throttle API calls to avoid rate limits
            time.sleep(1.0)
        except Exception as e:
            print(f" API Error on Sample {idx}: {e}")
            pred_trans = ""

        # Compare against all valid translations and pick the closest match
        best_gt = gt_candidates[0]
        best_sim = -1.0
        best_chrf = -1.0
        for candidate in gt_candidates:
            sim = calculate_string_similarity(pred_trans, candidate)
            chrf = calculate_chrf_score(pred_trans, candidate)
            if (chrf, sim) > (best_chrf, best_sim):
                best_chrf = chrf
                best_sim = sim
                best_gt = candidate

        similarity_scores.append(best_sim)
        chrf_scores.append(best_chrf)

        alt_note = f" (best of {len(gt_candidates)} refs)" if len(gt_candidates) > 1 else ""
        print(f" Sample {idx}/{len(test_cases)} [{src_lang}->{tgt_lang}]:")
        print(f"    Source:  '{src_text}'")
        print(f"    Best GT: '{best_gt}'{alt_note}")
        print(f"    Pred:    '{pred_trans}'")
        print(f"    Similarity: {best_sim:.2f}% | chrF Score: {best_chrf:.2f}%\n")

    avg_similarity = float(np.mean(similarity_scores)) if similarity_scores else 0.0
    avg_chrf = float(np.mean(chrf_scores)) if chrf_scores else 0.0

    print(f" --> Average Translation Similarity: {avg_similarity:.2f}%")
    print(f" --> Average Translation chrF Score: {avg_chrf:.2f}%")

    return {
        "similarity": avg_similarity,
        "chrf_score": avg_chrf,
    }


# =====================================================================
# MAIN ACCURACY BENCHMARK RUNNER
# =====================================================================

def main():
    print("#" * 60)
    print(" ACCURACY BENCHMARK SUITE FOR PADDLEOCR, MEDIAPIPE & MYMEMORY ")
    print("#" * 60)

    # 1. Test PaddleOCR
    ocr_results = benchmark_paddleocr(lang="en", corpus_path="Datasets/lstm_next_word_corpus.txt")

    # 2. Test MediaPipe Hand Landmarker
    mp_results = benchmark_mediapipe(model_path="hand_landmarker.task", video_dir="Datasets/videos")

    # 3. Test MyMemoryTranslator
    trans_results = benchmark_mymemorytranslator(dataset_path="Datasets/translations", max_samples=100)

    # Overall Summary Table
    print("\n" + "=" * 60)
    print(" FINAL ACCURACY BENCHMARK SUMMARY REPORT ")
    print("=" * 60)
    print(f" 1. PaddleOCR Character Accuracy:    {ocr_results['char_accuracy']:6.2f}%")
    print(f"    PaddleOCR Word Accuracy:         {ocr_results['word_accuracy']:6.2f}%")
    print("-" * 60)
    print(f" 2. MediaPipe Hand Detection Rate:   {mp_results['detection_rate']:6.2f}%")
    print(f"    MediaPipe Spatial Scale Accuracy:{mp_results['spatial_accuracy']:6.2f}%")
    print("-" * 60)
    print(f" 3. MyMemory Translation Similarity: {trans_results['similarity']:6.2f}%")
    print(f"    MyMemory Translation chrF Score: {trans_results['chrf_score']:6.2f}%")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
