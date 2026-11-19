import os
import re
import time
import math
import difflib
import numpy as np
import csv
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
    """Evaluates stock PaddleOCR accuracy against all paragraphs in a corpus file."""
    print("\n" + "=" * 60)
    print(" 1. BENCHMARKING PADDLEOCR ACCURACY ")
    print("=" * 60)

    if not os.path.exists(corpus_path):
        print(f" Error: Corpus file '{corpus_path}' not found.")
        return {"char_accuracy": 0.0, "exact_match_rate": 0.0}

    test_samples = load_corpus_paragraphs(corpus_path)
    print(f" Loaded {len(test_samples)} paragraphs from '{corpus_path}'.")

    ocr = PaddleOCR(use_textline_orientation=True, lang=lang, enable_mkldnn=False)

    char_accuracies = []
    exact_matches = 0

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
        char_accuracies.append(char_acc)

        if detected_text.strip().upper() == gt_text.strip().upper():
            exact_matches += 1

        print(f" Sample {idx}: GT='{gt_text}' | Pred='{detected_text}' | Accuracy={char_acc:.2f}%")

    if show_preview:
        cv2.destroyAllWindows()

    avg_char_acc = float(np.mean(char_accuracies)) if char_accuracies else 0.0
    exact_match_pct = (exact_matches / len(test_samples)) * 100.0 if test_samples else 0.0

    print(f"\n --> Average Character Accuracy: {avg_char_acc:.2f}%")
    print(f" --> Exact Match Rate:           {exact_match_pct:.2f}%")

    return {
        "char_accuracy": avg_char_acc,
        "exact_match_rate": exact_match_pct,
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

# Maps 2-letter (ISO-639-1) and 3-letter (ISO-639-3) codes to MyMemory locale codes
LANG_CODE_TO_MYMEMORY = {
    # English
    "en": "en-US",
    "eng": "en-US",
    # Spanish
    "es": "es-ES",
    "spa": "es-ES",
    # French
    "fr": "fr-FR",
    "fra": "fr-FR",
    "fre": "fr-FR",
    # German
    "de": "de-DE",
    "deu": "de-DE",
    "ger": "de-DE",
    # Italian
    "it": "it-IT",
    "ita": "it-IT",
    # Portuguese
    "pt": "pt-PT",
    "por": "pt-PT",
    # Russian
    "ru": "ru-RU",
    "rus": "ru-RU",
    # Japanese
    "ja": "ja-JP",
    "jpn": "ja-JP",
    # Korean
    "ko": "ko-KR",
    "kor": "ko-KR",
    # Chinese
    "zh": "zh-CN",
    "cmn": "zh-CN",
    "zho": "zh-CN",
    # Arabic
    "ar": "ar-SA",
    "ara": "ar-SA",
    # Hindi
    "hi": "hi-IN",
    "hin": "hi-IN",
    # Dutch
    "nl": "nl-NL",
    "nld": "nl-NL",
    "dut": "nl-NL",
    # Polish
    "pl": "pl-PL",
    "pol": "pl-PL",
    # Turkish
    "tr": "tr-TR",
    "tur": "tr-TR",
    # Vietnamese
    "vi": "vi-VN",
    "vie": "vi-VN",
    # Ukrainian
    "uk": "uk-UA",
    "ukr": "uk-UA",
    # Czech
    "cs": "cs-CZ",
    "ces": "cs-CZ",
    "cze": "cs-CZ",
    # Swedish
    "sv": "sv-SE",
    "swe": "sv-SE",
}

def build_mymemory_resolver() -> tuple[dict[str, str], dict[str, str]]:
    """Reads MyMemoryTranslator's supported name->locale and canonical locale maps."""
    try:
        supported_dict = MyMemoryTranslator.get_supported_languages(as_dict=True)
    except Exception:
        return {}, {}

    name_to_locale = {name.lower(): locale for name, locale in supported_dict.items()}
    canonical_locales = {locale.lower(): locale for locale in supported_dict.values()}
    return name_to_locale, canonical_locales

def normalize_lang_code(
    code: str,
    name_to_locale: dict[str, str] | None = None,
    canonical_locales: dict[str, str] | None = None,
) -> str:
    """
    Converts 2-letter ('es'), 3-letter ('spa'), full names ('spanish'), or lowercase
    locales ('es-es') into MyMemory's exact 'language-REGION' format ('es-ES').
    """
    cleaned = code.strip()
    lower = cleaned.lower()

    if canonical_locales and lower in canonical_locales:
        return canonical_locales[lower]
    if lower in LANG_CODE_TO_MYMEMORY:
        return LANG_CODE_TO_MYMEMORY[lower]
    if name_to_locale and lower in name_to_locale:
        return name_to_locale[lower]

    return cleaned

def load_translation_dataset(
    dataset_path: str,
    default_src_lang: str = "en-US",
    default_tgt_lang: str = "es-ES",
    max_samples: int | None = None,
) -> list[tuple[str, str, str, str]]:
    """
    Loads translation pairs in deterministic file order from a single file or a directory of files.
    Supports:
      - 4-column TSV
      - 2- or 3-column TSV/TXT
      - CSV files with headers (source_lang, target_lang, source_text, target_text) or positional columns
    """
    if os.path.isdir(dataset_path):
        supported_exts = (".tsv", ".txt", ".csv")
        files = sorted(
            os.path.join(dataset_path, fname)
            for fname in os.listdir(dataset_path)
            if os.path.isfile(os.path.join(dataset_path, fname))
            and fname.lower().endswith(supported_exts)
        )
    elif os.path.isfile(dataset_path):
        files = [dataset_path]
    else:
        return []

    name_to_locale, canonical_locales = build_mymemory_resolver()
    norm_default_src = normalize_lang_code(default_src_lang, name_to_locale, canonical_locales)
    norm_default_tgt = normalize_lang_code(default_tgt_lang, name_to_locale, canonical_locales)

    pairs: list[tuple[str, str, str, str]] = []

    for filepath in files:
        is_csv = filepath.lower().endswith(".csv")
        with open(filepath, "r", encoding="utf-8") as f:
            if is_csv:
                reader = csv.reader(f)
                for row_idx, row in enumerate(reader):
                    if not row or all(not cell.strip() for cell in row):
                        continue
                    if row_idx == 0 and row[0].strip().lower() in {
                        "src", "source", "source_lang", "src_lang", "source_text"
                    }:
                        continue
                    if len(row) >= 4:
                        pairs.append((
                            normalize_lang_code(row[0], name_to_locale, canonical_locales),
                            normalize_lang_code(row[1], name_to_locale, canonical_locales),
                            row[2].strip(),
                            row[3].strip(),
                        ))
                    elif len(row) >= 2:
                        pairs.append((
                            norm_default_src,
                            norm_default_tgt,
                            row[0].strip(),
                            row[1].strip(),
                        ))
                    if max_samples is not None and len(pairs) >= max_samples:
                        return pairs
            else:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line.strip():
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 4:
                        pairs.append((
                            normalize_lang_code(parts[0], name_to_locale, canonical_locales),
                            normalize_lang_code(parts[1], name_to_locale, canonical_locales),
                            parts[2].strip(),
                            parts[3].strip(),
                        ))
                    elif len(parts) >= 2:
                        pairs.append((
                            norm_default_src,
                            norm_default_tgt,
                            parts[0].strip(),
                            parts[1].strip(),
                        ))
                    if max_samples is not None and len(pairs) >= max_samples:
                        return pairs

    return pairs


def benchmark_mymemorytranslator(
    dataset_path: str = "Datasets/translations",
    default_src_lang: str = "en-US",
    default_tgt_lang: str = "es-ES",
    max_samples: int | None = 50,
    email: str | None = None,
):
    """Evaluates MyMemoryTranslator accuracy against ground-truth translation datasets."""
    print("\n" + "=" * 60)
    print(" 3. BENCHMARKING MYMEMORYTRANSLATOR ACCURACY ")
    print("=" * 60)

    test_cases = load_translation_dataset(
        dataset_path=dataset_path,
        default_src_lang=default_src_lang,
        default_tgt_lang=default_tgt_lang,
        max_samples=max_samples,
    )

    if not test_cases:
        print(f" Error: No valid translation pairs found at '{dataset_path}'.")
        return {"similarity": 0.0, "exact_match_rate": 0.0}

    print(f" Loaded {len(test_cases)} translation pair(s) from '{dataset_path}'.\n")

    similarity_scores = []
    exact_matches = 0
    translators: dict[tuple[str, str], MyMemoryTranslator] = {}

    for idx, (src_lang, tgt_lang, src_text, gt_trans) in enumerate(test_cases, start=1):
        try:
            lang_pair = (src_lang, tgt_lang)
            if lang_pair not in translators:
                kwargs = {"source": src_lang, "target": tgt_lang}
                if email:
                    kwargs["email"] = email
                translators[lang_pair] = MyMemoryTranslator(**kwargs)

            pred_trans = translators[lang_pair].translate(src_text)

            # Throttle API calls to avoid rate limits
            time.sleep(1.0)
        except Exception as e:
            print(f" API Error on Sample {idx}: {e}")
            pred_trans = ""

        sim_score = calculate_string_similarity(pred_trans, gt_trans)
        similarity_scores.append(sim_score)

        if pred_trans.strip().lower() == gt_trans.strip().lower():
            exact_matches += 1

        print(f" Sample {idx}/{len(test_cases)} [{src_lang}->{tgt_lang}]:")
        print(f"    Source: '{src_text}'")
        print(f"    GT:     '{gt_trans}'")
        print(f"    Pred:   '{pred_trans}'")
        print(f"    Similarity: {sim_score:.2f}%\n")

    avg_similarity = float(np.mean(similarity_scores)) if similarity_scores else 0.0
    exact_match_pct = (exact_matches / len(test_cases)) * 100.0 if test_cases else 0.0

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
    ocr_results = benchmark_paddleocr(lang="en", corpus_path="Datasets/lstm_next_word_corpus.txt")

    # 2. Test MediaPipe Hand Landmarker
    mp_results = benchmark_mediapipe(model_path="hand_landmarker.task", video_dir="Datasets/videos")

    # 3. Test MyMemoryTranslator
    trans_results = benchmark_mymemorytranslator(dataset_path="Datasets/translations", default_src_lang="en-US", default_tgt_lang="es-ES", max_samples=50)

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
