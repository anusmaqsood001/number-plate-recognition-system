# =============================================================================
# utils/ocr_utils.py — License Plate OCR Utilities
# Handles image preprocessing and text extraction from plate crops.
# =============================================================================

import re
import cv2
import numpy as np
import easyocr

from config import (
    OCR_LANGUAGES,
    OCR_CONFIDENCE_THRESHOLD,
    PLATE_MIN_CHAR_LENGTH,
    PLATE_MAX_CHAR_LENGTH,
)


# Initialize EasyOCR reader once at module level (expensive to reinitialize)
# gpu=False ensures CPU-only mode; set gpu=True if CUDA is available
_ocr_reader: easyocr.Reader = easyocr.Reader(OCR_LANGUAGES, gpu=False)


def preprocess_plate_image(plate_crop: np.ndarray) -> np.ndarray:
    """
    Preprocess a cropped plate image to improve OCR accuracy.

    Steps:
        1. Convert to grayscale
        2. Upscale for better character clarity
        3. Apply adaptive thresholding for clean black/white contrast

    Args:
        plate_crop (np.ndarray): BGR cropped image of the license plate.

    Returns:
        np.ndarray: Preprocessed grayscale image ready for OCR.
    """
    # Step 1 — Grayscale
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

    # Step 2 — Upscale by 2x using cubic interpolation for sharper text
    upscale_factor = 2
    resized = cv2.resize(
        gray,
        (gray.shape[1] * upscale_factor, gray.shape[0] * upscale_factor),
        interpolation=cv2.INTER_CUBIC,
    )

    # Step 3 — Adaptive threshold to handle uneven lighting on plates
    thresholded = cv2.adaptiveThreshold(
        resized,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )

    return thresholded


def clean_plate_text(raw_text: str) -> str:
    """
    Clean and normalize raw OCR output into a standard plate format.

    - Removes all characters except alphanumeric and hyphens
    - Converts to uppercase

    Args:
        raw_text (str): Raw string from EasyOCR.

    Returns:
        str: Cleaned plate text (e.g., "ABC-1234").
    """
    # Keep only letters, digits, and hyphens
    cleaned = re.sub(r"[^A-Za-z0-9\-]", "", raw_text)
    return cleaned.upper().strip()


def extract_plate_text(plate_crop: np.ndarray) -> tuple[str, float]:
    """
    Extract license plate number from a cropped plate image using EasyOCR.

    Args:
        plate_crop (np.ndarray): BGR cropped image of the license plate.

    Returns:
        tuple[str, float]: 
            - plate_text: Extracted plate number or empty string if not confident.
            - confidence: OCR confidence score (0.0 - 1.0).
    """
    preprocessed = preprocess_plate_image(plate_crop)

    # EasyOCR returns list of (bbox, text, confidence)
    results = _ocr_reader.readtext(preprocessed)

    if not results:
        return "", 0.0

    # Pick the result with highest confidence
    best_result = max(results, key=lambda r: r[2])
    _, raw_text, confidence = best_result

    # Filter by confidence threshold
    if confidence < OCR_CONFIDENCE_THRESHOLD:
        return "", confidence

    plate_text = clean_plate_text(raw_text)

    # Filter out results that are too short or too long to be a real plate
    if not (PLATE_MIN_CHAR_LENGTH <= len(plate_text) <= PLATE_MAX_CHAR_LENGTH):
        return "", confidence

    return plate_text, confidence
