# =============================================================================
# utils/video_utils.py — Video I/O and Annotation Utilities
# Handles reading video frames and writing annotated output video.
# =============================================================================

import cv2
import numpy as np

from config import (
    ANNOTATION_BOX_THICKNESS,
    ANNOTATION_FONT_SCALE,
    COLOR_PLATE_LABEL_BG,
    COLOR_PLATE_TEXT,
    COLOR_VEHICLE_BOX,
)


def get_video_capture(video_path: str) -> cv2.VideoCapture:
    """
    Open a video file and return the VideoCapture object.

    Args:
        video_path (str): Path to the input video file.

    Returns:
        cv2.VideoCapture: Opened video capture object.

    Raises:
        FileNotFoundError: If the video file cannot be opened.
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise FileNotFoundError(
            f"Could not open video file: '{video_path}'. "
            "Check that the path is correct and the file is a supported format."
        )

    return cap


def get_video_properties(cap: cv2.VideoCapture) -> dict:
    """
    Extract key properties from an opened VideoCapture object.

    Args:
        cap (cv2.VideoCapture): Opened video capture.

    Returns:
        dict: Dictionary with fps, width, height, total_frames.
    """
    return {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }


def create_video_writer(output_path: str, props: dict) -> cv2.VideoWriter:
    """
    Create a VideoWriter to save the annotated output video.

    Args:
        output_path (str): Full path for the output video file.
        props (dict): Video properties from get_video_properties().

    Returns:
        cv2.VideoWriter: Configured writer object.
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        props["fps"],
        (props["width"], props["height"]),
    )

    return writer


def draw_vehicle_annotation(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    plate_text: str,
    confidence: float,
) -> np.ndarray:
    """
    Draw a bounding box and plate label on a video frame.

    Args:
        frame (np.ndarray): BGR video frame to draw on.
        box (tuple): Bounding box as (x1, y1, x2, y2).
        plate_text (str): Detected license plate number.
        confidence (float): OCR confidence score.

    Returns:
        np.ndarray: Annotated frame.
    """
    x1, y1, x2, y2 = box

    # Draw green bounding box around the vehicle
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        COLOR_VEHICLE_BOX,
        ANNOTATION_BOX_THICKNESS,
    )

    if plate_text:
        label = f"{plate_text} ({confidence:.0%})"

        # Calculate label size to draw background rectangle
        font = cv2.FONT_HERSHEY_SIMPLEX
        (label_width, label_height), baseline = cv2.getTextSize(
            label, font, ANNOTATION_FONT_SCALE, 1
        )

        label_x = x1
        label_y = y1 - 10 if y1 - 10 > label_height else y1 + label_height + 10

        # Draw filled black background for readability
        cv2.rectangle(
            frame,
            (label_x, label_y - label_height - baseline),
            (label_x + label_width, label_y + baseline),
            COLOR_PLATE_LABEL_BG,
            thickness=-1,  # Filled rectangle
        )

        # Draw plate text over background
        cv2.putText(
            frame,
            label,
            (label_x, label_y),
            font,
            ANNOTATION_FONT_SCALE,
            COLOR_PLATE_TEXT,
            1,
            cv2.LINE_AA,
        )

    return frame


def crop_region_with_padding(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    padding: int,
) -> np.ndarray:
    """
    Crop a region from a frame with optional padding, clamped to frame bounds.

    Args:
        frame (np.ndarray): Full video frame.
        box (tuple): Region as (x1, y1, x2, y2).
        padding (int): Pixels to expand around the crop region.

    Returns:
        np.ndarray: Cropped image region.
    """
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = box

    # Expand with padding, but clamp to valid frame boundaries
    x1_padded = max(0, x1 - padding)
    y1_padded = max(0, y1 - padding)
    x2_padded = min(frame_width, x2 + padding)
    y2_padded = min(frame_height, y2 + padding)

    return frame[y1_padded:y2_padded, x1_padded:x2_padded]
