# =============================================================================
# core/detector.py — Vehicle & License Plate Detector
# Uses YOLOv8 for vehicle detection and a secondary ANPR model for plates.
# =============================================================================

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    DETECTION_CONFIDENCE_THRESHOLD,
    MIN_VEHICLE_BOX_AREA,
    PLATE_CROP_PADDING,
    VEHICLE_CLASS_IDS,
    YOLO_MODEL_PATH,
)
from utils.video_utils import crop_region_with_padding


class VehicleDetector:
    """
    Detects vehicles in a video frame using a YOLOv8 pretrained model.

    Filters detections by:
        - Class ID (only vehicles: car, bus, truck, motorcycle)
        - Confidence threshold
        - Minimum bounding box area (removes tiny false positives)
    """

    def __init__(self) -> None:
        """Load YOLOv8 model from the configured path."""
        print(f"[INFO] Loading YOLOv8 model from: {YOLO_MODEL_PATH}")
        self._model = YOLO(YOLO_MODEL_PATH)
        print("[INFO] YOLOv8 model loaded successfully.")

    def detect_vehicles(
        self, frame: np.ndarray
    ) -> list[tuple[int, int, int, int]]:
        """
        Run vehicle detection on a single frame.

        Args:
            frame (np.ndarray): BGR video frame.

        Returns:
            list[tuple]: List of bounding boxes as (x1, y1, x2, y2).
        """
        results = self._model(
            frame,
            conf=DETECTION_CONFIDENCE_THRESHOLD,
            verbose=False,  # Suppress per-frame YOLO console output
        )

        vehicle_boxes: list[tuple[int, int, int, int]] = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])

                # Only process vehicle classes
                if class_id not in VEHICLE_CLASS_IDS:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                box_area = (x2 - x1) * (y2 - y1)

                # Skip detections that are too small (likely noise)
                if box_area < MIN_VEHICLE_BOX_AREA:
                    continue

                vehicle_boxes.append((x1, y1, x2, y2))

        return vehicle_boxes


class LicensePlateDetector:
    """
    Detects license plate region within a cropped vehicle image.

    Uses a dedicated YOLOv8 model fine-tuned for license plate detection.
    Falls back to using the full vehicle crop if no plate is found.

    Model source: https://github.com/Muhammad-Zeerak-Khan/Automatic-License-Plate-Recognition-using-YOLOv8
    (Download 'license_plate_detector.pt' and place in project root)
    """

    # Path to the license plate specific YOLO model
    PLATE_MODEL_PATH: str = "license_plate_detector.pt"

    def __init__(self) -> None:
        """Load the license plate detection model."""
        print(f"[INFO] Loading plate detector model from: {self.PLATE_MODEL_PATH}")
        self._model = YOLO(self.PLATE_MODEL_PATH)
        print("[INFO] Plate detector model loaded successfully.")

    def detect_plate_crop(
        self,
        frame: np.ndarray,
        vehicle_box: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        """
        Detect and crop the license plate region from within a vehicle crop.

        Process:
            1. Crop the vehicle region from the full frame
            2. Run plate detection model on the vehicle crop
            3. Return the plate crop with padding

        Args:
            frame (np.ndarray): Full BGR video frame.
            vehicle_box (tuple): Vehicle bounding box (x1, y1, x2, y2).

        Returns:
            np.ndarray | None: Cropped plate image, or None if not detected.
        """
        # Crop the vehicle area from the frame first
        vehicle_crop = crop_region_with_padding(
            frame, vehicle_box, padding=PLATE_CROP_PADDING
        )

        if vehicle_crop.size == 0:
            return None

        results = self._model(
            vehicle_crop,
            conf=DETECTION_CONFIDENCE_THRESHOLD,
            verbose=False,
        )

        for result in results:
            for box in result.boxes:
                px1, py1, px2, py2 = map(int, box.xyxy[0])

                # Crop just the plate region from the vehicle crop
                plate_crop = crop_region_with_padding(
                    vehicle_crop,
                    (px1, py1, px2, py2),
                    padding=PLATE_CROP_PADDING,
                )

                if plate_crop.size > 0:
                    return plate_crop

        # No plate found within vehicle region
        return None
