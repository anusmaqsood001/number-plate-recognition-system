# =============================================================================
# core/processor.py — Main ANPR Video Processing Pipeline
# Orchestrates frame reading → vehicle detection → plate OCR → output saving.
# =============================================================================

import json
import os
from dataclasses import asdict, dataclass, field

import cv2

from config import (
    FRAME_SKIP_INTERVAL,
    OUTPUT_DIR,
    OUTPUT_JSON_FILENAME,
    OUTPUT_VIDEO_FILENAME,
)
from core.detector import LicensePlateDetector, VehicleDetector
from utils.ocr_utils import extract_plate_text
from utils.video_utils import (
    create_video_writer,
    draw_vehicle_annotation,
    get_video_capture,
    get_video_properties,
)


@dataclass
class PlateDetection:
    """
    Represents a single license plate detection event.

    Attributes:
        frame_number: Frame index in the video where plate was detected.
        timestamp_seconds: Corresponding time in the video.
        plate_text: Recognized plate number string.
        ocr_confidence: OCR confidence score (0.0 - 1.0).
        vehicle_box: Bounding box of the detected vehicle (x1, y1, x2, y2).
    """
    frame_number: int
    timestamp_seconds: float
    plate_text: str
    ocr_confidence: float
    vehicle_box: list[int]


@dataclass
class ProcessingResult:
    """
    Complete result summary after processing a video.

    Attributes:
        video_path: Input video file path.
        total_frames_processed: Number of frames actually analyzed.
        total_vehicles_detected: Total vehicle bounding boxes found.
        total_plates_read: Number of plates successfully OCR'd.
        output_video_path: Path to the saved annotated video.
        output_json_path: Path to the saved JSON detections file.
        detections: All plate detection events.
    """
    video_path: str
    total_frames_processed: int
    total_vehicles_detected: int
    total_plates_read: int
    output_video_path: str
    output_json_path: str
    detections: list[PlateDetection] = field(default_factory=list)


class ANPRProcessor:
    """
    Full pipeline processor for Automatic Number Plate Recognition from video.

    Usage:
        processor = ANPRProcessor()
        result = processor.process_video("traffic.mp4")
    """

    def __init__(self) -> None:
        """Initialize vehicle detector, plate detector, and OCR reader."""
        self._vehicle_detector = VehicleDetector()
        self._plate_detector = LicensePlateDetector()

        # Ensure output directory exists
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    def process_video(self, video_path: str) -> ProcessingResult:
        """
        Process a full video file for license plate detection.

        Args:
            video_path (str): Path to the input video file.

        Returns:
            ProcessingResult: Summary with all detections and output paths.

        Raises:
            FileNotFoundError: If the video file does not exist.
            RuntimeError: If video processing fails mid-way.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(
                f"Input video not found: '{video_path}'"
            )

        print(f"\n[INFO] Starting ANPR processing for: {video_path}")

        # ── Open video and read properties ────────────────────────────────
        cap = get_video_capture(video_path)
        props = get_video_properties(cap)

        print(
            f"[INFO] Video properties — "
            f"{props['width']}x{props['height']} @ {props['fps']:.1f}fps | "
            f"Total frames: {props['total_frames']}"
        )

        # ── Prepare output paths ──────────────────────────────────────────
        output_video_path = os.path.join(OUTPUT_DIR, OUTPUT_VIDEO_FILENAME)
        output_json_path = os.path.join(OUTPUT_DIR, OUTPUT_JSON_FILENAME)

        writer = create_video_writer(output_video_path, props)

        # ── Processing counters ───────────────────────────────────────────
        frame_index: int = 0
        frames_processed: int = 0
        total_vehicles: int = 0
        total_plates: int = 0
        all_detections: list[PlateDetection] = []

        # ── Frame loop ────────────────────────────────────────────────────
        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    # End of video reached
                    break

                # Write original frame to output regardless (maintains video continuity)
                annotated_frame = frame.copy()

                # Skip frames based on FRAME_SKIP_INTERVAL for performance
                if frame_index % FRAME_SKIP_INTERVAL == 0:
                    frames_processed += 1
                    timestamp = frame_index / props["fps"]

                    # ── Detect vehicles in this frame ─────────────────────
                    vehicle_boxes = self._vehicle_detector.detect_vehicles(frame)
                    total_vehicles += len(vehicle_boxes)

                    for vehicle_box in vehicle_boxes:
                        plate_text: str = ""
                        ocr_confidence: float = 0.0

                        # ── Detect and crop plate from vehicle region ─────
                        plate_crop = self._plate_detector.detect_plate_crop(
                            frame, vehicle_box
                        )

                        if plate_crop is not None:
                            # ── Run OCR on the plate crop ─────────────────
                            plate_text, ocr_confidence = extract_plate_text(plate_crop)

                            if plate_text:
                                total_plates += 1

                                detection = PlateDetection(
                                    frame_number=frame_index,
                                    timestamp_seconds=round(timestamp, 3),
                                    plate_text=plate_text,
                                    ocr_confidence=round(ocr_confidence, 3),
                                    vehicle_box=list(vehicle_box),
                                )
                                all_detections.append(detection)

                                print(
                                    f"  [DETECTED] Frame {frame_index:05d} | "
                                    f"Time {timestamp:.2f}s | "
                                    f"Plate: {plate_text} | "
                                    f"Confidence: {ocr_confidence:.0%}"
                                )

                        # ── Draw annotation on frame ──────────────────────
                        annotated_frame = draw_vehicle_annotation(
                            annotated_frame,
                            vehicle_box,
                            plate_text,
                            ocr_confidence,
                        )

                    # Progress log every 100 processed frames
                    if frames_processed % 100 == 0:
                        progress = (frame_index / props["total_frames"]) * 100
                        print(f"[PROGRESS] {progress:.1f}% — Frame {frame_index}/{props['total_frames']}")

                writer.write(annotated_frame)
                frame_index += 1

        except Exception as exc:
            raise RuntimeError(
                f"Processing failed at frame {frame_index}: {exc}"
            ) from exc

        finally:
            cap.release()
            writer.release()
            print("[INFO] Video capture and writer released.")

        # ── Save JSON results ─────────────────────────────────────────────
        self._save_detections_json(all_detections, output_json_path)

        # ── Build and return summary ──────────────────────────────────────
        result = ProcessingResult(
            video_path=video_path,
            total_frames_processed=frames_processed,
            total_vehicles_detected=total_vehicles,
            total_plates_read=total_plates,
            output_video_path=output_video_path,
            output_json_path=output_json_path,
            detections=all_detections,
        )

        self._print_summary(result)
        return result

    def _save_detections_json(
        self,
        detections: list[PlateDetection],
        output_path: str,
    ) -> None:
        """
        Save all plate detections to a JSON file.

        Args:
            detections (list[PlateDetection]): All detection events.
            output_path (str): Path to save the JSON file.
        """
        serializable = [asdict(d) for d in detections]

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=4, ensure_ascii=False)

        print(f"[INFO] Detections saved to: {output_path}")

    def _print_summary(self, result: ProcessingResult) -> None:
        """Print a clean processing summary to console."""
        print("\n" + "=" * 55)
        print("  ANPR PROCESSING COMPLETE")
        print("=" * 55)
        print(f"  Input Video       : {result.video_path}")
        print(f"  Frames Processed  : {result.total_frames_processed}")
        print(f"  Vehicles Detected : {result.total_vehicles_detected}")
        print(f"  Plates Read       : {result.total_plates_read}")
        print(f"  Annotated Video   : {result.output_video_path}")
        print(f"  JSON Results      : {result.output_json_path}")
        print("=" * 55 + "\n")
