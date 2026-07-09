# =============================================================================
# config.py — Central Configuration for ANPR System
# All constants and settings are defined here. No magic numbers in codebase.
# =============================================================================

# ─── Model Settings ───────────────────────────────────────────────────────────

# YOLOv8 model variant to use: 'yolov8n.pt' (fast), 'yolov8s.pt' (balanced), 'yolov8m.pt' (accurate)
YOLO_MODEL_PATH: str = "yolov8l.pt"

# Minimum confidence score for a detection to be considered valid (0.0 - 1.0)
DETECTION_CONFIDENCE_THRESHOLD: float = 0.40

# COCO class ID for 'car'. YOLOv8 pretrained detects vehicles under these IDs:
# 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASS_IDS: list[int] = [2, 3, 5, 7]

# ─── OCR Settings ─────────────────────────────────────────────────────────────

# Languages EasyOCR will use for plate text recognition
OCR_LANGUAGES: list[str] = ["en"]

# Minimum OCR confidence to accept a plate reading (0.0 - 1.0)
OCR_CONFIDENCE_THRESHOLD: float = 0.35

# ─── Plate Detection Settings ─────────────────────────────────────────────────

# Minimum character length for a valid plate number (filters garbage OCR results)
PLATE_MIN_CHAR_LENGTH: int = 4

# Maximum character length for a valid plate number
PLATE_MAX_CHAR_LENGTH: int = 15

# ─── Video Processing Settings ────────────────────────────────────────────────

# Process every Nth frame to speed up processing (1 = every frame, 3 = every 3rd frame)
FRAME_SKIP_INTERVAL: int = 1

# Minimum pixel area of a bounding box to be considered a real vehicle (filters tiny detections)
MIN_VEHICLE_BOX_AREA: int = 3000

# ─── Plate Crop Padding ───────────────────────────────────────────────────────

# Pixels to expand around the detected license plate crop for better OCR
PLATE_CROP_PADDING: int = 10

# ─── Output Settings ──────────────────────────────────────────────────────────

# Folder where annotated output video and JSON results will be saved
OUTPUT_DIR: str = "output"

# Annotated output video filename
OUTPUT_VIDEO_FILENAME: str = "annotated_output.mp4"

# JSON results filename
OUTPUT_JSON_FILENAME: str = "detections.json"

# Font scale for text drawn on the annotated video
ANNOTATION_FONT_SCALE: float = 0.6

# Thickness of bounding box lines drawn on annotated video
ANNOTATION_BOX_THICKNESS: int = 2

# BGR color for vehicle bounding box
COLOR_VEHICLE_BOX: tuple[int, int, int] = (0, 255, 0)       # Green

# BGR color for plate text label background
COLOR_PLATE_LABEL_BG: tuple[int, int, int] = (0, 0, 0)      # Black

# BGR color for plate text
COLOR_PLATE_TEXT: tuple[int, int, int] = (0, 255, 255)       # Yellow
