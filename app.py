# =============================================================================
# app.py — FastAPI Application for ANPR System
# Exposes a REST API to upload a video and receive plate detection results.
# =============================================================================

import os
import shutil
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from core.processor import ANPRProcessor, ProcessingResult

# ─── Temp directory for uploaded videos ──────────────────────────────────────
UPLOAD_TEMP_DIR: str = "temp_uploads"
os.makedirs(UPLOAD_TEMP_DIR, exist_ok=True)

# ─── Processor singleton (loaded once at startup) ─────────────────────────────
_processor: ANPRProcessor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, clean up on shutdown."""
    global _processor
    print("[STARTUP] Loading ANPR models...")
    _processor = ANPRProcessor()
    print("[STARTUP] Models ready. API is live.")
    yield
    print("[SHUTDOWN] Cleaning up...")


# ─── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="ANPR — Automatic Number Plate Recognition API",
    description=(
        "Upload a recorded video and receive detected vehicle license plates "
        "with timestamps, confidence scores, and an annotated output video."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Response Schema ──────────────────────────────────────────────────────────
class DetectionEntry(BaseModel):
    frame_number: int
    timestamp_seconds: float
    plate_text: str
    ocr_confidence: float
    vehicle_box: list[int]


class ANPRResponse(BaseModel):
    video_path: str
    total_frames_processed: int
    total_vehicles_detected: int
    total_plates_read: int
    output_video_path: str
    output_json_path: str
    detections: list[DetectionEntry]


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", summary="Health Check")
async def health_check() -> dict:
    """Confirm the API is running."""
    return {"status": "ok", "message": "ANPR API is live."}


@app.post(
    "/detect",
    response_model=ANPRResponse,
    status_code=status.HTTP_200_OK,
    summary="Detect License Plates from Video",
)
async def detect_plates(
    video: UploadFile = File(..., description="MP4/AVI video file to process"),
) -> ANPRResponse:
    """
    Upload a recorded video and detect all vehicle license plates.

    - Accepts MP4, AVI, MOV video formats
    - Returns structured JSON with all detected plates, timestamps, and confidence scores
    - Saves an annotated video to the output directory
    """
    # ── Validate file type ────────────────────────────────────────────────
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv"}
    file_ext = os.path.splitext(video.filename or "")[-1].lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type '{file_ext}'. "
                f"Allowed: {', '.join(allowed_extensions)}"
            ),
        )

    # ── Save uploaded file to temp location ──────────────────────────────
    unique_filename = f"{uuid.uuid4().hex}{file_ext}"
    temp_video_path = os.path.join(UPLOAD_TEMP_DIR, unique_filename)

    try:
        with open(temp_video_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

        print(f"[INFO] Video saved to temp: {temp_video_path}")

        # ── Run ANPR processing pipeline ─────────────────────────────────
        result: ProcessingResult = _processor.process_video(temp_video_path)

        # ── Build API response ────────────────────────────────────────────
        return ANPRResponse(
            video_path=result.video_path,
            total_frames_processed=result.total_frames_processed,
            total_vehicles_detected=result.total_vehicles_detected,
            total_plates_read=result.total_plates_read,
            output_video_path=result.output_video_path,
            output_json_path=result.output_json_path,
            detections=[
                DetectionEntry(**d.__dict__) for d in result.detections
            ],
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Processing error: {str(exc)}",
        ) from exc

    finally:
        # Always clean up the temp uploaded file
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
            print(f"[INFO] Temp file cleaned up: {temp_video_path}")


@app.get(
    "/download/video",
    summary="Download Annotated Output Video",
)
async def download_annotated_video() -> FileResponse:
    """
    Download the most recently generated annotated output video.
    """
    output_path = os.path.join("output", "annotated_output.mp4")

    if not os.path.exists(output_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No output video found. Run /detect first.",
        )

    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename="annotated_output.mp4",
    )


@app.get(
    "/download/json",
    summary="Download Detections JSON",
)
async def download_detections_json() -> FileResponse:
    """
    Download the most recently generated detections JSON file.
    """
    output_path = os.path.join("output", "detections.json")

    if not os.path.exists(output_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No detections file found. Run /detect first.",
        )

    return FileResponse(
        path=output_path,
        media_type="application/json",
        filename="detections.json",
    )
