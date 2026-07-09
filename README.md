# ANPR — Automatic Number Plate Recognition System

A production-grade FastAPI + YOLOv8 + EasyOCR pipeline that detects all vehicle
license plates from a recorded video and returns structured results.

---

## Project Structure

```
anpr_system/
├── app.py                  # FastAPI REST API
├── main.py                 # CLI entry point
├── config.py               # All constants (no magic numbers)
├── environment.yml         # Conda environment
├── core/
│   ├── detector.py         # YOLOv8 vehicle + plate detection
│   └── processor.py        # Full pipeline orchestration
└── utils/
    ├── ocr_utils.py        # EasyOCR preprocessing + text extraction
    └── video_utils.py      # Video I/O + frame annotation
```

---

## Setup

### Step 1 — Create Conda Environment
```bash
conda env create -f environment.yml
conda activate anpr-system
```

> ⚠️ This project is built against NumPy 1.x. The conda environment pins `numpy<2.0` to avoid compatibility failures with compiled PyTorch/YOLO modules.

### Step 2 — Download License Plate Detection Model
```bash
curl -L "https://github.com/Muhammad-Zeerak-Khan/Automatic-License-Plate-Recognition-using-YOLOv8/raw/main/license_plate_detector.pt" -o license_plate_detector.pt
```
> YOLOv8s.pt (vehicle detection) will auto-download on first run.

---

## Usage

### Option A — CLI (Quick Test)
```bash
python main.py --video path/to/traffic_video.mp4
```

### Option B — FastAPI Server
```bash
uvicorn app:app --reload --port 8000
```

Then open: `http://localhost:8000/docs` (Swagger UI)

---

## API Endpoints

| Method | Endpoint          | Description                          |
|--------|-------------------|--------------------------------------|
| GET    | `/`               | Health check                         |
| POST   | `/detect`         | Upload video → get plate detections  |
| GET    | `/download/video` | Download annotated output video      |
| GET    | `/download/json`  | Download detections JSON             |

---

## Output

### Annotated Video
Saved to `output/annotated_output.mp4` — each vehicle is boxed with its plate number.

### JSON Results (`output/detections.json`)
```json
[
    {
        "frame_number": 45,
        "timestamp_seconds": 1.875,
        "plate_text": "ABC-1234",
        "ocr_confidence": 0.91,
        "vehicle_box": [120, 200, 480, 420]
    }
]
```

---

## Accuracy Tips

| Tip | Details |
|-----|---------|
| Video quality | Higher resolution = better plate crops |
| Frame skip | Lower `FRAME_SKIP_INTERVAL` in config.py for more coverage |
| Confidence | Tune `DETECTION_CONFIDENCE_THRESHOLD` based on your video |
| Local plates | Fine-tune `license_plate_detector.pt` on Pakistani/local plate data for best results |

---

## Fine-Tuning on Pakistani + Indian Plates

### Step 1 — Download Datasets
```bash
python download_datasets.py --api-key YOUR_ROBOFLOW_API_KEY
```
Get your free API key from: `roboflow.com → Settings → API Key`

This will:
- Download Pakistani plates dataset (Roboflow)
- Download Indian plates dataset (Roboflow)
- Merge both into `datasets/merged_plates/`
- Auto-generate `data.yaml`

### Step 2 — Run Fine-Tuning
```bash
python finetune.py
```

This will:
- Fine-tune `license_plate_detector.pt` on local plate data
- Print mAP50, Precision, Recall after training
- Save final model as `pak_india_plate_detector.pt`

### Step 3 — Update config.py
```python
# Change this line in config.py:
PLATE_MODEL_PATH: str = "pak_india_plate_detector.pt"
```

---

## GPU Support

In `environment.yml`, replace `cpuonly` with:
```
- pytorch::pytorch=2.1.0=py3.10_cuda11.8_cudnn8_0
```
And in `utils/ocr_utils.py`, set `gpu=True` in the EasyOCR Reader.



Wu8UoGqqRc3q3pLJhYTv