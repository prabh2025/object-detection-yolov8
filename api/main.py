from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import time
import sys
import os
from PIL import Image
import io

sys.path.append(
    os.path.join(os.path.dirname(__file__), '..', 'src')
)
from detector import ObjectDetector
from mlflow_logger import MLflowLogger

app = FastAPI(
    title="Object Detection API",
    description="Real-time object detection using YOLOv8",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Initialize
detector = ObjectDetector()
mlflow_logger = MLflowLogger()

class DetectionResponse(BaseModel):
    filename: str
    total_detections: int
    detections: List[dict]
    class_counts: dict
    inference_time_ms: float

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "YOLOv8n",
        "version": "1.0.0"
    }

@app.post("/detect", response_model=DetectionResponse)
async def detect_objects(
    file: UploadFile = File(...),
    conf_threshold: float = 0.5
):
    try:
        start = time.time()

        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        # Detect
        detections = detector.detect(image, conf_threshold)
        class_counts = detector.count_by_class(detections)
        inference_time = (time.time() - start) * 1000

        # Log to MLflow
        mlflow_logger.log_detection(
            file.filename,
            detections,
            inference_time,
            conf_threshold
        )

        return DetectionResponse(
            filename=file.filename,
            total_detections=len(detections),
            detections=detections,
            class_counts=class_counts,
            inference_time_ms=round(inference_time, 2)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/model/info")
def model_info():
    return {
        "model": "YOLOv8n",
        "framework": "Ultralytics",
        "classes": 80,
        "input_size": "640x640",
        "parameters": "3.2M",
        "map50": 0.372
    }