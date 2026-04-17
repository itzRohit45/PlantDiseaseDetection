"""
backend/main.py
===============
FastAPI application for the Plant Disease Detection System.
Uses lifespan context manager for startup/shutdown.
"""

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add ml/ and backend/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

from predictor import PlantDiseasePredictor
from diseases_db import DISEASES_DB
from schemas import DiseaseInfo, PesticideInfo, PredictionResponse, ErrorResponse

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------------
predictor: PlantDiseasePredictor | None = None
prediction_counter: int = 0
COUNTER_FILE = Path("prediction_counter.json")
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "10"))
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, prediction_counter

    baseline_model_path = os.getenv("BASELINE_MODEL_PATH", "../models/ensemble_baseline_model.h5")
    dip_model_path = os.getenv("DIP_MODEL_PATH", "../models/ensemble_dip_model.h5")
    class_indices_path = os.getenv("CLASS_INDICES_PATH", "../models/class_indices.json")

    try:
        predictor = PlantDiseasePredictor(baseline_model_path, dip_model_path, class_indices_path)
        logger.info("Both models loaded successfully")
    except Exception as exc:
        logger.error("Could not load models: %s", exc)
        predictor = None

    if COUNTER_FILE.exists():
        with open(COUNTER_FILE) as f:
            prediction_counter = json.load(f).get("count", 0)

    yield  # App is running

    # Shutdown — save counter
    with open(COUNTER_FILE, "w") as f:
        json.dump({"count": prediction_counter}, f)
    logger.info("Saved prediction counter: %d", prediction_counter)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="PlantGuard AI — Plant Disease Detection API",
    description=(
        "AI-powered plant disease detection using a DenseNet+ResNet Ensemble, "
        "Digital Image Processing pipeline, and Fuzzy Logic severity grading. "
        "Supports 38 disease classes across 14 crops from the PlantVillage dataset."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# CORS — allow frontend origins
frontend_url = os.getenv("FRONTEND_URL", "")
origins = ["http://localhost:3000", "http://localhost:3001"]
if frontend_url:
    origins.append(frontend_url)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request logging middleware
# ---------------------------------------------------------------------------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start) * 1000
    logger.info(
        "%s %s → %d (%.1f ms)",
        request.method, request.url.path, response.status_code, duration_ms,
    )
    return response


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """Run disease detection on an uploaded leaf image."""
    global prediction_counter

    if predictor is None:
        raise HTTPException(503, detail="Model not loaded. Please try again later.")

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            400,
            detail=f"Unsupported file type: {file.content_type}. Accepted: JPEG, PNG, WebP.",
        )

    contents = await file.read()

    if len(contents) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            413,
            detail=f"File exceeds maximum size of {MAX_FILE_SIZE_MB} MB.",
        )

    try:
        result = predictor.predict(contents)
        prediction_counter += 1
        logger.info(
            "Prediction #%d: %s (%.2f%%)",
            prediction_counter, result.disease_key, result.baseline_model.confidence,
        )
        return result
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc))
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(500, detail=f"Internal error: {exc}")


@app.get("/api/diseases")
async def get_all_diseases() -> List[Dict[str, Any]]:
    """Return information for all 38 disease classes."""
    return list(DISEASES_DB.values())


@app.get("/api/diseases/{disease_key}")
async def get_disease(disease_key: str) -> Dict[str, Any]:
    """Return information for a single disease class."""
    info = DISEASES_DB.get(disease_key)
    if info is None:
        raise HTTPException(404, detail=f"Disease '{disease_key}' not found.")
    return info


@app.get("/api/crops")
async def get_crops() -> List[Dict[str, Any]]:
    """Return summary info per crop."""
    crops: Dict[str, Dict[str, int]] = {}
    for entry in DISEASES_DB.values():
        crop = entry["crop"]
        if crop not in crops:
            crops[crop] = {"total": 0, "diseases": 0, "healthy": 0}
        crops[crop]["total"] += 1
        if entry["is_healthy"]:
            crops[crop]["healthy"] += 1
        else:
            crops[crop]["diseases"] += 1

    result = [
        {"crop": name, **counts}
        for name, counts in sorted(crops.items())
    ]
    return result


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "total_classes": 38,
        "total_crops": 14,
    }


@app.get("/api/stats")
async def get_stats():
    """Return system statistics."""
    return {
        "total_classes": 38,
        "total_crops": 14,
        "model_accuracy": 98.2,
        "total_predictions": prediction_counter,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
