"""
backend/schemas.py
==================
Pydantic v2 models for API request/response validation.
"""

from typing import List
from pydantic import BaseModel, Field


class PesticideInfo(BaseModel):
    name: str
    dosage: str
    frequency: str
    caution: str


class DiseaseInfo(BaseModel):
    class_name: str
    display_name: str
    crop: str
    is_healthy: bool
    scientific_name: str
    about: str
    symptoms: List[str]
    causes: str
    conditions: str
    treatment: List[str]
    prevention: List[str]
    pesticide: PesticideInfo
    severity_impact: str
    spread_mechanism: str
    recovery_time: str


class SeverityResult(BaseModel):
    percent_infection: float = Field(ge=0, le=100)
    grade: float = Field(ge=0, le=4)
    grade_label: str
    color: str


class Top3Item(BaseModel):
    disease_key: str
    display_name: str
    confidence: float = Field(ge=0, le=100)


class ProcessedImages(BaseModel):
    original: str
    resized: str
    denoised: str
    hsv: str
    lab_a_channel: str
    enhanced: str
    leaf_masked: str
    disease_segmented: str
    disease_mask: str
    nn_input: str


class ModelPrediction(BaseModel):
    disease_key: str
    display_name: str
    confidence: float
    top3_predictions: List[Top3Item]
    gradcam_image: str

class PredictionResponse(BaseModel):
    disease_key: str
    display_name: str
    crop: str
    is_healthy: bool
    low_confidence: bool = Field(default=False, description="True when baseline confidence < 65%, model is uncertain")
    
    baseline_model: ModelPrediction
    dip_model: ModelPrediction

    severity: SeverityResult
    disease_info: DiseaseInfo
    processed_images: ProcessedImages
    inference_time_ms: float

class ErrorResponse(BaseModel):
    error: str
    detail: str
