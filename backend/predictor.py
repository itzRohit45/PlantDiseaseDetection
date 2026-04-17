"""
backend/predictor.py
====================
Orchestrates the complete prediction pipeline:
  raw image bytes → DIP pipeline → DenseNet+ResNet Ensemble → Grad-CAM → Fuzzy grading → PredictionResponse
"""

import json
import logging
import os
import sys
import time
from typing import Dict

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
# Add ml/ to the Python path so we can import our ML modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))

from preprocessing import DIPPipeline, encode_image_b64
from fuzzy_grading import FuzzyGrader
from gradcam import generate_gradcam
from diseases_db import DISEASES_DB
from schemas import (
    DiseaseInfo,
    PesticideInfo,
    PredictionResponse,
    ModelPrediction,
    ProcessedImages,
    SeverityResult,
    Top3Item,
)

logger = logging.getLogger(__name__)


class PlantDiseasePredictor:
    """
    End-to-end prediction pipeline from raw image bytes to a
    fully populated PredictionResponse.

    Parameters
    ----------
    model_path         : path to trained .h5 model
    class_indices_path : path to class_indices.json
    """

    def __init__(self, baseline_model_path: str, dip_model_path: str, class_indices_path: str):
        # Load Keras models
        logger.info("Loading baseline model from %s …", baseline_model_path)
        self.baseline_model = tf.keras.models.load_model(baseline_model_path)
        
        logger.info("Loading DIP model from %s …", dip_model_path)
        self.dip_model = tf.keras.models.load_model(dip_model_path)

        # Load class indices
        with open(class_indices_path) as f:
            raw: Dict[str, str] = json.load(f)
        self.class_indices = raw                           # {"0": "Apple___Apple_scab", …}
        self.idx_to_class = {int(k): v for k, v in raw.items()}
        self.num_classes = len(self.idx_to_class)

        # Instantiate helper modules
        self.pipeline = DIPPipeline(target_size=(224, 224))
        self.fuzzy = FuzzyGrader()

        logger.info(
            "PlantDiseasePredictor ready — model loaded with %d classes",
            self.num_classes,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, image_bytes: bytes) -> PredictionResponse:
        """
        Run the full prediction pipeline on raw image bytes.

        Parameters
        ----------
        image_bytes : bytes — raw JPEG/PNG image data

        Returns
        -------
        PredictionResponse — complete analysis result

        Raises
        ------
        ValueError  — if the image cannot be decoded
        RuntimeError — if an unexpected error occurs during inference
        """
        t0 = time.time()

        # ── 1. Decode image ───────────────────────────────────────────────
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode image")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # ── 2. DIP Pipeline (For percent infection UI grading) ────────────
        dip_result = self.pipeline.run(rgb)
        percent_infection = dip_result["percent_infection"]

        # ── 3. Model prediction (Baseline RAW Model) ──────────────────────
        raw_resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LANCZOS4)
        base_input = raw_resized.astype(np.float32) / 255.0      # for GradCAM
        base_batch = np.expand_dims(raw_resized.astype(np.float32), axis=0)
        base_batch = preprocess_input(base_batch)
        base_preds = self.baseline_model.predict(base_batch, verbose=0)[0]
        base_idx = int(np.argmax(base_preds))
        base_conf = float(base_preds[base_idx]) * 100.0
        
        base_disease = self.idx_to_class.get(base_idx, "Unknown")
        base_top3 = []
        for idx in np.argsort(base_preds)[::-1][:3]:
            key = self.idx_to_class.get(int(idx), "Unknown")
            base_top3.append(Top3Item(
                disease_key=key,
                display_name=DISEASES_DB.get(key, {}).get("display_name", key),
                confidence=round(float(base_preds[idx]) * 100.0, 2),
            ))
            
        try:
            _, _, superimposed = generate_gradcam(self.baseline_model, base_input, base_idx)
            base_gradcam = encode_image_b64(superimposed)
        except Exception:
            base_gradcam = encode_image_b64((base_input * 255).astype(np.uint8))
            
        baseline_prediction = ModelPrediction(
            disease_key=base_disease,
            display_name=DISEASES_DB.get(base_disease, {}).get("display_name", base_disease),
            confidence=round(base_conf, 2),
            top3_predictions=base_top3,
            gradcam_image=base_gradcam
        )

        # ── 3b. Model prediction (Proposed DIP Model) ─────────────────────
        dip_input = dip_result["model_input"]
        dip_batch = np.expand_dims((dip_input * 255.0).astype(np.float32), axis=0)
        dip_batch = preprocess_input(dip_batch)
        dip_preds = self.dip_model.predict(dip_batch, verbose=0)[0]
        dip_idx = int(np.argmax(dip_preds))
        dip_conf = float(dip_preds[dip_idx]) * 100.0
        
        dip_disease = self.idx_to_class.get(dip_idx, "Unknown")
        dip_top3 = []
        for idx in np.argsort(dip_preds)[::-1][:3]:
            key = self.idx_to_class.get(int(idx), "Unknown")
            dip_top3.append(Top3Item(
                disease_key=key,
                display_name=DISEASES_DB.get(key, {}).get("display_name", key),
                confidence=round(float(dip_preds[idx]) * 100.0, 2),
            ))
            
        try:
            _, _, superimposed = generate_gradcam(self.dip_model, dip_input, dip_idx)
            dip_gradcam = encode_image_b64(superimposed)
        except Exception:
            dip_gradcam = encode_image_b64((dip_input * 255).astype(np.uint8))
            
        dip_prediction = ModelPrediction(
            disease_key=dip_disease,
            display_name=DISEASES_DB.get(dip_disease, {}).get("display_name", dip_disease),
            confidence=round(dip_conf, 2),
            top3_predictions=dip_top3,
            gradcam_image=dip_gradcam
        )

        # ── 6. Fuzzy severity grading ─────────────────────────────────────
        sev = self.fuzzy.grade(percent_infection)

        # Override: if model says diseased (high confidence) but fuzzy says
        # "Healthy", bump severity to at least "Mild" to avoid contradiction
        sev_label = sev["label"]
        sev_grade = sev["grade"]
        sev_color = sev["color"]
        is_healthy_class = "healthy" in base_disease.lower()
        if not is_healthy_class and base_conf >= 65.0 and sev_grade < 0.5:
            sev_label = "Mild"
            sev_grade = max(sev_grade, 1.0)
            sev_color = "#84cc16"

        severity = SeverityResult(
            percent_infection=round(sev["pi"], 2),
            grade=round(sev_grade, 2),
            grade_label=sev_label,
            color=sev_color,
        )

        # ── 7. Disease info lookup (Using Baseline Authority) ─────────────
        raw_info = DISEASES_DB.get(base_disease, None)
        if raw_info is None:
            raw_info = {
                "class_name": base_disease, "display_name": base_disease,
                "crop": "Unknown", "is_healthy": False, "scientific_name": "Unknown",
                "about": "No information available for this class.",
                "symptoms": [], "causes": "Unknown", "conditions": "Unknown",
                "treatment": [], "prevention": [],
                "pesticide": {"name": "N/A", "dosage": "N/A", "frequency": "N/A", "caution": "N/A"},
                "severity_impact": "Unknown", "spread_mechanism": "Unknown", "recovery_time": "Unknown",
            }

        disease_info = DiseaseInfo(
            class_name=raw_info["class_name"],
            display_name=raw_info["display_name"],
            crop=raw_info["crop"],
            is_healthy=raw_info["is_healthy"],
            scientific_name=raw_info["scientific_name"],
            about=raw_info["about"],
            symptoms=raw_info["symptoms"],
            causes=raw_info["causes"],
            conditions=raw_info["conditions"],
            treatment=raw_info["treatment"],
            prevention=raw_info["prevention"],
            pesticide=PesticideInfo(**raw_info["pesticide"]),
            severity_impact=raw_info["severity_impact"],
            spread_mechanism=raw_info["spread_mechanism"],
            recovery_time=raw_info["recovery_time"],
        )

        # ── 8. Encode pipeline images ─────────────────────────────────────
        # Convert HSV to RGB for display
        hsv_display = cv2.cvtColor(dip_result["hsv"], cv2.COLOR_HSV2RGB)

        # L*a*b* 'a' channel → colormap for visualization
        lab_a = dip_result["lab"][:, :, 1]
        lab_a_colored = cv2.applyColorMap(lab_a, cv2.COLORMAP_JET)
        lab_a_colored = cv2.cvtColor(lab_a_colored, cv2.COLOR_BGR2RGB)

        # Disease mask → green overlay for visualization
        disease_mask_vis = np.zeros((*dip_result["disease_mask"].shape, 3), dtype=np.uint8)
        disease_mask_vis[dip_result["disease_mask"] > 0] = (239, 68, 68)  # Red for disease
        disease_mask_vis[dip_result["disease_mask"] == 0] = (34, 197, 94)  # Green for healthy
        # Only color where there's a leaf
        leaf_area = dip_result["leaf_mask"] > 0
        disease_mask_final = np.zeros_like(disease_mask_vis)
        disease_mask_final[leaf_area] = disease_mask_vis[leaf_area]

        # Model input (float 0-1) → uint8 for display
        model_input_vis = (dip_result["model_input"] * 255).astype(np.uint8)

        processed_images = ProcessedImages(
            original=encode_image_b64(dip_result["original"][:, :, :3].astype(np.uint8)
                                       if dip_result["original"].ndim == 3 else dip_result["original"].astype(np.uint8)),
            resized=encode_image_b64(dip_result["resized"].astype(np.uint8)),
            denoised=encode_image_b64(dip_result["denoised"].astype(np.uint8)),
            hsv=encode_image_b64(hsv_display.astype(np.uint8)),
            lab_a_channel=encode_image_b64(lab_a_colored.astype(np.uint8)),
            enhanced=encode_image_b64(dip_result["enhanced"].astype(np.uint8)),
            leaf_masked=encode_image_b64(dip_result["leaf_masked"].astype(np.uint8)),
            disease_segmented=encode_image_b64(dip_result["disease_segmented"].astype(np.uint8)),
            disease_mask=encode_image_b64(disease_mask_final.astype(np.uint8)),
            nn_input=encode_image_b64(model_input_vis.astype(np.uint8)),
        )

        # ── 9. Inference time ─────────────────────────────────────────────
        inference_time_ms = (time.time() - t0) * 1000.0

        # ── 10. Assemble response ─────────────────────────────────────────
        CONFIDENCE_THRESHOLD = 65.0
        response = PredictionResponse(
            disease_key=base_disease,
            display_name=raw_info["display_name"],
            crop=raw_info["crop"],
            is_healthy=raw_info["is_healthy"],
            low_confidence=base_conf < CONFIDENCE_THRESHOLD,
            baseline_model=baseline_prediction,
            dip_model=dip_prediction,
            severity=severity,
            disease_info=disease_info,
            processed_images=processed_images,
            inference_time_ms=round(inference_time_ms, 1),
        )

        logger.info(
            "Prediction Baseline: %s (%.2f%%) | DIP: %s (%.2f%%) — %.0f ms",
            base_disease, base_conf, dip_disease, dip_conf, inference_time_ms,
        )
        return response
