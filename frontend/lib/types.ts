export interface PesticideInfo {
  name: string;
  dosage: string;
  frequency: string;
  caution: string;
}

export interface DiseaseInfo {
  class_name: string;
  display_name: string;
  crop: string;
  is_healthy: boolean;
  scientific_name: string;
  about: string;
  symptoms: string[];
  causes: string;
  conditions: string;
  treatment: string[];
  prevention: string[];
  pesticide: PesticideInfo;
  severity_impact: string;
  spread_mechanism: string;
  recovery_time: string;
}

export interface SeverityResult {
  percent_infection: number;
  grade: number;
  grade_label: string;
  color: string;
}

export interface Top3Item {
  disease_key: string;
  display_name: string;
  confidence: number;
}

export interface ProcessedImages {
  original: string;
  resized: string;
  denoised: string;
  hsv: string;
  lab_a_channel: string;
  enhanced: string;
  leaf_masked: string;
  disease_segmented: string;
  disease_mask: string;
  nn_input: string;
}

export interface ModelPrediction {
  disease_key: string;
  display_name: string;
  confidence: number;
  top3_predictions: Top3Item[];
  gradcam_image: string;
}

export interface PredictionResponse {
  disease_key: string;
  display_name: string;
  crop: string;
  is_healthy: boolean;
  low_confidence: boolean;
  baseline_model: ModelPrediction;
  dip_model: ModelPrediction;
  severity: SeverityResult;
  disease_info: DiseaseInfo;
  processed_images: ProcessedImages;
  inference_time_ms: number;
}

export interface CropInfo {
  crop: string;
  total: number;
  diseases: number;
  healthy: number;
}

export interface ApiError {
  error: string;
  detail: string;
}
