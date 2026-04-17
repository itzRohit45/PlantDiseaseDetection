import axios from "axios";
import type {
  PredictionResponse,
  DiseaseInfo,
  CropInfo,
} from "./types";

const api = axios.create({
  baseURL: process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000",
  timeout: 60000,
});

api.interceptors.response.use(
  (res) => res,
  (error) => {
    const detail =
      error.response?.data?.detail ||
      error.response?.data?.error ||
      error.message ||
      "An unexpected error occurred";
    return Promise.reject(new Error(detail));
  }
);

export async function predictDisease(file: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const { data } = await api.post<PredictionResponse>("/api/predict", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
}

export async function getAllDiseases(): Promise<DiseaseInfo[]> {
  const { data } = await api.get<DiseaseInfo[]>("/api/diseases");
  return data;
}

export async function getDisease(diseaseKey: string): Promise<DiseaseInfo> {
  const { data } = await api.get<DiseaseInfo>(`/api/diseases/${diseaseKey}`);
  return data;
}

export async function getCrops(): Promise<CropInfo[]> {
  const { data } = await api.get<CropInfo[]>("/api/crops");
  return data;
}

export async function getStats(): Promise<Record<string, number | string>> {
  const { data } = await api.get("/api/stats");
  return data;
}

export async function healthCheck(): Promise<Record<string, unknown>> {
  const { data } = await api.get("/api/health");
  return data;
}

export default api;
