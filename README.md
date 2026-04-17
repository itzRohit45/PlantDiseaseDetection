# 🌿 PlantGuard AI — Plant Disease Detection System

> AI-powered plant disease detection using **EfficientNetB3**, **10-step DIP pipeline**, and **Fuzzy Logic severity grading**. Supporting **38 disease classes** across **14 crops**.

## 📄 Research Foundation

Based on: *"Analysis of Diseased Leaf Images using Digital Image Processing Techniques and SVM Classifier and Disease Severity Measurements using Fuzzy Logic"* — IJSER, Volume 11, Issue 8, August 2020, by Alakananda Mukherjee, IIEST Shibpur.

**Our Extensions:**
| Paper | Our System |
|---|---|
| SVM Classifier | EfficientNetB3 (12M params, 98%+ accuracy) |
| 2 Potato Diseases | 38 Classes, 14 Crops (full PlantVillage) |
| No Explainability | Grad-CAM Visualization |
| No Web Interface | Next.js 14 + FastAPI Full-Stack App |

---

## 🏗️ Architecture

```
plant-disease-detection/
├── ml/                          # Machine Learning Pipeline
│   ├── preprocessing.py         # 10-step DIP pipeline
│   ├── model.py                 # EfficientNetB3 + Custom CNN
│   ├── train.py                 # Two-phase training
│   ├── evaluate.py              # Confusion matrix, F1 charts
│   ├── gradcam.py               # Grad-CAM explainability
│   ├── fuzzy_grading.py         # Mamdani FIS severity grading
│   └── requirements.txt
├── backend/                     # FastAPI REST API
│   ├── main.py                  # FastAPI app (6 endpoints)
│   ├── predictor.py             # Prediction orchestrator
│   ├── diseases_db.py           # 38-entry disease database
│   ├── schemas.py               # Pydantic v2 models
│   └── requirements.txt
├── frontend/                    # Next.js 14 Web App
│   ├── app/                     # Pages (home, detect, diseases, about)
│   ├── components/              # React components
│   ├── lib/                     # API client + TypeScript types
│   ├── package.json
│   └── tailwind.config.ts
├── models/                      # Trained model files (from Kaggle)
├── docker-compose.yml
├── Dockerfile.backend
├── Dockerfile.frontend
└── README.md
```

---

## 🚀 Quick Start

### 1. Train the Model (Kaggle)

Upload `ml/` folder to Kaggle, install dependencies, and run:
```bash
pip install -r requirements.txt
python train.py
```
Download `efficientnet_plant_disease.h5` and `class_indices.json` to `models/`.

### 2. Run Backend
```bash
cd backend
pip install -r requirements.txt
MODEL_PATH=../models/efficientnet_plant_disease.h5 \
CLASS_INDICES_PATH=../models/class_indices.json \
python main.py
# → http://localhost:8000
```

### 3. Run Frontend
```bash
cd frontend
npm install
npm run dev
# → http://localhost:3000
```

### 4. Docker (Production)
```bash
docker-compose up --build
# Backend → :8000, Frontend → :3000
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/predict` | Upload image → full analysis |
| `GET` | `/api/diseases` | All 38 disease entries |
| `GET` | `/api/diseases/{key}` | Single disease details |
| `GET` | `/api/crops` | Crop summary statistics |
| `GET` | `/api/stats` | System statistics |
| `GET` | `/api/health` | Health check |

---

## 🔬 10-Step DIP Pipeline

1. **Image Acquisition** — Load from file/bytes/base64
2. **Resize** — LANCZOS4 to 256×256 with reflection padding
3. **Denoise** — Median filter (kernel=3)
4. **Color Conversion** — RGB → HSV + L\*a\*b\*
5. **CLAHE Enhancement** — On L-channel (clip=2.0, 8×8 tiles)
6. **Leaf Masking** — HSV green range + morphological ops
7. **K-Means Segmentation** — K=5 on a\* channel for disease spots
8. **GLCM Features** — 13 texture features (contrast, energy, etc.)
9. **Severity Calculation** — PI = (AD/AT) × 100
10. **Model Input** — Resize to 224×224, normalize [0,1]

---

## 🧠 Model: EfficientNetB3

- **Architecture:** EfficientNetB3 backbone (pretrained ImageNet) + custom head
- **Training:** Two-phase — Phase 1: frozen backbone (10 epochs), Phase 2: fine-tune last 30 layers (40 epochs)
- **Augmentation:** RandomFlip, Rotation, Zoom, Contrast, Brightness, Translation
- **Optimizer:** Adam (Phase 1: 1e-3, Phase 2: 1e-5)
- **Expected Accuracy:** 98%+ Top-1 on PlantVillage

---

## 🌱 Supported Crops (14)

Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato

---

## 📊 Fuzzy Logic Severity Grading

Uses Mamdani FIS with centroid defuzzification:

| Grade | Label | PI Range | Color |
|---|---|---|---|
| 0 | Healthy | 0–10% | 🟢 Green |
| 1 | Mild | 10–30% | 🟡 Lime |
| 2 | Moderate | 20–50% | 🟠 Amber |
| 3 | Severe | 40–70% | 🔴 Orange |
| 4 | Critical | 60–100% | ⛔ Red |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| ML Framework | TensorFlow / Keras |
| Image Processing | OpenCV, scikit-image |
| Fuzzy Logic | scikit-fuzzy |
| Backend | FastAPI, Uvicorn |
| Frontend | Next.js 14, React 18 |
| Styling | Tailwind CSS 3 |
| Animations | Framer Motion |
| Charts | Recharts |
| Deployment | Docker, Docker Compose |
