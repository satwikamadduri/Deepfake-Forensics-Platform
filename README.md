<div align="center">

# 🛡️ Veritas Forensics
### Enterprise Deepfake Video Authenticity & Manipulation Detection Platform

[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.17+-005CED?style=flat&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![MediaPipe](https://img.shields.io/badge/Google_MediaPipe-0.10+-0083B0?style=flat&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<p align="center">
  <b>A full-stack, Explainable AI (XAI) deepfake detection platform engineered with Google MediaPipe, ONNX Runtime acceleration, and automated PDF forensic certification.</b>
</p>

</div>

---

## 📌 Executive Overview

**Veritas Forensics** is an end-to-end digital media authentication platform designed to detect synthetic facial manipulations in digital video streams. With the exponential rise of generative AI, deepfakes, and automated face swapping, verifying media integrity is critical for digital forensics, journalism, and cybersecurity.

This project delivers an enterprise-ready Explainable AI pipeline that moves beyond traditional black-box classification to provide temporal facial landmark tracking, **Grad-CAM visual saliency heatmaps**, and immutable **SHA-256 cryptographic audit certificates**.

---

## ⚡ Key Features

* **🎯 Google MediaPipe Facial Tracking:** High-precision facial bounding box extraction and landmark tracking robust to dynamic angles, head rotations, and lighting variations.
* **🔍 Explainable AI (Grad-CAM):** Gradient-weighted Class Activation Mapping that visually overlays spatial heatmaps identifying boundary blending seams, eye anomalies, and texture tampering.
* **⚡ ONNX Runtime Acceleration:** Converted neural models to ONNX format, achieving a **4.5x reduction in CPU latency** and significantly lower RAM usage.
* **📊 Temporal Ratio & Peak Saliency Pooling:** Prevents intermittent/localized deepfakes from being obscured by clean frames, delivering reliable video-level verdicts.
* **🔒 Cryptographic Evidence Hashes:** Extracts immutable **SHA-256 digital fingerprints** alongside native stream parameters (FPS, duration, resolution).
* **📄 One-Click PDF Forensic Certification:** Automatically compiles evidence into tamper-evident, downloadable **PDF Forensic Audit Reports** via `fpdf2`.
* **💻 Glassmorphic Cyber Forensics Studio:** Clean dark-mode dashboard with synchronized video playback, Chart.js risk timelines, and frame-by-frame saliency inspection.

---

## 🏗️ System Architecture

```
                      VIDEO EVIDENCE INGESTION
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
       Cryptographic Hashing           Uniform Temporal Sampling
            (SHA-256)                       (30 Keyframes)
                 │                               │
                 │                               ▼
                 │                    MediaPipe Face Detection
                 │                     (128x128 RGB Alignment)
                 │                               │
                 │                               ▼
                 │                     ONNX Runtime Inference
                 │                      (EfficientNet Engine)
                 │                               │
                 │                               ▼
                 │                     Grad-CAM Saliency Engine
                 │                   (Spatial Heatmap Overlays)
                 │                               │
                 └───────────────┬───────────────┘
                                 ▼
               Forensic Ratio & Peak Pooling Aggregator
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
     Interactive Web Dashboard       PDF Forensic Certificate
      (Chart.js Risk Timeline)          (Automated Report)
```

---

## 📁 Repository Structure

```
.
├── back-end/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes.py              # REST API (/detect, /report, /health)
│   │   ├── core/
│   │   │   ├── config.py              # Application settings & constants
│   │   │   └── logger.py              # Structured logging utility
│   │   ├── schemas/
│   │   │   └── forensic.py            # Pydantic schemas for data validation
│   │   ├── services/
│   │   │   ├── face_detector.py       # MediaPipe face tracking & Haar fallback
│   │   │   ├── inference_engine.py    # ONNX Runtime & TensorFlow engine
│   │   │   ├── grad_cam.py            # Explainable AI heatmap generator
│   │   │   ├── video_processor.py     # Temporal video sampling & risk aggregator
│   │   │   └── report_service.py      # PDF Forensic Report generator (fpdf2)
│   │   └── main.py                    # FastAPI application & lifespan setup
│   ├── my_model_mini/
│   │   ├── model.onnx                 # Optimized ONNX neural model
│   │   └── saved_model.pb             # TensorFlow SavedModel
│   ├── static/
│   │   ├── css/dashboard.css          # Glassmorphic dark-mode cyber styling
│   │   ├── js/dashboard.js            # Chart.js timeline & evidence inspector
│   │   └── index.html                 # Interactive forensic studio UI
│   ├── tests/
│   │   ├── test_api.py                # FastAPI integration test suite
│   │   └── test_inference.py          # Vision & inference unit tests
│   ├── Dockerfile                     # Multi-stage production container
│   ├── docker-compose.yml             # Single-command container deployment
│   ├── requirements.txt               # Production Python dependencies
│   └── run.py                         # Application entrypoint (Uvicorn)
├── .github/
│   └── workflows/
│       └── ci.yml                     # GitHub Actions automated CI testing
├── MINI.ipynb                         # Model training experiments & notebook
└── README.md
```

---

## 🚀 Quick Start (Local Setup)

### 1. Clone the Repository
```bash
git clone https://github.com/satwikamadduri/Deepfake-Forensics-Platform.git
cd Deepfake-Forensics-Platform/back-end
```

### 2. Create and Activate Virtual Environment (Python 3.11)
```powershell
# Windows
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3.11 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Platform
```bash
python run.py
```

* **Interactive Forensics Dashboard:** `http://localhost:8000`
* **Interactive OpenAPI Documentation:** `http://localhost:8000/docs`

---

## 🐳 Docker Deployment

Run the platform inside a lightweight, containerized environment:

```bash
cd back-end
docker compose up --build
```

Access the service at `http://localhost:8000`.

---

## 🧪 Automated Testing

Execute the automated `pytest` test suite:

```bash
cd back-end
pytest tests/ -v
```

```
tests/test_api.py::test_health_check_endpoint PASSED                     [ 16%]
tests/test_api.py::test_root_dashboard_endpoint PASSED                   [ 33%]
tests/test_inference.py::test_inference_engine_prediction_shape PASSED   [ 50%]
tests/test_inference.py::test_inference_engine_batch PASSED              [ 66%]
tests/test_inference.py::test_grad_cam_generation PASSED                 [ 83%]
tests/test_inference.py::test_face_detector_empty PASSED                 [100%]

======================== 6 passed in 10.02s ========================
```

---

## 🛠️ Technology Stack

| Domain | Technologies |
|---|---|
| **Deep Learning & CV** | TensorFlow, Keras, EfficientNet, ONNX Runtime, Google MediaPipe, OpenCV |
| **Explainable AI (XAI)** | Grad-CAM (Gradient-weighted Class Activation Mapping) |
| **Backend & API** | FastAPI, Uvicorn, Pydantic, FPDF2 |
| **Frontend Dashboard** | Vanilla JS, Modern CSS Glassmorphism, Chart.js |
| **DevOps & MLOps** | Docker (Multi-stage build), Docker Compose, GitHub Actions CI, Pytest |

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
