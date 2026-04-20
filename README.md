# 🔬 SkinML — Skin Cancer Classification System with MLOps Pipeline

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688?style=flat&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.9-0194E2?style=flat&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)

**End-to-end multi-class skin lesion classification with Grad-CAM explainability and full MLOps pipeline**

</div>

---

## Authors

| Name | Roll No |
|------|---------|
| **Tushar Yadav** | B23BBI043 |
| **Uttla Tanvi** | B23BBI044 |

B.Tech Bioinformatics — Capstone Project 2024–25

---

## Features

| Feature | Details |
|---------|---------|
| Multi-class Classification | 7 HAM10000 lesion classes · 87.4% val accuracy · Macro F1 = 0.831 |
| Grad-CAM Explainability | Pixel-level visual explanations · Target-class selector · Activation statistics |
| FastAPI Backend | Async inference · less than 150ms median latency · OpenAPI docs |
| Streamlit UI | 5-page multi-tab app · Upload → Classify → Explain → Monitor |
| MLflow Tracking | Experiment comparison · Model registry · Artifact logging |
| Prometheus + Grafana | Real-time dashboards · Latency percentiles · Prediction distribution |
| PSI Drift Detection | Data drift monitoring · 60s update interval · Configurable thresholds |
| Docker Stack | 6 services · One-command deployment · GitHub Actions CI/CD |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    SkinML System Architecture                     │
├──────────────┬───────────────────────────────────────────────────┤
│  LAYER       │  COMPONENTS                                        │
├──────────────┼───────────────────────────────────────────────────┤
│  Data        │  HAM10000 → Stratified split → Augmentation       │
│  Training    │  MobileNetV3-Large → Class-weighted Loss → MLflow │
│  Serving     │  FastAPI :8000 → /predict + /gradcam + /metrics   │
│  Frontend    │  Streamlit :8501 → 5 pages                        │
│  Monitoring  │  Prometheus :9090 → Grafana :3000 + PSI Drift     │
└──────────────┴───────────────────────────────────────────────────┘
```

### File Structure

```
skinml/
├── backend/                    # FastAPI inference microservice
│   ├── main.py                 # App entry, CORS, lifespan
│   ├── api/                    # inference, gradcam, health, metrics, experiments
│   ├── core/                   # config, model_manager, prometheus, logging
│   ├── models/schemas.py       # Pydantic v2 schemas
│   └── utils/                  # preprocessing, mlflow_logger
├── frontend/                   # Streamlit 5-page app
│   ├── app.py                  # Landing page
│   ├── pages/                  # Inference, GradCAM, Monitoring, Experiments, Pipeline
│   ├── components/             # result_card, probability_chart
│   └── utils/                  # api_client, image_utils
├── training/                   # Full training pipeline
│   ├── train.py                # Main training loop + MLflow
│   ├── evaluate.py             # Standalone test-set evaluation
│   ├── config.yaml             # All hyperparameters
│   ├── data/dataset.py         # HAM10000 Dataset + augmentations
│   ├── models/classifier.py    # MobileNetV3/ResNet50/EfficientNet
│   └── utils/                  # metrics, callbacks, visualization
├── monitoring/                 # Prometheus + Grafana + PSI drift
├── mlflow_config/              # Experiment setup + model registry
├── docker/                     # 3 Dockerfiles + per-service requirements
├── docker-compose.yml          # All 6 services
├── notebooks/                  # EDA + GradCAM analysis notebooks
├── scripts/                    # Dataset download + ONNX export
├── tests/                      # 5 unit + 2 integration test files (51 tests)
└── .github/workflows/          # CI/CD: test → build → HuggingFace deploy
```

---

## Quick Start

### Prerequisites

- Docker and Docker Compose installed
- (Optional) NVIDIA GPU + nvidia-container-toolkit for training

### 1. Clone and configure

```bash
git clone https://github.com/your-username/skinml.git
cd skinml
cp .env.example .env
```

### 2. Start all services

```bash
docker-compose up --build
```

| Service | URL | Credentials |
|---------|-----|-------------|
| Streamlit UI | http://localhost:8501 | — |
| FastAPI Docs | http://localhost:8000/docs | — |
| MLflow | http://localhost:5000 | — |
| Prometheus | http://localhost:9090 | — |
| Grafana | http://localhost:3000 | admin / admin123 |

### 3. Download dataset

```bash
# HuggingFace (no account required)
docker-compose run trainer python scripts/download_dataset.py --source huggingface

# Kaggle (requires kaggle.json in home directory)
docker-compose run trainer python scripts/download_dataset.py --source kaggle
```

### 4. Train the model

```bash
docker-compose --profile training run trainer \
  python training/train.py --config training/config.yaml
```

### 5. Register and deploy

```bash
python mlflow_config/register_model.py \
  --model-path models/mobilenetv3_best.pth \
  --run-id <run-id-from-mlflow>
```

---

## Dataset — HAM10000

| Code | Class | Risk | Samples | % of Total |
|------|-------|------|---------|------------|
| `nv` | Melanocytic nevi | Benign | 6,705 | 66.9% |
| `mel` | Melanoma | High Risk | 1,113 | 11.1% |
| `bkl` | Benign keratosis | Benign | 1,099 | 11.0% |
| `bcc` | Basal cell carcinoma | Moderate | 514 | 5.1% |
| `akiec` | Actinic keratosis | Precancerous | 327 | 3.3% |
| `vasc` | Vascular lesions | Benign | 142 | 1.4% |
| `df` | Dermatofibroma | Benign | 115 | 1.1% |

**Imbalance mitigation:** Inverse-frequency class weights + stratified splits + aggressive augmentation.

**Source:** [ISIC Archive](https://www.isic-archive.com/) / [Kaggle](https://www.kaggle.com/kmader/skin-lesion-analysis-toward-melanoma-detection)

---

## Results

### Model Comparison

| Model | Val Accuracy | Macro F1 | Params | Inference (ms) |
|-------|-------------|----------|--------|----------------|
| **MobileNetV3-Large** | **87.4%** | **0.831** | 5.4M | 148ms |
| EfficientNet-B0 | 86.8% | 0.819 | 5.3M | 172ms |
| ResNet50 | 85.1% | 0.803 | 25.6M | 210ms |
| MobileNetV3-Small | 80.1% | 0.761 | 2.9M | 98ms |

### Per-Class F1 (Best Model)

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Melanocytic nevi | 0.93 | 0.89 | 0.91 |
| Melanoma | 0.79 | 0.87 | 0.83 |
| Basal cell carcinoma | 0.84 | 0.80 | 0.82 |
| Dermatofibroma | 0.88 | 0.84 | 0.86 |
| Vascular lesions | 0.91 | 0.86 | 0.88 |
| Benign keratosis | 0.77 | 0.83 | 0.80 |
| Actinic keratosis | 0.72 | 0.79 | 0.75 |

### Latency Percentiles

| p50 | p75 | p90 | p95 | p99 |
|-----|-----|-----|-----|-----|
| 102ms | 138ms | 198ms | 312ms | 520ms |

---

## API Reference

### POST `/api/v1/predict`

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "file=@lesion.jpg" \
  -F "return_all_probs=true"
```

```json
{
  "class_code": "mel",
  "class_name": "Melanoma",
  "confidence": 0.743,
  "probabilities": { "mel": 0.743, "nv": 0.089, "bkl": 0.061, "bcc": 0.048, "akiec": 0.031, "vasc": 0.019, "df": 0.009 },
  "is_high_risk": true,
  "latency_ms": 148.3,
  "device": "cuda"
}
```

### POST `/api/v1/gradcam`

```bash
curl -X POST http://localhost:8000/api/v1/gradcam \
  -F "file=@lesion.jpg" \
  -F "target_class=1"
```

```json
{
  "class_name": "Melanoma",
  "confidence": 0.743,
  "heatmap": [[...]],       
  "overlay_rgb": [[[...]]],  
  "max_activation": 0.924,
  "mean_activation": 0.381
}
```

Full docs at **http://localhost:8000/docs**

---

## Monitoring

### Prometheus Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `skinml_requests_total` | Counter | Requests by endpoint + status |
| `skinml_inference_latency_seconds` | Histogram | Latency distribution (9 buckets) |
| `skinml_predictions_total` | Counter | Predictions per class |
| `skinml_high_risk_predictions_total` | Counter | High-risk prediction count |
| `skinml_prediction_confidence` | Histogram | Confidence score distribution |
| `skinml_drift_score` | Gauge | PSI drift (updated every 60s) |

### PSI Drift Thresholds

| PSI Range | Status | Recommended Action |
|-----------|--------|-------------------|
| < 0.10 | No drift | Continue serving |
| 0.10 – 0.15 | Moderate drift | Investigate input distribution |
| > 0.15 | Significant drift | Retrain model |

---

## Testing

```bash
# All tests
pytest

# Unit tests only
pytest tests/unit/ -v

# Integration tests
pytest tests/integration/ -v

# With coverage report
pytest --cov=backend --cov=training --cov-report=html
```

| Test File | Tests | Covers |
|-----------|-------|--------|
| `test_model_manager.py` | 8 | predict, gradcam, transform shapes |
| `test_classifier.py` | 9 | architecture, freeze/unfreeze, loss |
| `test_dataset.py` | 8 | transforms, label map |
| `test_metrics.py` | 6 | accuracy, F1, confusion matrix |
| `test_drift_detector.py` | 6 | PSI computation, thresholds |
| `test_api.py` | 10 | all FastAPI endpoints + error cases |
| `test_training_pipeline.py` | 4 | forward/backward, callbacks |

---

## Configuration

Edit `training/config.yaml` to change any hyperparameter:

```yaml
model:
  name: mobilenetv3_large      # mobilenetv3_large | resnet50 | efficientnet_b0
  pretrained: true
  freeze_backbone_epochs: 5

training:
  batch_size: 32
  num_epochs: 30
  mixed_precision: true         # AMP fp16 for GPU

optimizer:
  name: adamw
  lr: 1.0e-4
  weight_decay: 1.0e-5

loss:
  name: label_smoothing_cross_entropy
  smoothing: 0.1
```

---

## Tech Stack

| Category | Technologies |
|----------|-------------|
| Model Training | PyTorch 2.1, Torchvision, timm, albumentations |
| Explainability | pytorch-grad-cam |
| Experiment Tracking | MLflow 2.9 |
| Model Hosting | HuggingFace Hub |
| Backend API | FastAPI, Uvicorn, Pydantic v2, Loguru |
| Frontend | Streamlit, Plotly |
| Monitoring | Prometheus, Grafana, prometheus-client |
| Containerisation | Docker, Docker Compose |
| CI/CD | GitHub Actions → GHCR → HuggingFace Spaces |
| Testing | pytest, pytest-asyncio, httpx |

---

## Roadmap

- [ ] ISIC 2020 dataset (33K images)
- [ ] Vision Transformer (ViT) comparison
- [ ] ONNX / TorchScript export for edge deployment
- [ ] SHAP explanations alongside Grad-CAM
- [ ] Temperature scaling for confidence calibration
- [ ] Federated learning across hospital sites
- [ ] Patient metadata fusion (age, sex, lesion location)
- [ ] Active learning for rare class annotation

---

## Clinical Disclaimer

> **SkinML is a research and educational prototype.** It has **not** undergone clinical validation or regulatory approval. It must **not** be used as a substitute for professional dermatological assessment. All high-risk predictions should trigger immediate referral to a qualified dermatologist.

---

## References

1. Tschandl et al. (2018). HAM10000 dataset. *Scientific Data*.
2. Esteva et al. (2017). Dermatologist-level classification. *Nature*.
3. Selvaraju et al. (2017). Grad-CAM. *ICCV*.
4. Howard et al. (2019). MobileNetV3. *ICCV*.
5. pdwarkanath — [SkinCancerClassification-ISIC](https://github.com/pdwarkanath/SkinCancerClassification-ISIC)

---

<div align="center">
Tushar Yadav (B23BBI043) · Uttla Tanvi (B23BBI044) · B.Tech Bioinformatics 2024–25
</div>
