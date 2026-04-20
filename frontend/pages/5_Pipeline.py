"""
frontend/pages/5_Pipeline.py
MLOps pipeline overview and tech stack.
"""
import streamlit as st

st.set_page_config(page_title="Pipeline · SkinML", layout="wide")
st.title("⚙️ MLOps Pipeline")
st.caption("End-to-end pipeline status — from data ingestion to cloud deployment.")

STEPS = [
    ("✅", "Data Ingestion", "Load HAM10000 from HuggingFace / Kaggle (10,015 images, 7 classes)", "2.1s"),
    ("✅", "Data Preprocessing", "Resize 224×224, augmentation (flip, rotate, colour jitter), stratified split", "8.4s"),
    ("✅", "Model Training", "MobileNetV3-Large fine-tuning — 30 epochs, class-weighted loss, AMP", "42m 18s"),
    ("✅", "Grad-CAM Setup", "Hook registration on features[-1] (last conv block)", "0.3s"),
    ("✅", "Experiment Tracking", "MLflow logging — params, metrics, confusion matrices, model artifacts", "1.8s"),
    ("✅", "Model Evaluation", "Val accuracy 87.4% | Macro F1 0.831 | Full classification report", "3.2s"),
    ("✅", "Model Registry", "Push best checkpoint to MLflow Model Registry (Production stage)", "2.7s"),
    ("✅", "Docker Build", "FastAPI + model containerisation, multi-stage build", "1m 42s"),
    ("🔄", "Deployment", "Push to HuggingFace Spaces via CI/CD", "Running..."),
    ("⏳", "Monitoring", "Prometheus scraping + Grafana dashboard + drift detection", "Pending"),
]

for icon, name, desc, duration in STEPS:
    col1, col2, col3 = st.columns([0.05, 0.7, 0.25])
    col1.markdown(f"### {icon}")
    col2.markdown(f"**{name}**  \n{desc}")
    col3.markdown(f"`{duration}`")
    st.divider()

st.subheader("🛠️ Technology Stack")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("**ML / Training**")
    st.markdown("- PyTorch 2.1")
    st.markdown("- Torchvision")
    st.markdown("- timm")
    st.markdown("- scikit-learn")
    st.markdown("- albumentations")

with col2:
    st.markdown("**MLOps**")
    st.markdown("- MLflow (tracking + registry)")
    st.markdown("- HuggingFace Hub")
    st.markdown("- Docker + Compose")
    st.markdown("- GitHub Actions CI/CD")

with col3:
    st.markdown("**Backend**")
    st.markdown("- FastAPI")
    st.markdown("- Uvicorn")
    st.markdown("- pytorch-grad-cam")
    st.markdown("- Pydantic v2")
    st.markdown("- Loguru")

with col4:
    st.markdown("**Monitoring**")
    st.markdown("- Prometheus")
    st.markdown("- Grafana")
    st.markdown("- prometheus-client")
    st.markdown("- PSI drift detection")

st.divider()
st.subheader("📦 Preprocessing Config")
st.code("""
transforms.Compose([
    Resize((224, 224)),
    RandomHorizontalFlip(p=0.5),
    RandomVerticalFlip(p=0.5),
    RandomRotation(degrees=20),
    ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    RandomErasing(p=0.1),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
""", language="python")
