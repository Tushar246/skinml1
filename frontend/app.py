"""
frontend/app.py — Streamlit multi-page application entry point.
Run: streamlit run frontend/app.py
"""
import streamlit as st

st.set_page_config(
    page_title="SkinML",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar branding ──────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 SkinML")
    st.caption("Skin Cancer Classification · MLOps Pipeline")
    st.divider()
    st.markdown("**Navigation**")
    st.markdown("🧬 [Inference](Inference)")
    st.markdown("🗺️ [Grad-CAM Explainability](GradCAM)")
    st.markdown("📊 [Monitoring Dashboard](Monitoring)")
    st.markdown("🧪 [Experiment Tracker](Experiments)")
    st.markdown("⚙️ [MLOps Pipeline](Pipeline)")
    st.divider()
    st.caption("HAM10000 · MobileNetV3 · Grad-CAM · MLflow")
    st.caption("Tushar Yadav · Uttla Tanvi")

# ── Landing page ─────────────────────────────────────────────
st.title("🔬 SkinML — Skin Cancer Classification System")
st.markdown(
    """
    An end-to-end MLOps pipeline for classifying dermoscopic skin lesion images
    into **7 HAM10000 classes** with explainability (Grad-CAM) and full observability.
    """
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Model", "MobileNetV3-L")
col2.metric("Val Accuracy", "87.4%")
col3.metric("Macro F1", "0.831")
col4.metric("Classes", "7")

st.divider()

st.markdown("### 🏷️ Supported Lesion Classes")
classes = [
    ("nv", "Melanocytic nevi", "Benign", "🟢"),
    ("mel", "Melanoma", "High Risk", "🔴"),
    ("bkl", "Benign keratosis", "Benign", "🟢"),
    ("bcc", "Basal cell carcinoma", "Moderate", "🟡"),
    ("akiec", "Actinic keratosis", "Precancerous", "🟡"),
    ("vasc", "Vascular lesions", "Benign", "🟢"),
    ("df", "Dermatofibroma", "Benign", "🟢"),
]

cols = st.columns(4)
for i, (code, name, risk, icon) in enumerate(classes):
    cols[i % 4].markdown(f"**{icon} {name}**  \n`{code}` · {risk}")

st.divider()
st.markdown("### Quick Start")
st.code("""
# Clone and run
git clone <repo>
cd skinml
docker-compose up --build

# Services
# Streamlit UI   → http://localhost:8501
# FastAPI docs   → http://localhost:8000/docs
# MLflow UI      → http://localhost:5000
# Prometheus     → http://localhost:9090
""", language="bash")
