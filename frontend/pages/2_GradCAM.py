"""
frontend/pages/2_GradCAM.py
Dedicated Grad-CAM explainability page with target class selector.
"""
import io

import numpy as np
import streamlit as st
from PIL import Image

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from frontend.utils.api_client import APIClient

st.set_page_config(page_title="Grad-CAM · SkinML", layout="wide")
st.title("🗺️ Grad-CAM Explainability")
st.caption(
    "Gradient-weighted Class Activation Mapping highlights the image regions "
    "most influential to the model's prediction."
)

client = APIClient()

CLASS_OPTIONS = {
    "Auto (top predicted class)": None,
    "Melanocytic nevi (nv)": 0,
    "Melanoma (mel)": 1,
    "Benign keratosis (bkl)": 2,
    "Basal cell carcinoma (bcc)": 3,
    "Actinic keratosis (akiec)": 4,
    "Vascular lesions (vasc)": 5,
    "Dermatofibroma (df)": 6,
}

with st.sidebar:
    st.header("⚙️ Grad-CAM Settings")
    target_label = st.selectbox("Target class for activation", list(CLASS_OPTIONS.keys()))
    target_class = CLASS_OPTIONS[target_label]
    st.info("Targeting a specific class shows what features the model uses to recognise it, even if it's not the top prediction.")

uploaded = st.file_uploader("Upload dermoscopic image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Original")
        st.image(image, use_column_width=True)

    run = st.button("🗺️ Generate Grad-CAM", type="primary")

    if run:
        with st.spinner("Computing gradients and generating heatmap..."):
            img_bytes = io.BytesIO()
            image.save(img_bytes, format="JPEG")
            result = client.gradcam(img_bytes.getvalue(), target_class=target_class)

        if result:
            overlay = np.array(result["overlay_rgb"], dtype=np.uint8)
            heatmap = np.array(result["heatmap"], dtype=np.float32)

            with col2:
                st.subheader("Grad-CAM Overlay")
                st.image(overlay, use_column_width=True)

            with col3:
                st.subheader("Raw Heatmap")
                # Normalise heatmap to [0,255] for display
                heatmap_vis = (heatmap * 255).astype(np.uint8)
                st.image(heatmap_vis, use_column_width=True, clamp=True)

            st.divider()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Predicted class", result["class_name"])
            c2.metric("Confidence", f"{result['confidence']:.1%}")
            c3.metric("Max activation", f"{result['max_activation']:.3f}")
            c4.metric("Mean activation", f"{result['mean_activation']:.3f}")

            # Activation histogram
            st.subheader("Activation Distribution")
            import plotly.express as px
            flat = heatmap.flatten()
            fig = px.histogram(x=flat, nbins=50, labels={"x": "Activation value", "y": "Pixel count"},
                               color_discrete_sequence=["#378ADD"])
            fig.update_layout(height=250, margin=dict(t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("Grad-CAM failed. Ensure the backend is running.")
else:
    st.info("Upload a dermoscopic image to generate Grad-CAM explanations.")
