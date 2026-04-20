"""
frontend/pages/1_Inference.py
Upload an image → validate → classify → display results.

New in this version
───────────────────
• Pre-upload guidance panel (what image to submit, size, format, etc.)
• Client-side image pre-checks (size, dimensions) before sending to backend
• Friendly "not a lesion" banner when validator rejects the image
• Non-fatal warnings (e.g. greyscale) shown as advisory banners
• Dedicated result layout for valid vs. invalid images
"""
from __future__ import annotations

import io
from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from frontend.utils.api_client import APIClient
from frontend.components.result_card import render_result_card
from frontend.components.probability_chart import render_probability_chart

# ── Page config ───────────────────────────────────────────────
st.set_page_config(page_title="Inference · SkinML", layout="wide")
st.title("🧬 Skin Lesion Classification")
st.caption(
    "Upload a dermoscopic image to classify it into one of 7 HAM10000 lesion categories."
)

client = APIClient()

# ─────────────────────────────────────────────────────────────
# SIDEBAR — settings
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    show_all_probs = st.toggle("Show all class probabilities", value=True)
    show_gradcam   = st.toggle("Show Grad-CAM after inference", value=True)
    st.divider()
    st.caption("Model: MobileNetV3-Large v2.1.0")

# ─────────────────────────────────────────────────────────────
# IMAGE SUBMISSION GUIDELINES (always visible above the uploader)
# ─────────────────────────────────────────────────────────────
with st.expander("📋 Image submission guidelines — read before uploading", expanded=True):
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("#### ✅ Accepted images")
        st.markdown(
            """
- **Dermoscopic / dermatoscope photos** of a single skin lesion
- Close-up smartphone photos of a mole, spot, or skin growth  
  *(dermatoscope not required, but preferred)*
- **Formats:** JPEG, JPG, PNG
- **File size:** 2 KB – 10 MB
- **Resolution:** at least 64 × 64 px, ideally 224 × 224 px or larger
- **Aspect ratio:** roughly square or standard rectangular (max 4:1 ratio)
- **Colour:** colour images strongly preferred; greyscale is accepted
            """
        )

    with col_b:
        st.markdown("#### ❌ Rejected images")
        st.markdown(
            """
- X-rays, MRI scans, CT scans, histology slides
- Screenshots, charts, diagrams, or illustrations
- Images of body parts **without** a visible lesion
- Panoramic / extreme wide-angle photos
- Blank, mostly-white, or mostly-black images
- Corrupted or non-image files renamed to `.jpg`
- Images smaller than 64 × 64 px
- Files larger than 10 MB
            """
        )

    with col_c:
        st.markdown("#### 💡 Tips for best results")
        st.markdown(
            """
- Centre the lesion in the frame
- Use good lighting — avoid harsh shadows or glare
- Keep the camera steady and in focus
- Include a small border of surrounding skin
- Avoid excessive zooming that introduces blur
- If using a dermatoscope, apply immersion gel to reduce reflections
- The model was trained on the **HAM10000** dataset  
  (ages 20–85, diverse skin tones, lesion types 1–3 cm)
            """
        )

    st.info(
        "⚕️ **Disclaimer:** This tool is for research and educational purposes only. "
        "It is **not** a medical device and must not be used as a substitute for "
        "professional clinical assessment. Always consult a qualified dermatologist.",
        icon="⚠️",
    )

# ─────────────────────────────────────────────────────────────
# UPLOAD ZONE
# ─────────────────────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.subheader("📤 Upload Image")

    uploaded = st.file_uploader(
        "Choose a dermoscopic image",
        type=["jpg", "jpeg", "png"],
        help="JPEG or PNG, 2 KB – 10 MB, at least 64×64 px",
        label_visibility="collapsed",
    )

    if uploaded:
        # ── Client-side pre-checks ────────────────────────────
        file_bytes = uploaded.read()
        size_kb = len(file_bytes) / 1024

        client_error: Optional[str] = None
        if size_kb < 2:
            client_error = f"File is too small ({size_kb:.1f} KB). Minimum is 2 KB."
        elif size_kb > 10_240:
            client_error = f"File is too large ({size_kb/1024:.1f} MB). Maximum is 10 MB."
        else:
            try:
                img_check = Image.open(io.BytesIO(file_bytes))
                w, h = img_check.size
                if w < 64 or h < 64:
                    client_error = (
                        f"Image resolution ({w}×{h} px) is too low. "
                        "Please upload at least a 64×64 px image."
                    )
                elif max(w / h, h / w) > 4:
                    client_error = (
                        f"Aspect ratio ({w}:{h}) is too extreme. "
                        "Please crop the image to a more square shape."
                    )
            except Exception:
                client_error = "Could not read the image file. Please upload a valid JPEG or PNG."

        if client_error:
            st.error(f"❌ {client_error}")
            run_btn = False
        else:
            image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            st.image(image, caption=f"Uploaded · {uploaded.name} · {size_kb:.0f} KB", use_column_width=True)

            # Show basic image info
            w, h = image.size
            info_cols = st.columns(3)
            info_cols[0].metric("Width", f"{w} px")
            info_cols[1].metric("Height", f"{h} px")
            info_cols[2].metric("Size", f"{size_kb:.0f} KB")

            run_btn = st.button("🔬 Run Inference", type="primary", use_container_width=True)
    else:
        st.info("Upload a skin lesion image to begin. See the guidelines above ↑")
        run_btn = False
        file_bytes = None
        image = None

# ─────────────────────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────────────────────
with col_result:
    st.subheader("📊 Results")

    if uploaded and not client_error and run_btn:
        with st.spinner("Running model inference…"):
            img_bytes = io.BytesIO()
            image.save(img_bytes, format="JPEG", quality=92)
            img_bytes.seek(0)

            result = client.predict(img_bytes.getvalue(), return_all_probs=show_all_probs)

        if result is None:
            st.error("Inference failed. Check that the backend is running.")

        elif not result.get("is_valid_lesion", True):
            # ── NOT A LESION ──────────────────────────────────
            st.error("🚫 Image not recognised as a skin lesion")
            st.markdown(
                f"""
<div style="background:#fff3cd;border-left:4px solid #ffc107;
            padding:1rem;border-radius:6px;margin-top:.5rem">
<b>Reason:</b> {result.get("validation_message", "Unknown")}
</div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("---")
            st.markdown("#### What to do next")
            st.markdown(
                """
1. Make sure you are uploading a **close-up photo of a skin lesion** (mole, spot, growth).
2. Check the **Image submission guidelines** above for accepted formats and sizes.
3. If you believe your image is valid, try re-saving it as a JPEG with a photo editor and re-uploading.
                """
            )
            for w_msg in result.get("validation_warnings", []):
                st.warning(w_msg)

        else:
            # ── VALID LESION — show classification ────────────
            for w_msg in result.get("validation_warnings", []):
                st.warning(f"⚠️ Advisory: {w_msg}")

            render_result_card(result)

            if show_all_probs and result.get("probabilities"):
                render_probability_chart(result["probabilities"])

            # Grad-CAM
            if show_gradcam:
                with st.spinner("Generating Grad-CAM explanation…"):
                    img_bytes.seek(0)
                    gradcam_result = client.gradcam(img_bytes.getvalue())

                if gradcam_result:
                    st.subheader("🗺️ Grad-CAM Explanation")
                    st.caption("Highlighted regions drove the model's prediction.")
                    overlay = np.array(gradcam_result["overlay_rgb"], dtype=np.uint8)
                    st.image(overlay, caption="Activation heatmap overlay", use_column_width=True)
                    col_a2, col_b2 = st.columns(2)
                    col_a2.metric("Max activation",  f"{gradcam_result['max_activation']:.3f}")
                    col_b2.metric("Mean activation", f"{gradcam_result['mean_activation']:.3f}")

    elif not uploaded:
        st.markdown(
            "<div style='color:#888;padding:2rem;text-align:center;'>"
            "Upload an image and click <b>Run Inference</b></div>",
            unsafe_allow_html=True,
        )
