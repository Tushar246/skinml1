"""
frontend/components/result_card.py
Renders the prediction result card in Streamlit.
"""
import streamlit as st

RISK_CONFIG = {
    True:  {"label": "⚠️ HIGH RISK",  "color": "#E24B4A", "bg": "#FCEBEB"},
    False: {"label": "✅ LOW RISK",   "color": "#639922", "bg": "#EAF3DE"},
}

CLASS_DESCRIPTIONS = {
    "mel":   "Melanoma — malignant melanocytic tumour. Early detection critical.",
    "nv":    "Melanocytic nevi — common benign mole. Monitor for changes.",
    "bcc":   "Basal cell carcinoma — most common skin cancer. Rarely metastasises.",
    "akiec": "Actinic keratosis — UV-induced precancerous lesion. Treat promptly.",
    "bkl":   "Benign keratosis — warty, waxy, harmless growth.",
    "df":    "Dermatofibroma — firm, benign fibrohistiocytic nodule.",
    "vasc":  "Vascular lesion — cherry angioma or similar. Benign.",
}


def render_result_card(result: dict):
    risk = result.get("is_high_risk", False)
    cfg = RISK_CONFIG[bool(risk)]

    class_name = result.get("class_name", "Unknown")
    class_code = result.get("class_code", "")
    confidence = result.get("confidence")
    latency    = result.get("latency_ms")
    device     = (result.get("device") or "cpu").upper()

    st.markdown(
        f"""
        <div style="background:{cfg['bg']};border-left:4px solid {cfg['color']};
                    padding:12px 16px;border-radius:8px;margin-bottom:12px;">
            <div style="font-size:18px;font-weight:600;color:{cfg['color']};">{cfg['label']}</div>
            <div style="font-size:22px;font-weight:700;margin:4px 0;">{class_name}</div>
            <div style="font-size:14px;color:#555;">{CLASS_DESCRIPTIONS.get(class_code, '')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Confidence", f"{confidence:.1%}" if confidence is not None else "—")
    col2.metric("Latency",    f"{latency}ms"       if latency    is not None else "—")
    col3.metric("Device",     device)

    if risk:
        st.warning(
            "⚠️ This lesion has been classified as high-risk. "
            "Please consult a qualified dermatologist for clinical assessment. "
            "This tool is for research/educational purposes only."
        )
