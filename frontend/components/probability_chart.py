"""
frontend/components/probability_chart.py
Horizontal bar chart of class probabilities.
"""
import plotly.graph_objects as go
import streamlit as st

CLASS_LABELS = {
    "nv":    "Melanocytic nevi",
    "mel":   "Melanoma",
    "bkl":   "Benign keratosis",
    "bcc":   "Basal cell carcinoma",
    "akiec": "Actinic keratosis",
    "vasc":  "Vascular lesions",
    "df":    "Dermatofibroma",
}

HIGH_RISK = {"mel", "bcc", "akiec"}


def render_probability_chart(probabilities: dict):
    st.subheader("Class Probabilities")

    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    labels = [CLASS_LABELS.get(k, k) for k, _ in sorted_probs]
    values = [v * 100 for _, v in sorted_probs]
    codes = [k for k, _ in sorted_probs]
    colors = ["#E24B4A" if c in HIGH_RISK else "#378ADD" for c in codes]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        height=280,
        margin=dict(t=10, b=10, l=10, r=60),
        xaxis=dict(range=[0, 110], title="Probability (%)"),
        yaxis=dict(autorange="reversed"),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)
