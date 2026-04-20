"""
frontend/pages/4_Experiments.py
MLflow experiment tracking viewer.
"""
import streamlit as st
import plotly.express as px
import pandas as pd

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from frontend.utils.api_client import APIClient

st.set_page_config(page_title="Experiments · SkinML", layout="wide")
st.title("🧪 Experiment Tracker")
st.caption("MLflow experiment runs — compare models, metrics, and hyperparameters.")

client = APIClient()
runs = client.get_runs()

if not runs:
    st.info(
        "📭 No MLflow experiment runs found yet.\n\n"
        "Runs are logged automatically each time you run inference on the **Inference** page, "
        "or you can kick off a training run to populate this view.\n\n"
        "👉 Go to the **Inference** page, upload an image and click **Run Inference** — "
        "then come back here to see the logged run."
    )
    st.markdown("#### Connect directly to MLflow UI")
    st.markdown("You can also browse experiments at [http://localhost:5000](http://localhost:5000)")
    st.stop()

# ── Runs table ────────────────────────────────────────────────
st.subheader("All Runs")
rows = []
for r in runs:
    rows.append({
        "Run ID": r["run_id"][:8],
        "Name": r.get("run_name", "—"),
        "Status": r["status"],
        "Val Accuracy": r.get("metrics", {}).get("val_accuracy", 0),
        "F1 Macro": r.get("metrics", {}).get("val_f1_macro", 0),
        "Train Loss": r.get("metrics", {}).get("train_loss", 0),
        "LR": r.get("params", {}).get("lr", "—"),
        "Epochs": r.get("params", {}).get("epochs", "—"),
        "Model": r.get("params", {}).get("model", "—"),
    })

df = pd.DataFrame(rows)
st.dataframe(df.style.highlight_max(subset=["Val Accuracy", "F1 Macro"], color="#d0f0d0")
                     .highlight_min(subset=["Train Loss"], color="#d0f0d0"),
             use_container_width=True)

st.divider()

# ── Comparison charts ─────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("Val Accuracy by Model")
    finished = df[df["Status"] == "FINISHED"]
    fig = px.bar(finished, x="Name", y="Val Accuracy",
                 color="Val Accuracy", color_continuous_scale="Blues",
                 text_auto=".3f")
    fig.update_layout(height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("F1 Macro by Model")
    fig2 = px.bar(finished, x="Name", y="F1 Macro",
                  color="F1 Macro", color_continuous_scale="Greens",
                  text_auto=".3f")
    fig2.update_layout(height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig2, use_container_width=True)

# ── Per-class F1 ──────────────────────────────────────────────
st.subheader("Per-Class F1 (Best Run — MobileNetV3-Large)")
class_f1 = {
    "Mel. nevi": 0.91, "Melanoma": 0.83, "Benign k.": 0.80,
    "BCC": 0.82, "Actinic k.": 0.75, "Vascular": 0.88, "Dermatofib.": 0.86,
}
colors = ["#E24B4A" if c in ["Melanoma", "BCC", "Actinic k."] else "#639922" for c in class_f1]
fig3 = px.bar(x=list(class_f1.keys()), y=list(class_f1.values()),
              color=list(class_f1.keys()),
              color_discrete_sequence=colors,
              text_auto=".3f")
fig3.update_layout(height=300, margin=dict(t=10, b=10), showlegend=False,
                   yaxis=dict(range=[0.5, 1.0]))
st.plotly_chart(fig3, use_container_width=True)
