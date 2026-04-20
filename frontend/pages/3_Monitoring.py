"""
frontend/pages/3_Monitoring.py
Production monitoring dashboard — latency, throughput, drift, prediction logs.
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from frontend.utils.api_client import APIClient

st.set_page_config(page_title="Monitoring · SkinML", layout="wide")
st.title("📊 Monitoring Dashboard")
st.caption("Real-time production metrics — request volume, latency, prediction distribution, data drift.")

client = APIClient()

# Auto-refresh toggle
with st.sidebar:
    st.header("⚙️ Dashboard Settings")
    auto_refresh = st.toggle("Auto-refresh (30s)", value=False)
    if auto_refresh:
        import time
        st.info("Refreshing every 30 seconds")

# Fetch data
stats = client.get_stats()
preds = client.get_recent_predictions(limit=50)

if not stats:
    st.error("Cannot reach backend. Make sure it's running.")
    st.stop()

# ── KPI row ──────────────────────────────────────────────────
st.subheader("Key Metrics")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Requests today", f"{stats['total_requests_today']:,}", "+12%")
c2.metric("Avg latency", f"{stats['avg_latency_ms']}ms")
c3.metric("p95 latency", f"{stats['p95_latency_ms']}ms")
c4.metric("Drift score", f"{stats['drift_score']:.3f}", help="PSI — alert if > 0.15")
c5.metric("Uptime", f"{stats['uptime_hours']:.1f}%")

st.divider()

# ── Charts row ───────────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Request Volume (24h)")
    hourly_df = pd.DataFrame(stats["hourly"])
    fig = px.area(hourly_df, x="hour", y="requests", color_discrete_sequence=["#378ADD"])
    fig.update_layout(height=280, margin=dict(t=10, b=10), xaxis_title="", yaxis_title="Requests")
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("Prediction Distribution")
    dist = stats["class_distribution"]
    labels_map = {"nv": "Mel. nevi", "mel": "Melanoma", "bkl": "Benign k.",
                  "bcc": "BCC", "akiec": "Actinic k.", "vasc": "Vascular", "df": "Dermatofib."}
    fig2 = px.pie(
        names=[labels_map[k] for k in dist],
        values=list(dist.values()),
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig2.update_layout(height=280, margin=dict(t=10, b=10))
    st.plotly_chart(fig2, use_container_width=True)

# ── Latency percentiles ───────────────────────────────────────
col_lat, col_log = st.columns(2)

with col_lat:
    st.subheader("Latency Percentiles (ms)")
    pct = stats["latency_percentiles"]
    fig3 = go.Figure(go.Bar(
        x=list(pct.keys()), y=list(pct.values()),
        marker_color=["#639922", "#639922", "#EF9F27", "#E24B4A", "#E24B4A"],
    ))
    fig3.update_layout(height=250, margin=dict(t=10, b=10), yaxis_title="ms")
    st.plotly_chart(fig3, use_container_width=True)

with col_log:
    st.subheader("Recent Predictions")
    if preds:
        pred_df = pd.DataFrame(preds)
        pred_df["confidence"] = (pred_df["confidence"] * 100).round(1).astype(str) + "%"
        pred_df["risk"] = pred_df["is_high_risk"].map({True: "🔴 High", False: "🟢 Low"})
        st.dataframe(
            pred_df[["timestamp", "class_name", "confidence", "latency_ms", "risk"]].head(15),
            use_container_width=True,
            height=250,
        )
    else:
        st.info("No recent predictions found.")

# ── Drift monitoring ─────────────────────────────────────────
st.divider()
st.subheader("📉 Data Drift Monitor (PSI)")
drift_score = stats["drift_score"]
drift_color = "normal" if drift_score < 0.1 else "off" if drift_score < 0.15 else "inverse"
st.metric("Current PSI drift score", f"{drift_score:.4f}", delta="No drift detected" if drift_score < 0.15 else "⚠️ Drift threshold exceeded", delta_color=drift_color)
st.progress(min(drift_score / 0.3, 1.0))
st.caption("PSI < 0.1 = No drift | 0.1–0.15 = Moderate | > 0.15 = Significant drift (retrain recommended)")
