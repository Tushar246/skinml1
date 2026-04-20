"""
frontend/utils/api_client.py
HTTP client for communicating with the FastAPI backend.
"""
from __future__ import annotations

import os
from typing import Optional

import httpx
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
TIMEOUT = 120.0  # CPU inference can be slow


class APIClient:
    def __init__(self, base_url: str = BACKEND_URL):
        self.base = base_url.rstrip("/")

    def _client(self) -> httpx.Client:
        return httpx.Client(base_url=self.base, timeout=TIMEOUT)

    # ── Inference ─────────────────────────────────────────────

    def predict(self, image_bytes: bytes, return_all_probs: bool = True) -> Optional[dict]:
        try:
            with self._client() as c:
                resp = c.post(
                    "/api/v1/predict",
                    files={"file": ("image.jpg", image_bytes, "image/jpeg")},
                    data={"return_all_probs": str(return_all_probs).lower()},
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.ConnectError:
            st.error("❌ Cannot connect to backend. Is it running at " + self.base + "?")
        except httpx.HTTPStatusError as e:
            st.error(f"❌ Backend error {e.response.status_code}: {e.response.text}")
        except Exception as e:
            st.error(f"❌ Unexpected error: {e}")
        return None

    def gradcam(self, image_bytes: bytes, target_class: Optional[int] = None) -> Optional[dict]:
        try:
            data = {}
            if target_class is not None:
                data["target_class"] = str(target_class)
            with self._client() as c:
                resp = c.post(
                    "/api/v1/gradcam",
                    files={"file": ("image.jpg", image_bytes, "image/jpeg")},
                    data=data,
                )
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            st.error(f"❌ Grad-CAM error: {e}")
        return None

    # ── Monitoring ────────────────────────────────────────────

    def get_stats(self) -> Optional[dict]:
        try:
            with self._client() as c:
                resp = c.get("/api/v1/stats")
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            st.warning(f"Could not fetch stats: {e}")
        return None

    def get_recent_predictions(self, limit: int = 20) -> Optional[list]:
        try:
            with self._client() as c:
                resp = c.get(f"/api/v1/recent-predictions?limit={limit}")
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            st.warning(f"Could not fetch prediction log: {e}")
        return None

    # ── Experiments ───────────────────────────────────────────

    def get_experiments(self) -> list:
        try:
            with self._client() as c:
                resp = c.get("/api/v1/experiments")
                resp.raise_for_status()
                return resp.json()
        except Exception:
            return []

    def get_runs(self, experiment_id: str = "1") -> list:
        try:
            with self._client() as c:
                resp = c.get(f"/api/v1/experiments/{experiment_id}/runs")
                resp.raise_for_status()
                return resp.json()
        except Exception:
            return []

    # ── Health ────────────────────────────────────────────────

    def health(self) -> bool:
        try:
            with self._client() as c:
                resp = c.get("/health", timeout=5.0)
                return resp.status_code == 200
        except Exception:
            return False
