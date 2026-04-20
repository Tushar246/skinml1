"""
tests/integration/test_api.py
Integration tests for FastAPI endpoints using TestClient.
"""
import io
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _make_jpeg_bytes(size: int = 224) -> bytes:
    arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class TestHealthEndpoints:
    def test_root(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert "app" in data
        assert "version" in data

    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_readiness(self, client):
        resp = client.get("/health/ready")
        assert resp.status_code == 200
        assert "model_loaded" in resp.json()


class TestInferenceEndpoints:
    def test_predict_success(self, client):
        jpeg = _make_jpeg_bytes()
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("test.jpg", jpeg, "image/jpeg")},
            data={"return_all_probs": "true"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "class_code" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_without_probs(self, client):
        jpeg = _make_jpeg_bytes()
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("test.jpg", jpeg, "image/jpeg")},
            data={"return_all_probs": "false"},
        )
        assert resp.status_code == 200
        assert "probabilities" not in resp.json() or resp.json().get("probabilities") is None

    def test_predict_invalid_file(self, client):
        # Backend returns 200 with is_valid_lesion=False for invalid images (by design)
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("is_valid_lesion") is False

    def test_gradcam_success(self, client):
        jpeg = _make_jpeg_bytes()
        resp = client.post(
            "/api/v1/gradcam",
            files={"file": ("test.jpg", jpeg, "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "heatmap" in data
        assert "max_activation" in data
        heatmap = np.array(data["heatmap"])
        assert heatmap.shape == (224, 224)

    def test_gradcam_with_target_class(self, client):
        jpeg = _make_jpeg_bytes()
        resp = client.post(
            "/api/v1/gradcam",
            files={"file": ("test.jpg", jpeg, "image/jpeg")},
            data={"target_class": "1"},
        )
        assert resp.status_code == 200


class TestMetricsEndpoints:
    def test_stats(self, client):
        resp = client.get("/api/v1/stats")
        assert resp.status_code == 200
        data = resp.json()
        for key in ["total_requests_today", "avg_latency_ms", "class_distribution"]:
            assert key in data

    def test_recent_predictions(self, client):
        resp = client.get("/api/v1/recent-predictions?limit=5")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) <= 5
