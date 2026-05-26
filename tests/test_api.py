from fastapi.testclient import TestClient

import app.main as main
from app.main import app
from app.model import ModelLoadError, PredictionError
from app.model import MODEL_PATH
from train import train


def ensure_model_exists():
    if not MODEL_PATH.exists():
        train()


def test_health_endpoint():
    ensure_model_exists()
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_cloud_software():
    ensure_model_exists()
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "AWS monthly cloud hosting bill"})

    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "Cloud/Software"
    assert 0 <= body["confidence"] <= 1


def test_predict_logistics():
    ensure_model_exists()
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"text": "Blue Dart courier charges for warehouse delivery"},
        )

    assert response.status_code == 200
    assert response.json()["category"] == "Logistics"


def test_predict_rejects_blank_text():
    ensure_model_exists()
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "   "})

    assert response.status_code == 422


def test_predict_rejects_missing_text():
    ensure_model_exists()
    with TestClient(app) as client:
        response = client.post("/predict", json={})

    assert response.status_code == 422


def test_predict_rejects_too_long_text():
    ensure_model_exists()
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "x" * 5001})

    assert response.status_code == 422


def test_predict_returns_503_when_model_unavailable(monkeypatch):
    ensure_model_exists()

    def raise_model_load_error(text):
        raise ModelLoadError("model unavailable")

    monkeypatch.setattr(main.classifier, "predict", raise_model_load_error)
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "AWS monthly cloud hosting bill"})

    assert response.status_code == 503
    assert response.json() == {"detail": "model unavailable"}


def test_predict_returns_500_when_prediction_fails(monkeypatch):
    ensure_model_exists()

    def raise_prediction_error(text):
        raise PredictionError("prediction failed")

    monkeypatch.setattr(main.classifier, "predict", raise_prediction_error)
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "AWS monthly cloud hosting bill"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed."}
