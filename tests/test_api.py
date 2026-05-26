from fastapi.testclient import TestClient

from app.main import app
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
