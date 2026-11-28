import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction():
    data = {
        "date": "2017-08-16",
        "store_nbr": 1,
        "family": "GROCERY I",
        "onpromotion": 0,
        "previous_sales": [100, 110, 105, 120, 115, 125, 130] * 4
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 200
    assert response.json()["predicted_sales"] >= 0
    assert response.json()["model_version"] == "model_v1"


def test_invalid_store():
    data = {
        "date": "2017-08-16",
        "store_nbr": 100,
        "family": "GROCERY I",
        "onpromotion": 0,
        "previous_sales": [100] * 28
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_invalid_family():
    data = {
        "date": "2017-08-16",
        "store_nbr": 1,
        "family": "UNKNOWN FAMILY",
        "onpromotion": 0,
        "previous_sales": [100] * 28
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 422