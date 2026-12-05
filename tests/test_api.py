from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)
GOOD = {
    "MATKL": "STEEL",
    "MEINS": "KG",
    "MENGE": 500,
    "NETPR": 75.0,
    "LAND1": "IN",
    "WERKS": "1000",
    "month": 6,
}


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_positive_estimate():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert r.json()["co2e_kg"] > 0


def test_predict_rejects_unknown_material():
    r = client.post("/predict", json={**GOOD, "MATKL": "GOLD"})
    assert r.status_code == 422


def test_predict_rejects_negative_quantity():
    r = client.post("/predict", json={**GOOD, "MENGE": -5})
    assert r.status_code == 422
