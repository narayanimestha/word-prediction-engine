from fastapi.testclient import TestClient

from src.api.app import app


client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_prefix() -> None:
    response = client.post("/predict", json={"text": "autocomp", "top_k": 5, "mode": "auto"})
    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "prefix"
    assert body["latency_ms"] >= 0
    assert isinstance(body["predictions"], list)


def test_predict_next_word() -> None:
    response = client.post("/predict", json={"text": "machine ", "top_k": 5, "mode": "next_word"})
    assert response.status_code == 200
    assert response.json()["route"] == "next_word"


def test_demo_page() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Word Prediction" in response.text
