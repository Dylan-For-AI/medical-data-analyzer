from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_summary():
    r = client.get("/api/summary")
    assert r.status_code == 200
    data = r.json()
    assert data["patients"] > 0
    assert "stats" in data

def test_anomalies():
    r = client.get("/api/anomalies")
    assert r.status_code == 200
    assert isinstance(r.json(), list)

def test_index():
    r = client.get("/")
    assert r.status_code == 200
    assert "Medical Data Analyzer" in r.text
