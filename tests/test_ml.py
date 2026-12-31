import pandas as pd
from fastapi.testclient import TestClient

from src.ml_detector import MLAnomalyDetector, engineer_features
from src.api import app

client = TestClient(app)


def test_feature_engineering():
    df = pd.DataFrame([{
        "age": 50,
        "glucose_mg_dl": 100,
        "bp_systolic_mmhg": 120,
        "bp_diastolic_mmhg": 80,
        "bmi": 25,
    }])
    out = engineer_features(df)
    assert out.loc[0, "pulse_pressure"] == 40
    assert round(out.loc[0, "map_mmhg"], 1) == 93.3
    assert out.loc[0, "glycemia_bmi_ratio"] == 4.0


def test_isolation_forest_detects_extreme_patient():
    rows = [{
        "age": 40,
        "glucose_mg_dl": 100,
        "bp_systolic_mmhg": 120,
        "bp_diastolic_mmhg": 80,
        "bmi": 24,
    } for _ in range(100)]
    df = pd.DataFrame(rows)

    detector = MLAnomalyDetector(contamination=0.05).fit(df)

    normal = detector.score_patient({
        "age": 40,
        "glucose_mg_dl": 100,
        "bp_systolic_mmhg": 120,
        "bp_diastolic_mmhg": 80,
        "bmi": 24,
    })
    extreme = detector.score_patient({
        "age": 95,
        "glucose_mg_dl": 450,
        "bp_systolic_mmhg": 250,
        "bp_diastolic_mmhg": 150,
        "bmi": 65,
    })

    assert extreme["anomaly_score"] >= normal["anomaly_score"]


def test_ml_summary_endpoint():
    r = client.get("/api/ml/summary")
    assert r.status_code == 200
    data = r.json()
    assert data["model_type"] == "IsolationForest"
    assert "engineered_features" in data


def test_ml_score_endpoint():
    r = client.post("/api/ml/score", json={
        "age": 45,
        "glucose_mg_dl": 110,
        "bp_systolic_mmhg": 120,
        "bp_diastolic_mmhg": 80,
        "bmi": 24,
    })
    assert r.status_code == 200
    data = r.json()
    assert "anomaly_score" in data
    assert "engineered_features" in data
    assert "top_deviations" in data
    assert 0 <= data["anomaly_score"] <= 100