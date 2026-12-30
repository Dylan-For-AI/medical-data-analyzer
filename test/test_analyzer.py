import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from analyzer import MedicalDataAnalyzer


def _sample_df():
    return pd.DataFrame({
        "patient_id": ["P1", "P2", "P3", "P4", "P5"],
        "age": [25, 30, 35, 40, 45],
        "glucose_mg_dl": [90, 100, 110, 120, 450],   # last = anomaly
        "bp_systolic_mmhg": [120, 125, 130, 135, 250],
        "bp_diastolic_mmhg": [80, 82, 84, 86, 90],
        "bmi": [22, 23, 24, 25, 65],
    })


def test_descriptive_statistics_mean():
    a = MedicalDataAnalyzer(_sample_df())
    stats = a.descriptive_statistics()
    assert stats.loc["age", "mean"] == 35.0
    assert "skew" in stats.columns


def test_missing_values():
    df = _sample_df()
    df.loc[0, "bmi"] = None
    a = MedicalDataAnalyzer(df)
    rep = a.missing_values_report()
    assert "bmi" in rep.index
    assert rep.loc["bmi", "missing_count"] == 1


def test_iqr_detects_outlier():
    a = MedicalDataAnalyzer(_sample_df())
    out = a.detect_anomalies_iqr("glucose_mg_dl")
    assert "P5" in out["patient_id"].values


def test_domain_anomalies():
    a = MedicalDataAnalyzer(_sample_df())
    dom = a.detect_domain_anomalies()
    assert "glucose_extreme" in dom
    assert "P5" in dom["glucose_extreme"]["patient_id"].values