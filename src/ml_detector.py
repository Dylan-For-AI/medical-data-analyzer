"""AI Engineering layer: feature engineering + IsolationForest anomaly scoring."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "ml_anomaly_bundle.joblib"

BASE_FEATURES = [
    "age",
    "glucose_mg_dl",
    "bp_systolic_mmhg",
    "bp_diastolic_mmhg",
    "bmi",
]

ENGINEERED_FEATURES = [
    "pulse_pressure",
    "map_mmhg",
    "glycemia_bmi_ratio",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sys_bp = out["bp_systolic_mmhg"]
    dia_bp = out["bp_diastolic_mmhg"]
    out["pulse_pressure"] = sys_bp - dia_bp
    out["map_mmhg"] = dia_bp + (out["pulse_pressure"] / 3.0)
    out["glycemia_bmi_ratio"] = out["glucose_mg_dl"] / out["bmi"].clip(lower=1.0)
    return out


class MLAnomalyDetector:
    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.feature_names: list[str] = BASE_FEATURES + ENGINEERED_FEATURES
        self.train_medians: dict[str, float] = {}
        self.score_min: float = -1.0
        self.score_max: float = 1.0

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = engineer_features(df)
        return df[self.feature_names].astype(float)

    def fit(self, df: pd.DataFrame) -> "MLAnomalyDetector":
        X = self._prepare(df)
        self.train_medians = X.median(numeric_only=True).fillna(0.0).to_dict()

        self.pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    IsolationForest(
                        n_estimators=200,
                        contamination=self.contamination,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.pipeline.fit(X)

        raw_scores = self.pipeline.decision_function(X)
        self.score_min = float(np.min(raw_scores))
        self.score_max = float(np.max(raw_scores))
        self.save()
        return self

    def save(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "feature_names": self.feature_names,
                "train_medians": self.train_medians,
                "score_min": self.score_min,
                "score_max": self.score_max,
                "contamination": self.contamination,
            },
            MODEL_PATH,
        )

    @classmethod
    def load(cls) -> "MLAnomalyDetector | None":
        if not MODEL_PATH.exists():
            return None
        bundle = joblib.load(MODEL_PATH)
        obj = cls(contamination=bundle["contamination"])
        obj.pipeline = bundle["pipeline"]
        obj.feature_names = bundle["feature_names"]
        obj.train_medians = bundle["train_medians"]
        obj.score_min = bundle["score_min"]
        obj.score_max = bundle["score_max"]
        return obj

    def _raw_to_score(self, raw: float) -> float:
        if self.score_max - self.score_min < 1e-9:
            return 50.0
        # higher raw = more normal -> invert to get 0 (normal) .. 100 (anomalous)
        normalized = (raw - self.score_min) / (self.score_max - self.score_min)
        anomaly_score = (1.0 - normalized) * 100.0
        return float(np.clip(anomaly_score, 0.0, 100.0))

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.pipeline is None:
            raise RuntimeError("Model not fitted.")
        X = self._prepare(df)
        raw = self.pipeline.decision_function(X)
        preds = self.pipeline.predict(X)
        scores = [self._raw_to_score(float(r)) for r in raw]
        out = df.copy()
        out["ml_anomaly_score"] = np.round(scores, 2)
        out["ml_is_anomaly"] = preds == -1
        return out

    def explain(self, X_row: pd.Series) -> list[dict[str, Any]]:
        explanations = []
        for col in self.feature_names:
            median = float(self.train_medians.get(col, 0.0))
            value = float(X_row.get(col, 0.0))
            denom = abs(median) if abs(median) > 1e-6 else 1.0
            deviation = abs(value - median) / denom * 100.0
            explanations.append(
                {
                    "feature": col,
                    "value": round(value, 2),
                    "train_median": round(median, 2),
                    "deviation_pct": round(deviation, 1),
                }
            )
        explanations.sort(key=lambda x: x["deviation_pct"], reverse=True)
        return explanations[:3]

    def score_patient(self, patient: dict[str, float]) -> dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("Model not fitted.")
        df = pd.DataFrame([patient])
        prepared = self._prepare(df)
        raw = float(self.pipeline.decision_function(prepared)[0])
        pred = int(self.pipeline.predict(prepared)[0])
        score = self._raw_to_score(raw)

        return {
            "is_anomaly": pred == -1,
            "anomaly_score": round(score, 2),
            "raw_decision_score": round(raw, 4),
            "engineered_features": {
                k: round(float(prepared.iloc[0][k]), 2)
                for k in self.feature_names
            },
            "top_deviations": self.explain(prepared.iloc[0]),
            "model": {
                "type": "IsolationForest",
                "contamination": self.contamination,
                "n_features": len(self.feature_names),
            },
        }