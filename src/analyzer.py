"""Medical data analyzer: descriptive stats, missing values, anomaly detection."""
from __future__ import annotations
import numpy as np
import pandas as pd

NUMERIC_COLS = [
    "age",
    "glucose_mg_dl",
    "bp_systolic_mmhg",
    "bp_diastolic_mmhg",
    "bmi",
]


class MedicalDataAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.numeric_cols = [c for c in NUMERIC_COLS if c in self.df.columns]

    # ---------- Descriptive statistics ----------
    def descriptive_statistics(self) -> pd.DataFrame:
        stats = self.df[self.numeric_cols].describe().T
        stats["skew"] = self.df[self.numeric_cols].skew()
        stats["kurtosis"] = self.df[self.numeric_cols].kurtosis()
        stats["missing_pct"] = self.df[self.numeric_cols].isna().mean() * 100
        return stats.round(2)

    # ---------- Missing values ----------
    def missing_values_report(self) -> pd.DataFrame:
        missing = self.df.isna().sum()
        pct = (missing / len(self.df)) * 100
        report = pd.DataFrame(
            {"missing_count": missing, "missing_pct": pct.round(2)}
        )
        return report[report["missing_count"] > 0].sort_values(
            "missing_pct", ascending=False
        )

    # ---------- Anomaly detection: IQR ----------
    def detect_anomalies_iqr(self, col: str, k: float = 1.5) -> pd.DataFrame:
        q1, q3 = self.df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        mask = (self.df[col] < lower) | (self.df[col] > upper)
        out = self.df[mask].copy()
        out["_reason"] = f"IQR outside [{lower:.1f}, {upper:.1f}]"
        return out

    # ---------- Anomaly detection: Z-score ----------
    def detect_anomalies_zscore(self, col: str, threshold: float = 3.0) -> pd.DataFrame:
        mean, std = self.df[col].mean(), self.df[col].std()
        if std == 0 or np.isnan(std):
            return pd.DataFrame(columns=self.df.columns)
        z = (self.df[col] - mean) / std
        mask = z.abs() > threshold
        out = self.df[mask].copy()
        out["_reason"] = f"Z-score > {threshold} (z={z[mask].round(2).values})"
        return out

    # ---------- Anomaly detection: domain rules ----------
    def detect_domain_anomalies(self) -> dict[str, pd.DataFrame]:
        rules = {
            "glucose_extreme": ("glucose_mg_dl", 50, 300),
            "bmi_extreme": ("bmi", 12, 60),
            "bp_systolic_extreme": ("bp_systolic_mmhg", 70, 200),
        }
        results: dict[str, pd.DataFrame] = {}
        for name, (col, low, high) in rules.items():
            if col not in self.df.columns:
                continue
            mask = (self.df[col] < low) | (self.df[col] > high)
            if mask.any():
                out = self.df[mask].copy()
                out["_reason"] = f"{col} outside [{low}, {high}]"
                results[name] = out
        return results

    # ---------- Aggregate anomaly report ----------
    def full_anomaly_report(self) -> pd.DataFrame:
        frames = []
        for col in self.numeric_cols:
            iqr = self.detect_anomalies_iqr(col)
            if not iqr.empty:
                iqr = iqr.assign(_method="IQR", _column=col)
                frames.append(iqr)
            z = self.detect_anomalies_zscore(col)
            if not z.empty:
                z = z.assign(_method="Z-score", _column=col)
                frames.append(z)
        for name, df in self.detect_domain_anomalies().items():
            df = df.assign(_method="Domain", _column=name)
            frames.append(df)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True).drop_duplicates(
            subset=["patient_id", "_column", "_method"]
        )