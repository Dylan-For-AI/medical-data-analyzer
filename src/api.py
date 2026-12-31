from __future__ import annotations
from pathlib import Path
import subprocess
import sys
import math
import io
import pandas as pd
import numpy as np
from fastapi import FastAPI, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .analyzer import MedicalDataAnalyzer, NUMERIC_COLS

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "patients.csv"
STATIC_DIR = ROOT / "static"

app = FastAPI(title="Medical Data Analyzer API", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _clean(obj):
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if hasattr(obj, "item"):
        return _clean(obj.item())
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def ensure_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        subprocess.run([sys.executable, str(ROOT / "data" / "generate_synthetic_data.py")], check=True)
    return pd.read_csv(DATA_PATH, parse_dates=["consultation_date"])


def get_analyzer() -> MedicalDataAnalyzer:
    return MedicalDataAnalyzer(ensure_data())


def _histogram(series: pd.Series, bins: int = 12):
    s = series.dropna()
    if s.empty:
        return {"counts": [], "edges": []}
    counts, edges = np.histogram(s, bins=bins)
    return {
        "counts": counts.tolist(),
        "edges": [round(float(e), 1) for e in edges.tolist()],
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/summary")
def summary():
    a = get_analyzer()
    df = a.df
    stats = a.descriptive_statistics().reset_index().rename(columns={"index": "variable"})
    anomalies = a.full_anomaly_report()
    missing = a.missing_values_report().reset_index().rename(columns={"index": "variable"})

    # Severity mapping
    sev_counts = {"Critical": 0, "Warning": 0, "Notice": 0}
    if not anomalies.empty:
        m = anomalies["_method"].value_counts().to_dict()
        sev_counts["Critical"] = int(m.get("Domain", 0))
        sev_counts["Warning"] = int(m.get("Z-score", 0))
        sev_counts["Notice"] = int(m.get("IQR", 0))

    distributions = {}
    for col in ["age", "glucose_mg_dl", "bp_systolic_mmhg", "bmi"]:
        if col in df.columns:
            distributions[col] = _histogram(df[col])

    # Correlation matrix
    num_cols = [c for c in NUMERIC_COLS if c in df.columns]
    corr = df[num_cols].corr(numeric_only=True).round(2)
    corr_payload = {
        "labels": num_cols,
        "matrix": corr.fillna(0).values.tolist(),
    }

    return _clean({
        "patients": len(df),
        "missing_total": int(df.isna().sum().sum()),
        "anomalies_total": len(anomalies),
        "severity": sev_counts,
        "stats": stats.to_dict(orient="records"),
        "missing": missing.to_dict(orient="records"),
        "distributions": distributions,
        "correlations": corr_payload,
    })


@app.get("/api/anomalies")
def anomalies():
    a = get_analyzer()
    df = a.full_anomaly_report()
    if df.empty:
        return []
    cols = [c for c in ["patient_id", "_column", "_method", "_reason"] if c in df.columns]
    return _clean(df[cols].to_dict(orient="records"))


@app.get("/api/export/anomalies")
def export_anomalies():
    a = get_analyzer()
    df = a.full_anomaly_report()
    buf = io.StringIO()
    if df.empty:
        buf.write("patient_id,_column,_method,_reason\n")
    else:
        cols = [c for c in ["patient_id", "_column", "_method", "_reason"] if c in df.columns]
        df[cols].to_csv(buf, index=False)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=anomalies.csv"},
    )


@app.post("/api/regenerate")
def regenerate():
    subprocess.run([sys.executable, str(ROOT / "data" / "generate_synthetic_data.py")], check=True)
    try:
        subprocess.run([sys.executable, str(ROOT / "main.py")], check=True, cwd=str(ROOT))
    except Exception:
        pass
    return {"status": "ok"}
