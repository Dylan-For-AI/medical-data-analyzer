"""Generate synthetic medical data for the analyzer.

⚠️ Synthetic data only — no real patient data.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

np.random.seed(42)
N = 500

ages = np.random.randint(18, 90, N)
glucose = np.random.normal(100, 25, N)          # mg/dL
bp_sys = np.random.normal(120, 15, N)           # mmHg
bp_dia = np.random.normal(80, 10, N)            # mmHg
bmi = np.random.normal(25, 5, N)                # kg/m²

# --- Inject anomalies (domain + statistical) ---
glucose[0] = 450      # severe hyperglycemia
glucose[1] = 20       # severe hypoglycemia
bmi[2] = 65           # extreme obesity
bmi[3] = 9            # extreme underweight
bp_sys[4] = 250       # hypertensive crisis
bp_sys[5] = 60        # severe hypotension

df = pd.DataFrame({
    "patient_id": [f"P{i:04d}" for i in range(N)],
    "age": ages,
    "glucose_mg_dl": glucose,
    "bp_systolic_mmhg": bp_sys,
    "bp_diastolic_mmhg": bp_dia,
    "bmi": bmi,
    "consultation_date": [
        datetime(2024, 1, 1) + timedelta(days=int(x))
        for x in np.random.randint(0, 365, N)
    ],
})

# --- Inject missing values (~3% per column) ---
for col in ["glucose_mg_dl", "bmi", "bp_systolic_mmhg"]:
    idx = np.random.choice(N, size=15, replace=False)
    df.loc[idx, col] = np.nan

out = Path(__file__).parent / "patients.csv"
df.to_csv(out, index=False)
print(f"✅ Synthetic dataset written to {out} ({len(df)} rows)")