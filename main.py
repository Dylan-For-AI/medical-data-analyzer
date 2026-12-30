"""Entry point: run the medical data analysis and generate the report."""
from pathlib import Path
import pandas as pd
from src.analyzer import MedicalDataAnalyzer
from src.report_generator import generate_report

DATA_PATH = Path("data/patients.csv")
REPORT_PATH = Path("reports/analysis_report.md")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run: python data/generate_synthetic_data.py"
        )

    df = pd.read_csv(DATA_PATH, parse_dates=["consultation_date"])
    analyzer = MedicalDataAnalyzer(df)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = generate_report(analyzer, REPORT_PATH)

    print("=" * 60)
    print("📊 MEDICAL DATA ANALYSIS — SUMMARY")
    print("=" * 60)
    print(f"Patients       : {len(df)}")
    print(f"Missing values : {df.isna().sum().sum()}")
    print(f"Anomalies      : {len(analyzer.full_anomaly_report())}")
    print(f"Report written : {report}")
    print("=" * 60)


if __name__ == "__main__":
    main()