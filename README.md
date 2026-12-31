# 🩺 Medical Data Analyzer

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Pandas-2.2-150458?logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/Tests-pytest-0A9EDC" alt="Tests">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

<p align="center">
  <strong>A complete exploratory data analysis pipeline for synthetic medical data.</strong>
</p>

<p align="center">
  Synthetic data generation • Statistical analysis • Anomaly detection • REST API • Interactive dashboard
</p>

---

## 📌 Overview

**Medical Data Analyzer** is a Python-based project designed to assess the quality of synthetic medical datasets through exploratory data analysis, statistical methods, and anomaly detection.

The project provides a reproducible pipeline that generates synthetic patient data, identifies missing values and anomalies, calculates descriptive statistics, and presents the results through an interactive web dashboard.

> ⚠️ **Disclaimer:** This project uses 100% synthetic data. It is developed for educational, research, and portfolio purposes only. It is not intended for clinical, diagnostic, or medical decision-making use.

---

## 🎯 Problem & Objective

Before training a machine learning model in healthcare, it is essential to ensure that the underlying dataset is reliable and consistent.

Poor-quality data can introduce significant problems:

- Missing values can reduce model performance.
- Clinically impossible values can distort statistical analysis.
- Statistical outliers can affect model training.
- Undetected inconsistencies can compromise interpretability.

**The objective of this project** is to provide an automated data quality assessment pipeline capable of detecting these issues and presenting actionable statistical insights.

---

## ✨ Features

### 📊 Synthetic Data Generation

- Generates a dataset containing **500 synthetic patients**.
- Includes the following medical variables:
  - Age
  - Glucose
  - Blood pressure
  - Body Mass Index (BMI)
- Injects controlled missing values.
- Introduces artificial anomalies for testing.
- Uses a reproducible random seed (`seed=42`).

### 📈 Exploratory Data Analysis

Calculates descriptive statistics for each numerical variable:

- Mean and standard deviation.
- Minimum and maximum values.
- Quartiles (Q1, Q2, Q3).
- Skewness.
- Kurtosis.
- Missing value counts and percentages.

### 🚨 Multi-Method Anomaly Detection

Three complementary detection methods are implemented:

| Method | Description |
|---|---|
| IQR | Identifies statistical outliers using the Interquartile Range. |
| Z-score | Detects extreme values using a threshold of `|z| > 3`. |
| Domain Rules | Identifies values outside predefined medical plausibility thresholds. |

**Example domain rule:**

- Glucose values above 300 mg/dL are flagged as potential anomalies.

### 📝 Automated Reporting

- Generates a Markdown analysis report.
- Summarizes dataset statistics.
- Reports missing values.
- Lists detected anomalies.

Output: `reports/analysis_report.md`

### ⚡ FastAPI Backend

Provides a REST API with the following endpoints:

| Method | Endpoint | Description |
|:---:|---|---|
| GET | `/` | Serves the web dashboard. |
| GET | `/api/summary` | Returns KPIs, statistics, distributions, and correlations. |
| GET | `/api/anomalies` | Returns detailed anomaly information. |
| GET | `/api/export/anomalies` | Exports detected anomalies as CSV. |
| POST | `/api/regenerate` | Regenerates synthetic data and the analysis report. |

### 🖥️ Interactive Dashboard

The web dashboard provides:

- Key performance indicators (KPIs).
- Statistical summaries.
- Data distribution visualizations.
- Correlation matrix.
- Anomaly filtering.
- CSV export functionality.

---

## 🖥️ Dashboard Preview

<img width="1883" height="934" alt="dashboard-medical-analyzer" src="https://github.com/user-attachments/assets/e41da5b0-64bc-4d75-8f24-895c7ceb2e93" />

---

## 🏗️ Project Architecture

```text
medical-data-analyzer/
│
├── data/
│   ├── generate_synthetic_data.py
│   └── patients.csv
│
├── src/
│   ├── analyzer.py
│   ├── report_generator.py
│   └── api.py
│
├── static/
│   └── index.html
│
├── reports/
│   └── analysis_report.md
│
├── tests/
│   └── test_analyzer.py
│
├── main.py
├── requirements.txt
└── README.md
```

### 🔄 Data Processing Pipeline

```text
Synthetic Data Generation
          │
          ▼
     patients.csv
          │
          ▼
   Exploratory Analysis
          │
          ▼
   Anomaly Detection
    ┌─────┼─────┐
    ▼     ▼     ▼
   IQR  Z-score Domain Rules
    │     │     │
    └─────┼─────┘
          │
          ▼
   Statistical Results
          │
     ┌────┴─────┐
     ▼          ▼
 Markdown    FastAPI
  Report       │
               ▼
        Interactive Dashboard
```

---

## 🚀 Installation & Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Dylan-For-AI/medical-data-analyzer.git
cd medical-data-analyzer
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Generate synthetic data

```bash
python data/generate_synthetic_data.py
```

### 6. Run the analysis pipeline

```bash
python main.py
```

### 7. Start the FastAPI server

```bash
uvicorn src.api:app --reload
```

### 8. Open the dashboard

Navigate to:

**http://127.0.0.1:8000**

---

## 🔌 API Documentation

Once the server is running, the interactive Swagger documentation is available at:

**http://127.0.0.1:8000/docs**

### Available endpoints

| Method | Endpoint | Function |
|---|---|---|
| `GET` | `/` | Dashboard |
| `GET` | `/api/summary` | Dataset overview |
| `GET` | `/api/anomalies` | Anomaly detection results |
| `GET` | `/api/export/anomalies` | CSV anomaly export |
| `POST` | `/api/regenerate` | Regenerate dataset and report |

---

## 🧪 Testing

The project uses **pytest** to validate the anomaly detection engine and API endpoints.

Run the test suite:

```bash
python -m pytest tests/ -v
```

Tests cover:

- IQR anomaly detection.
- Z-score anomaly detection.
- Domain-based anomaly detection.
- FastAPI endpoint functionality.

---

## 🛡️ Security & Ethics

This project follows basic principles of responsible data handling:

- ✅ No real patient data.
- ✅ 100% synthetic dataset.
- ✅ No automated medical diagnosis.
- ✅ Reproducible experiments using `seed=42`.
- ✅ Designed for educational and research purposes.
- ✅ No clinical decision-making functionality.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core programming language |
| FastAPI | REST API backend |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| SciPy | Statistical analysis |
| Pytest | Automated testing |
| HTML / CSS / JavaScript | Interactive dashboard |

---

## 🔮 Future Improvements

Potential extensions for future versions:

- [ ] Add more anomaly detection algorithms (Isolation Forest, DBSCAN).
- [ ] Implement advanced missing value analysis.
- [ ] Add interactive filtering by patient characteristics.
- [ ] Improve dashboard visualizations.
- [ ] Add Docker support.
- [ ] Implement automated CI/CD with GitHub Actions.
- [ ] Add downloadable PDF analysis reports.

---

## 👨‍💻 Author

**Dylan**

GitHub: [@Dylan-For-AI](https://github.com/Dylan-For-AI)

Project: [Medical Data Analyzer](https://github.com/Dylan-For-AI/medical-data-analyzer)

---

## 📄 License

This project is distributed under the **MIT License**.

See the `LICENSE` file for more information.

---

<p align="center">
  ⭐ If you find this project interesting, consider giving it a star!
</p>
