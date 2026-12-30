# 🩺 Medical Data Analyzer

![Python CI](https://github.com/Dylan-For-AI/medical-data-analyzer/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Analyse exploratoire de données médicales **synthétiques** : statistiques descriptives,
détection des valeurs manquantes et identification d'anomalies (IQR, Z-score, règles métier).

> ⚠️ **Disclaimer** : projet de recherche / portfolio. Données 100 % synthétiques.
> Ne pas utiliser à des fins cliniques ou diagnostiques.

## 🎯 Objectif

Fournir un pipeline reproductible qui :
1. Génère un jeu de données médical synthétique réaliste (500 patients).
2. Calcule les statistiques descriptives (moyenne, médiane, quartiles, skew, kurtosis).
3. Détecte les valeurs manquantes.
4. Détecte les anomalies via **3 méthodes** : IQR, Z-score, règles cliniques.
5. Produit un **rapport Markdown automatique**.

## 🧱 Stack

- **Python 3.11**
- **Pandas**, **NumPy** — manipulation et statistiques
- **Pytest** — tests unitaires
- **GitHub Actions** — CI/CD

## 🚀 Lancer le projet

```bash
git clone https://github.com/TON_USERNAME/medical-data-analyzer.git
cd medical-data-analyzer
pip install -r requirements.txt

# 1. Générer les données synthétiques
python data/generate_synthetic_data.py

# 2. Lancer l'analyse + générer le rapport
python main.py

# 3. Lancer les tests
pytest tests/ -v