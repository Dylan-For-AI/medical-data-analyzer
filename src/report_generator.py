"""Generate a Markdown report from the analysis."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
import pandas as pd
from .analyzer import MedicalDataAnalyzer


def _df_to_md(df: pd.DataFrame, max_rows: int = 15) -> str:
    if df.empty:
        return "_Aucune donnée._\n"
    if len(df) > max_rows:
        df = df.head(max_rows)
        suffix = f"\n\n_… {len(df)} lignes au total (tronqué à {max_rows})._\n"
    else:
        suffix = "\n"
    return df.to_markdown(index=False) + suffix


def generate_report(analyzer: MedicalDataAnalyzer, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    lines: list[str] = []
    lines.append("# 📊 Rapport d'analyse — Données médicales synthétiques\n")
    lines.append(f"**Généré le :** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append(f"**Nombre de patients :** {len(analyzer.df)}\n")

    lines.append("\n## 1. Statistiques descriptives\n")
    lines.append(_df_to_md(analyzer.descriptive_statistics().reset_index().rename(columns={"index": "variable"})))

    lines.append("\n## 2. Valeurs manquantes\n")
    missing = analyzer.missing_values_report().reset_index().rename(columns={"index": "variable"})
    lines.append(_df_to_md(missing) if not missing.empty else "_Aucune valeur manquante._\n")

    lines.append("\n## 3. Anomalies détectées\n")
    anomalies = analyzer.full_anomaly_report()
    if anomalies.empty:
        lines.append("_Aucune anomalie détectée._\n")
    else:
        summary = (
            anomalies.groupby(["_column", "_method"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        lines.append("### 3.1 Résumé\n")
        lines.append(_df_to_md(summary))
        lines.append("\n### 3.2 Détail (échantillon)\n")
        detail_cols = ["patient_id", "_column", "_method", "_reason"]
        lines.append(_df_to_md(anomalies[detail_cols], max_rows=20))

    lines.append("\n## 4. Recommandations\n")
    lines.append("- Vérifier les valeurs manquantes avant tout entraînement de modèle.")
    lines.append("- Investiguer les anomalies `Domain` en priorité (valeurs cliniquement impossibles).")
    lines.append("- Les anomalies `IQR`/`Z-score` peuvent être des outliers légitimes (patients âgés, cas sévères).")
    lines.append("- ⚠️ Données synthétiques — ne pas utiliser à des fins cliniques.\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path