"""
Démonstration en ligne de commande du pipeline complet.

Pratique pour :
- Vérifier rapidement que tout fonctionne après installation
- Générer toutes les figures statiques d'un coup
- Lire les épisodes anormaux dans la console (sans Streamlit)

Usage :
    python demo.py
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # backend non-interactif (export PNG)

from pathlib import Path

from src.data_loader import load_events, aggregate_daily
from src.anomaly_detection import detect_all, summarize_anomalies
from src.visualization import (
    plot_timeline_with_anomalies,
    plot_country_month_heatmap,
    plot_event_type_distribution,
)


def main() -> None:
    out = Path(__file__).resolve().parent / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    print("== Geopolitical Anomaly Detector — pipeline de démo ==\n")

    print("[1/4] Chargement des événements…")
    df = load_events()
    print(f"      {len(df):,} événements sur {df['country'].nunique()} pays "
          f"({df['event_date'].min().date()} → {df['event_date'].max().date()})")

    print("\n[2/4] Agrégation quotidienne par pays…")
    daily = aggregate_daily(df)
    print(f"      {len(daily):,} lignes (pays × jour)")

    print("\n[3/4] Détection d'anomalies (Z-score + Isolation Forest)…")
    detected = detect_all(daily)
    n_anom = int(detected["is_anomaly"].sum())
    print(f"      {n_anom} jours marqués anormaux ({n_anom/len(detected):.1%} du total)")

    summary = summarize_anomalies(detected)
    print(f"\n      Top 10 épisodes :")
    print(summary.head(10).to_string(index=False))

    print("\n[4/4] Génération des figures…")
    plot_country_month_heatmap(df).savefig(out / "heatmap_country_month.png", dpi=120)
    plot_event_type_distribution(df).savefig(out / "event_type_distribution.png", dpi=120)
    for country in ["Ukraine", "Sudan", "Burkina Faso", "Yemen"]:
        try:
            plot_timeline_with_anomalies(detected, country).savefig(
                out / f"timeline_{country.lower().replace(' ', '_')}.png", dpi=120
            )
        except ValueError:
            pass
    print(f"      Figures sauvegardées dans {out}")

    print("\nLancer le dashboard interactif :  streamlit run app.py")


if __name__ == "__main__":
    main()
