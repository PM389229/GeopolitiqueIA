"""
Démonstration en ligne de commande du pipeline complet.

===========================================================================
VUE D'ENSEMBLE
===========================================================================

C'est la version SANS INTERFACE WEB du projet : un script qui exécute le
pipeline complet de bout en bout et affiche les résultats dans le terminal.

Trois cas d'usage :
    1. Smoke test : vérifier que l'installation est correcte. Si demo.py
       tourne, tout le projet tourne.
    2. Génération automatique des figures statiques pour reports/figures/
       (utile pour mettre à jour le README ou faire un poster).
    3. Démo en entretien si tu n'as pas envie de lancer Streamlit (par
       exemple si la connexion est lente).

===========================================================================
CE QUE FAIT LE SCRIPT, ÉTAPE PAR ÉTAPE
===========================================================================

[1/4]  Chargement des événements (data_loader.load_events).
[2/4]  Agrégation quotidienne par pays.
[3/4]  Détection d'anomalies combinée (Z-score + Isolation Forest),
       puis regroupement en épisodes.
[4/4]  Génération de 6 figures PNG dans reports/figures/ :
           - heatmap_country_month.png
           - event_type_distribution.png
           - timeline_<pays>.png pour Ukraine, Sudan, Burkina Faso, Yemen.

===========================================================================
LANCEMENT
===========================================================================

    python demo.py

Pas besoin de Streamlit installé : ce script n'utilise que matplotlib,
seaborn, pandas et scikit-learn.

===========================================================================
NOTE TECHNIQUE
===========================================================================

`matplotlib.use("Agg")` au tout début force le backend non-interactif :
matplotlib ne tentera pas d'ouvrir une fenêtre graphique, il écrira
directement les figures sur disque. Indispensable pour les serveurs
sans display (CI, scripts batch).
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
