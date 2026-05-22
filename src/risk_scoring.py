"""
Score de risque d'escalade par pays.

===========================================================================
VUE D'ENSEMBLE
===========================================================================

Calcule un score composite (0-100) pour chaque pays à partir des signaux
statistiques les plus récents du dataset. Ce n'est pas de la prédiction pure
(Prophet fait ça) — c'est un tableau de bord du niveau d'alerte actuel,
comme un opérateur qui regarde l'état de chaque capteur en salle de contrôle.

Trois composantes :
  1. Fréquence d'anomalies récentes (30 derniers jours) — 40 pts max
     Combien de jours des 30 derniers ont été flagués comme anormaux ?
     0 % → 0 pt / 100 % → 40 pts.

  2. Pic de z-score récent (14 derniers jours) — 35 pts max
     Quel est le z-score le plus extrême vu récemment ?
     Z=0 → 0 pt / Z≥5 → 35 pts (clip à 5 pour éviter les outliers extrêmes).

  3. Tendance d'activité (30j vs 30j précédents) — 25 pts max
     L'activité a-t-elle accéléré ? On compare la moyenne des 30 derniers
     jours à celle des 30 jours d'avant. Une hausse de +100 % → 25 pts.
     Les baisses ne pénalisent pas (clip à 0 pour le bas).

Score total → niveau :
  - Élevé   (🔴) : ≥ 55
  - Modéré  (🟠) : 25 – 54
  - Faible  (🟢) : < 25
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HIGH_THRESHOLD   = 40
MEDIUM_THRESHOLD = 18


def compute_risk_scores(
    detected: pd.DataFrame,
    anomaly_window: int = 30,
    zscore_window:  int = 14,
    trend_window:   int = 30,
) -> pd.DataFrame:
    """Retourne un DataFrame de scores de risque par pays, trié par score décroissant.

    Parameters
    ----------
    detected : DataFrame produit par detect_all() — doit contenir
        [event_date, country, n_events, zscore, is_anomaly].
    anomaly_window : fenêtre (jours) pour la fréquence d'anomalies.
    zscore_window  : fenêtre (jours) pour le pic de z-score.
    trend_window   : fenêtre (jours) pour la comparaison de tendance.

    Returns
    -------
    DataFrame avec colonnes :
        Pays, Score, Risque, Anomalies 30j (%), Z-score max 14j, Tendance 30j (%)
    """
    reference_date = detected["event_date"].max()

    cutoff_anomaly  = reference_date - pd.Timedelta(days=anomaly_window)
    cutoff_z        = reference_date - pd.Timedelta(days=zscore_window)
    cutoff_prev_end = reference_date - pd.Timedelta(days=trend_window)
    cutoff_prev_start = reference_date - pd.Timedelta(days=2 * trend_window)

    results = []

    for country, sub in detected.groupby("country"):
        sub = sub.sort_values("event_date")

        last_30 = sub[sub["event_date"] >= cutoff_anomaly]
        last_14 = sub[sub["event_date"] >= cutoff_z]
        prev_30 = sub[
            (sub["event_date"] >= cutoff_prev_start) &
            (sub["event_date"] <  cutoff_prev_end)
        ]

        if len(last_30) == 0:
            continue

        # --- Composante 1 : fréquence d'anomalies récentes (0-40 pts) ---
        anomaly_rate = float(last_30["is_anomaly"].fillna(False).mean())
        score_a = anomaly_rate * 40.0

        # --- Composante 2 : pic z-score récent (0-35 pts) ---------------
        if "zscore" in last_14.columns and last_14["zscore"].notna().any():
            peak_z = float(last_14["zscore"].fillna(0.0).clip(lower=0.0, upper=5.0).max())
        else:
            peak_z = 0.0
        score_z = (peak_z / 5.0) * 35.0

        # --- Composante 3 : tendance (0-25 pts) -------------------------
        avg_last = float(last_30["n_events"].mean()) if "n_events" in last_30.columns else 0.0
        avg_prev = float(prev_30["n_events"].mean()) if len(prev_30) > 0 else avg_last
        if avg_prev > 0.5:
            trend_ratio = (avg_last - avg_prev) / avg_prev
        else:
            trend_ratio = 0.0
        score_t = float(np.clip(trend_ratio, 0.0, 1.0) * 25.0)

        total = round(score_a + score_z + score_t, 1)

        if total >= HIGH_THRESHOLD:
            level = "high"
        elif total >= MEDIUM_THRESHOLD:
            level = "medium"
        else:
            level = "low"

        results.append({
            "Pays":               country,
            "Score":              total,
            "Risque":             level,
            "Anomalies 30j (%)":  round(anomaly_rate * 100.0, 1),
            "Z-score max 14j":    round(peak_z, 2),
            "Tendance 30j (%)":   round(trend_ratio * 100.0, 1),
        })

    return (
        pd.DataFrame(results)
        .sort_values("Score", ascending=False)
        .reset_index(drop=True)
    )
