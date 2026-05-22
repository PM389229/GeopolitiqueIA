"""
Analyse de contagion géographique (spillover).

===========================================================================
VUE D'ENSEMBLE
===========================================================================

Question centrale : quand un conflit s'intensifie dans un pays A, est-ce
que ça se propage aux pays voisins B dans les semaines suivantes ?

C'est une question classique en relations internationales ("conflict
diffusion" ou "spillover effect"). On l'aborde ici avec des outils
classiques de traitement du signal : la corrélation croisée décalée.

Méthode
-------
Pour chaque paire de pays voisins (A, B) et pour chaque lag L (0 à 90 jours) :
    corr_L = corrélation de Pearson entre série_A(t) et série_B(t + L)

Interprétation :
    - corr_L élevée à L=0   → les deux pays bougent ensemble (conflit partagé
                               ou facteur régional commun).
    - corr_L élevée à L>0   → A "précède" B de L jours → signal de contagion.
    - La différence (corr_max - corr_0) qualifie la force du signal directionnel.

Limites à mentionner en entretien
----------------------------------
    - Corrélation ≠ causalité. Un facteur régional commun (sécheresse, crise
      économique, acteur tiers) peut créer une corrélation sans contagion directe.
    - Les pays très actifs (Syrie, Ukraine) corrèlent mécaniquement avec leurs
      voisins parce qu'ils dominent la variance régionale.
    - Pour aller plus loin : modèles de Hawkes (point processes) ou VAR
      (Vector AutoRegression) permettraient de tester la causalité de Granger.

===========================================================================
LISTE DES PAIRES
===========================================================================

Hardcodée à partir de la géographie + présence dans le dataset UCDP.
La fonction analyze_spillover filtre automatiquement les paires dont
un pays n'est pas dans le dataset ou n'a pas assez d'événements.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paires de pays voisins / régionalement liés présents dans UCDP 2014-2024
# Format : (source, cible) — les deux directions sont symétriques dans
# l'analyse, mais l'ordre donne la direction "narrative" principale.
# ---------------------------------------------------------------------------
NEIGHBOR_PAIRS: list[tuple[str, str]] = [
    # Moyen-Orient
    ("Israel",              "Lebanon"),
    ("Israel",              "Syria"),
    ("Iraq",                "Syria"),
    ("Iraq",                "Iran"),
    ("Turkey",              "Syria"),
    ("Yemen (North Yemen)", "Saudi Arabia"),
    # Europe de l'Est
    ("Ukraine",             "Russia (Soviet Union)"),
    # Sahel / Afrique de l'Ouest
    ("Mali",                "Burkina Faso"),
    ("Mali",                "Niger"),
    ("Burkina Faso",        "Niger"),
    ("Niger",               "Nigeria"),
    ("Nigeria",             "Cameroon"),
    # Afrique centrale
    ("DR Congo (Zaire)",    "Rwanda"),
    ("DR Congo (Zaire)",    "Uganda"),
    ("Central African Republic", "Chad"),
    # Corne de l'Afrique / Afrique du Nord-Est
    ("Sudan",               "Chad"),
    ("Sudan",               "Ethiopia"),
    ("Sudan",               "Libya"),
    ("South Sudan",         "Sudan"),
    ("Ethiopia",            "Somalia"),
    # Afrique du Nord
    ("Libya",               "Egypt"),
    ("Libya",               "Tunisia"),
    # Asie du Sud / du Sud-Est
    ("Afghanistan",         "Pakistan"),
    ("Myanmar (Burma)",     "Thailand"),
    # Amérique latine
    ("Colombia",            "Venezuela"),
    ("Mexico",              "Guatemala"),
]


def _normalize(arr: np.ndarray) -> np.ndarray:
    """Centrage-réduction. Renvoie un vecteur de zéros si la série est plate."""
    std = float(arr.std())
    if std < 1e-8:
        return np.zeros_like(arr, dtype=float)
    return (arr - arr.mean()) / std


def compute_lagged_correlations(
    pivot: pd.DataFrame,
    country_a: str,
    country_b: str,
    max_lag: int = 90,
) -> list[float]:
    """Corrélations de Pearson entre A(t) et B(t+lag) pour lag = 0 … max_lag.

    Un pic à lag L signifie que A "précède" B de L jours.
    """
    a = _normalize(pivot[country_a].values.astype(float))
    b = _normalize(pivot[country_b].values.astype(float))

    correlations: list[float] = []
    for lag in range(max_lag + 1):
        if lag == 0:
            c = float(np.corrcoef(a, b)[0, 1])
        else:
            c = float(np.corrcoef(a[:-lag], b[lag:])[0, 1])
        correlations.append(c)

    return correlations


def analyze_spillover(
    daily: pd.DataFrame,
    pairs: Optional[list[tuple[str, str]]] = None,
    max_lag: int = 90,
    min_total_events: int = 200,
) -> tuple[pd.DataFrame, dict]:
    """Analyse la contagion pour toutes les paires de voisins disponibles.

    Parameters
    ----------
    daily : DataFrame agrégé (event_date, country, n_events).
    pairs : liste de paires (A, B). Par défaut : NEIGHBOR_PAIRS.
    max_lag : lag maximal en jours à tester.
    min_total_events : seuil minimum d'événements pour qu'un pays soit inclus.

    Returns
    -------
    summary : DataFrame trié par corrélation max décroissante.
    details : dict {(country_a, country_b): [corr_lag0, corr_lag1, …]}
              pour alimenter les graphiques de détail.
    """
    if pairs is None:
        pairs = NEIGHBOR_PAIRS

    pivot = daily.pivot_table(
        index="event_date",
        columns="country",
        values="n_events",
        fill_value=0,
    )
    available = set(pivot.columns)

    rows: list[dict] = []
    details: dict[tuple[str, str], list[float]] = {}

    for country_a, country_b in pairs:
        # Filtre : les deux pays doivent être dans le dataset
        if country_a not in available or country_b not in available:
            continue
        # Filtre : assez d'événements pour que la corrélation soit significative
        if (pivot[country_a].sum() < min_total_events or
                pivot[country_b].sum() < min_total_events):
            continue

        corrs = compute_lagged_correlations(pivot, country_a, country_b, max_lag)
        best_lag  = int(np.argmax(corrs))
        best_corr = round(float(corrs[best_lag]), 3)
        corr_0    = round(float(corrs[0]), 3)

        details[(country_a, country_b)] = corrs

        rows.append({
            "Source":                  country_a,
            "Cible":                   country_b,
            "Corrélation simultanée":  corr_0,
            "Corrélation max":         best_corr,
            "Lag optimal (jours)":     best_lag,
            # Signal de contagion = le décalage améliore significativement la corrélation
            "Signal contagion ✓":      best_corr > corr_0 + 0.05 and best_lag > 0,
        })

    summary = (
        pd.DataFrame(rows)
        .sort_values("Corrélation max", ascending=False)
        .reset_index(drop=True)
    )
    return summary, details
