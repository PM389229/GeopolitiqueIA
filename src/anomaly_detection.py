"""
Détection d'anomalies sur séries temporelles d'événements de conflit.

===========================================================================
VUE D'ENSEMBLE
===========================================================================

C'est LE cœur du projet. Ce fichier prend des séries temporelles propres
(produites par data_loader.py) et identifie les jours anormaux — c'est-à-dire
les jours où l'activité événementielle s'écarte fortement de la normale
historique du pays.

L'analogie à retenir pour un entretien :
    C'est exactement la même logique qu'un système de détection de pannes
    industrielles. On apprend le comportement normal d'un capteur, on alerte
    quand il dévie. Sauf qu'ici, le « capteur » mesure des événements
    géopolitiques au lieu d'une température.

===========================================================================
DEUX APPROCHES, EN PARALLÈLE
===========================================================================

1. Z-score glissant — statistique classique
   --------------------------------------
   - Pour chaque jour, on compare la valeur observée à la moyenne et
     l'écart-type des N jours précédents.
   - Si |Z| > seuil (par défaut 2.5), on flague.
   - Avantages : simple, lisible, robuste, pas besoin d'entraînement.
   - Limites : ne regarde qu'UNE seule dimension (le compte d'événements).

2. Isolation Forest — machine learning non supervisé
   -------------------------------------------------
   - Algorithme qui « isole » les points anormaux dans un arbre de
     décisions aléatoires. Les points faciles à isoler = les anomalies.
   - On lui donne plusieurs features par jour : valeur, moyennes mobiles
     7j et 30j, delta j-1, écart à la moyenne 30j.
   - Avantages : capture des patterns multivariés que le Z-score rate.
   - Très utilisé en industrie pour la détection de pannes et de fraude.

3. Combinaison (fonction detect_all)
   ---------------------------------
   - Un jour est marqué anormal si AU MOINS UNE des deux méthodes l'a
     flagué (consensus mou).
   - Donne un bon compromis rappel / précision.

===========================================================================
CONTENU DU FICHIER
===========================================================================

Fonctions publiques :
    - rolling_zscore(series, window, min_periods)
        Calcule le Z-score glissant d'une série univariée.

    - detect_anomalies_zscore(daily, value_col, window, threshold)
        Applique le Z-score sur chaque pays et flague les anomalies.

    - detect_anomalies_isoforest(daily, value_col, contamination)
        Entraîne un Isolation Forest par pays. Renvoie un IsoForestResult
        (dataclass avec le DataFrame + le modèle + le scaler).

    - detect_all(daily, ...)
        Combine les deux méthodes. C'est la fonction « one-shot » qu'on
        appelle depuis app.py et demo.py.

    - summarize_anomalies(detected)
        Regroupe les jours anormaux contigus en épisodes lisibles.
        Transforme une liste de points en liste d'incidents.

Détails d'implémentation à noter :
    - Les modèles sklearn sont importés PARESSEUSEMENT (à l'intérieur des
      fonctions) pour que le module reste utilisable même si sklearn n'est
      pas installé (tant qu'on ne touche qu'au Z-score).
    - Un Isolation Forest est entraîné PAR PAYS, pas globalement : sinon
      le modèle confondrait les baselines très différentes (Ukraine vs
      Mexique). C'est un choix volontaire.
    - Les features mobiles (rolling_mean_7, _30) génèrent des NaN sur les
      premiers jours : on les remplit avec bfill() + fillna(0) avant
      d'entraîner le modèle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

# Import sklearn paresseusement (lazy) : permet d'utiliser le module pour
# du Z-score pur même si sklearn n'est pas installé.
if TYPE_CHECKING:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------------------------- #
# Méthode 1 : Z-score glissant
# --------------------------------------------------------------------------- #

def rolling_zscore(
    series: pd.Series,
    window: int = 30,
    min_periods: int = 14,
) -> pd.Series:
    """Z-score calculé sur une fenêtre glissante.

    On compare chaque point à la moyenne et l'écart-type des `window` jours
    précédents (ou semaines, peu importe la granularité). Cela rend la méthode
    robuste aux changements de régime sur le long terme.
    """
    rolling = series.rolling(window=window, min_periods=min_periods)
    mean = rolling.mean()
    std = rolling.std().replace(0, np.nan)
    return (series - mean) / std


def detect_anomalies_zscore(
    daily_or_weekly: pd.DataFrame,
    value_col: str = "n_events",
    window: int = 30,
    threshold: float = 2.5,
) -> pd.DataFrame:
    """Renvoie le DataFrame enrichi d'une colonne `is_anomaly_z` (bool) et
    `zscore` (float).

    `daily_or_weekly` doit contenir les colonnes [`event_date`, `country`,
    value_col]. La détection est faite pays par pays.
    """
    out_parts = []
    for country, sub in daily_or_weekly.groupby("country"):
        sub = sub.sort_values("event_date").copy()
        sub["zscore"] = rolling_zscore(sub[value_col], window=window)
        sub["is_anomaly_z"] = sub["zscore"] > threshold
        out_parts.append(sub)
    return pd.concat(out_parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# Méthode 2 : Isolation Forest
# --------------------------------------------------------------------------- #

@dataclass
class IsoForestResult:
    df: pd.DataFrame
    model: object  # IsolationForest (importé paresseusement)
    scaler: object  # StandardScaler
    features: list[str]


def _build_features(sub: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Crée des features temporelles à partir d'une série univariée :
    valeur courante, moyenne 7j, moyenne 30j, écart à la moyenne, delta j-1.
    """
    s = sub[value_col].astype(float)
    feats = pd.DataFrame({
        "value":          s,
        "rolling_mean_7": s.rolling(7,  min_periods=3).mean(),
        "rolling_mean_30": s.rolling(30, min_periods=7).mean(),
        "delta_1d":       s.diff(),
    })
    feats["dev_from_mean_30"] = feats["value"] - feats["rolling_mean_30"]
    return feats


def detect_anomalies_isoforest(
    daily_or_weekly: pd.DataFrame,
    value_col: str = "n_events",
    contamination: float = 0.03,
    random_state: int = 42,
) -> IsoForestResult:
    """Entraîne un Isolation Forest pays par pays (un modèle global pourrait
    confondre les baselines). Renvoie le DataFrame enrichi.

    Pourquoi Isolation Forest ?
    - Pas besoin de labels (non supervisé), parfait pour détecter des
      événements rares.
    - Robuste aux features non-gaussiennes.
    - Très utilisé en monitoring industriel (détection de pannes).
    """
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    parts = []
    feature_cols = ["value", "rolling_mean_7", "rolling_mean_30",
                    "delta_1d", "dev_from_mean_30"]

    for country, sub in daily_or_weekly.groupby("country"):
        sub = sub.sort_values("event_date").copy()
        feats = _build_features(sub, value_col)
        feats = feats.bfill().fillna(0)

        scaler = StandardScaler()
        X = scaler.fit_transform(feats[feature_cols])

        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
        )
        labels = model.fit_predict(X)
        # IsolationForest : -1 = anomalie, +1 = normal
        sub["is_anomaly_if"] = labels == -1
        sub["if_score"] = -model.score_samples(X)  # plus c'est haut, plus c'est anormal
        parts.append(sub)

    out = pd.concat(parts, ignore_index=True)
    return IsoForestResult(df=out, model=model, scaler=scaler, features=feature_cols)


# --------------------------------------------------------------------------- #
# Combinaison + utilitaires
# --------------------------------------------------------------------------- #

def detect_all(
    daily_or_weekly: pd.DataFrame,
    value_col: str = "n_events",
    z_window: int = 30,
    z_threshold: float = 2.5,
    contamination: float = 0.03,
) -> pd.DataFrame:
    """Combine les deux méthodes et renvoie un DataFrame enrichi avec :
    - is_anomaly_z, zscore (méthode statistique)
    - is_anomaly_if, if_score (Isolation Forest)
    - is_anomaly (consensus : au moins une des deux méthodes)
    """
    z_df = detect_anomalies_zscore(
        daily_or_weekly, value_col=value_col,
        window=z_window, threshold=z_threshold,
    )
    iso = detect_anomalies_isoforest(
        daily_or_weekly, value_col=value_col, contamination=contamination,
    )

    merged = z_df.merge(
        iso.df[["event_date", "country", "is_anomaly_if", "if_score"]],
        on=["event_date", "country"],
        how="left",
    )
    merged["is_anomaly"] = merged["is_anomaly_z"].fillna(False) | merged["is_anomaly_if"].fillna(False)
    return merged


def summarize_anomalies(detected: pd.DataFrame) -> pd.DataFrame:
    """Regroupe les jours anormaux contigus en 'épisodes' lisibles."""
    parts = []
    for country, sub in detected.groupby("country"):
        sub = sub.sort_values("event_date").reset_index(drop=True)
        flag = sub["is_anomaly"].fillna(False).to_numpy()
        if not flag.any():
            continue
        # Identification d'épisodes : suites consécutives de True
        episodes = []
        i = 0
        while i < len(flag):
            if not flag[i]:
                i += 1
                continue
            j = i
            while j < len(flag) and flag[j]:
                j += 1
            episode = sub.iloc[i:j]
            episodes.append({
                "country": country,
                "start": episode["event_date"].iloc[0],
                "end": episode["event_date"].iloc[-1],
                "duration_days": (episode["event_date"].iloc[-1] - episode["event_date"].iloc[0]).days + 1,
                "peak_events": int(episode["n_events"].max()),
                "total_events": int(episode["n_events"].sum()),
                "max_zscore": float(episode["zscore"].max() if "zscore" in episode else np.nan),
            })
            i = j
        parts.extend(episodes)
    return pd.DataFrame(parts).sort_values(["country", "start"]).reset_index(drop=True)


if __name__ == "__main__":
    from src.data_loader import load_events, aggregate_daily

    df = load_events()
    daily = aggregate_daily(df)
    detected = detect_all(daily)
    summary = summarize_anomalies(detected)

    print(f"\n{detected['is_anomaly'].sum()} jours marqués comme anomalies "
          f"({detected['is_anomaly'].mean():.1%} du total)")
    print(f"\nÉpisodes détectés :")
    print(summary.to_string(index=False))
