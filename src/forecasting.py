"""
Prévision d'activité événementielle et évaluation du risque d'escalade.

===========================================================================
VUE D'ENSEMBLE
===========================================================================

Ce module ajoute la dimension *prédictive* au projet — c'est la brique qui
permet de passer d'un outil purement descriptif ("voici ce qui s'est passé
hier") à un outil opérationnel d'early warning ("voici ce qui risque de
se passer la semaine prochaine").

Pourquoi Prophet ?
    - Modèle additif : décompose une série temporelle en trend +
      saisonnalité + bruit. Lisible, interprétable.
    - Robuste aux données manquantes et aux outliers (parfait pour des
      événements de conflit, par nature irréguliers).
    - Fournit nativement des **intervalles de confiance** (yhat_lower,
      yhat_upper) — indispensable pour parler de risque, pas juste de
      prédiction ponctuelle.
    - Open-source par Meta, largement utilisé en industrie (Uber,
      Airbnb, etc.) pour de la prévision opérationnelle.

Pourquoi PAS un LSTM / Transformer ?
    - Pour 30 à 90 jours d'horizon sur ~120 séries indépendantes, c'est
      sur-dimensionné.
    - Beaucoup moins interprétable (un Prophet, on peut décomposer et
      expliquer le trend ; un LSTM, c'est une boîte noire).
    - Plus coûteux à entraîner et à servir.

C'est exactement le même choix qu'on ferait en industrie pour de la
maintenance prédictive sur des capteurs : Prophet en première approche,
LSTM seulement si on a besoin de capturer des patterns non-linéaires
complexes que Prophet rate.

===========================================================================
CONTENU DU FICHIER
===========================================================================

Fonctions publiques :
    - forecast_country(daily, country, horizon_days=30, train_window=730)
        Entraîne Prophet sur l'historique d'un pays et prédit l'activité
        sur `horizon_days` jours. Renvoie un DataFrame avec yhat,
        yhat_lower, yhat_upper.

    - assess_escalation_risk(historical, forecast)
        Compare la prévision aux statistiques historiques du pays et
        renvoie un niveau de risque ('low', 'medium', 'high') + un
        raisonnement textuel.

Détails d'implémentation :
    - Prophet est importé PARESSEUSEMENT (à l'intérieur des fonctions)
      pour ne pas bloquer le reste du module en l'absence de la lib.
    - On limite par défaut l'entraînement aux 2 dernières années
      (`train_window=730`) : un conflit qui dormait pendant 20 ans suivi
      d'une escalade récente serait sous-estimé sinon. C'est exactement
      le compromis "recent vs. long-term" classique en forecasting
      industriel.
    - Les logs de Prophet sont silencés (sortie pandas-only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import logging
import numpy as np
import pandas as pd


# Prophet est très verbeux par défaut (logs CmdStanPy). On les met en sourdine.
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


@dataclass
class EscalationRisk:
    level: Literal["low", "medium", "high"]
    score: float           # Métrique numérique (Z-score équivalent sur la prévision)
    reasoning: str         # Phrase explicative


@dataclass
class BacktestResult:
    compared: pd.DataFrame  # ds, yhat, yhat_lower, yhat_upper, n_events
    train_end: pd.Timestamp
    rmse: float             # Erreur quadratique moyenne
    mae: float              # Erreur absolue moyenne
    mape: float             # Erreur relative moyenne (% ; NaN si baseline ≈ 0)
    coverage: float         # Fraction de points dont la vraie valeur tombe dans l'IC
    interval_width: float   # Largeur nominale de l'IC (ex: 0.80)


# --------------------------------------------------------------------------- #
# Forecasting
# --------------------------------------------------------------------------- #

def forecast_country(
    daily: pd.DataFrame,
    country: str,
    horizon_days: int = 30,
    train_window: int = 730,
    interval_width: float = 0.80,
) -> pd.DataFrame:
    """Entraîne Prophet sur l'historique du pays et prédit l'activité future.

    Paramètres
    ----------
    daily : DataFrame produit par data_loader.aggregate_daily()
        (doit contenir les colonnes event_date, country, n_events).
    country : pays à modéliser.
    horizon_days : nombre de jours à prédire dans le futur.
    train_window : nombre de jours d'historique à utiliser pour
        l'entraînement (par défaut 730 jours = 2 ans). Permet d'ignorer
        les régimes très anciens qui ne sont plus représentatifs.
    interval_width : largeur de l'intervalle de confiance (0.80 = 80 %).

    Renvoie
    -------
    DataFrame avec colonnes : ds, yhat, yhat_lower, yhat_upper, is_forecast.
        - is_forecast=False sur les lignes historiques.
        - is_forecast=True sur les lignes prédites.
    """
    from prophet import Prophet  # import paresseux (lib lourde)

    sub = daily[daily["country"] == country].sort_values("event_date")
    if sub.empty:
        raise ValueError(f"Aucune donnée pour {country}.")

    # On limite à la fenêtre d'entraînement
    cutoff = sub["event_date"].max() - pd.Timedelta(days=train_window)
    train = sub[sub["event_date"] >= cutoff]

    # Format attendu par Prophet : colonnes ds (date) et y (valeur).
    df_prophet = train.rename(columns={"event_date": "ds", "n_events": "y"})[["ds", "y"]]

    model = Prophet(
        interval_width=interval_width,
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.1,  # un peu plus flexible que défaut (0.05)
    )
    model.fit(df_prophet)

    future = model.make_future_dataframe(periods=horizon_days, freq="D")
    forecast = model.predict(future)

    forecast = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    forecast["yhat"] = forecast["yhat"].clip(lower=0)
    forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0)
    forecast["yhat_upper"] = forecast["yhat_upper"].clip(lower=0)

    last_train_date = df_prophet["ds"].max()
    forecast["is_forecast"] = forecast["ds"] > last_train_date

    return forecast


# --------------------------------------------------------------------------- #
# Évaluation du risque d'escalade
# --------------------------------------------------------------------------- #

def assess_escalation_risk(
    historical: pd.DataFrame,
    forecast: pd.DataFrame,
    country: str,
    baseline_days: int = 90,
) -> EscalationRisk:
    """Évalue le risque d'escalade en comparant la prévision à la baseline.

    Méthode (simple mais robuste) :
        1. On calcule la moyenne et l'écart-type sur les `baseline_days`
           jours précédant le début de la prévision.
        2. On compare le pic maximum de la prévision (yhat_upper le plus
           élevé sur l'horizon) à cette baseline.
        3. On exprime l'écart en Z-score équivalent et on classe :
            - Z < 2     : low
            - 2 ≤ Z < 4 : medium
            - Z ≥ 4     : high

    L'avantage de cette approche : on raisonne en termes que tout le monde
    comprend ("le modèle prévoit X événements/jour, soit Z fois l'écart-type
    récent"). C'est interprétable, défendable en entretien.
    """
    hist_sub = historical[historical["country"] == country].sort_values("event_date")
    if hist_sub.empty:
        return EscalationRisk(
            level="low", score=0.0,
            reasoning=f"Aucune donnée historique pour {country}.",
        )

    last_date = hist_sub["event_date"].max()
    cutoff = last_date - pd.Timedelta(days=baseline_days)
    baseline = hist_sub[hist_sub["event_date"] >= cutoff]["n_events"]

    mu = baseline.mean()
    sigma = baseline.std()
    if sigma == 0 or np.isnan(sigma):
        sigma = max(mu, 1.0)  # fallback : on évite la division par 0

    future_only = forecast[forecast["is_forecast"]]
    if future_only.empty:
        return EscalationRisk(
            level="low", score=0.0,
            reasoning="Pas de prévision future disponible.",
        )

    peak_upper = future_only["yhat_upper"].max()
    peak_yhat = future_only["yhat"].max()
    z = (peak_yhat - mu) / sigma

    if z < 2:
        level: Literal["low", "medium", "high"] = "low"
        verdict = "Activité prévue cohérente avec la baseline récente."
    elif z < 4:
        level = "medium"
        verdict = "Hausse modérée prévue par rapport à la baseline récente."
    else:
        level = "high"
        verdict = "Forte escalade prévue : pic significatif au-dessus de la baseline."

    reasoning = (
        f"Baseline {baseline_days}j ({country}) : "
        f"μ={mu:.1f} évts/j, σ={sigma:.1f}. "
        f"Prévision : pic {peak_yhat:.1f} évts/j "
        f"(IC sup : {peak_upper:.1f}). "
        f"Z-score équivalent : {z:.2f}. "
        f"{verdict}"
    )
    return EscalationRisk(level=level, score=float(z), reasoning=reasoning)


# --------------------------------------------------------------------------- #
# Backtest — validation du modèle sur données connues
# --------------------------------------------------------------------------- #

def backtest_country(
    daily: pd.DataFrame,
    country: str,
    test_days: int = 60,
    train_window: int = 730,
    interval_width: float = 0.80,
) -> BacktestResult:
    """Évalue le modèle Prophet en backtest sur les `test_days` derniers
    jours de l'historique du pays.

    Principe :
        1. On coupe artificiellement les données à T - test_days.
        2. On entraîne Prophet uniquement sur la partie tronquée.
        3. On prédit les test_days suivants.
        4. On compare aux vraies valeurs (que le modèle n'a jamais vues).

    C'est l'équivalent train/test split, mais respectant l'ordre temporel
    (pas de leakage du futur dans le train). Standard de l'industrie en
    forecasting opérationnel.

    Renvoie un BacktestResult avec :
        - compared    : DataFrame ds, yhat, yhat_lower, yhat_upper, n_events
        - rmse / mae  : métriques d'erreur
        - mape        : erreur en pourcentage (utile pour comparer entre pays)
        - coverage    : fraction des vraies valeurs tombant dans l'IC
                        (idéalement proche d'interval_width — ex: 0.80)
    """
    from prophet import Prophet

    sub = daily[daily["country"] == country].sort_values("event_date")
    if sub.empty:
        raise ValueError(f"Aucune donnée pour {country}.")

    max_date = sub["event_date"].max()
    cutoff = max_date - pd.Timedelta(days=test_days)

    train_start = cutoff - pd.Timedelta(days=train_window)
    train = sub[(sub["event_date"] >= train_start) &
                (sub["event_date"] < cutoff)]
    test = sub[sub["event_date"] >= cutoff]

    if len(train) < 60 or test.empty:
        raise ValueError(
            f"Pas assez d'historique pour un backtest sur {country} "
            f"(train: {len(train)} jours, test: {len(test)} jours)."
        )

    df_prophet = train.rename(columns={"event_date": "ds", "n_events": "y"})[["ds", "y"]]

    model = Prophet(
        interval_width=interval_width,
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.1,
    )
    model.fit(df_prophet)

    future = model.make_future_dataframe(periods=test_days, freq="D")
    forecast = model.predict(future)

    # On garde uniquement la période de test
    forecast = forecast[forecast["ds"] >= cutoff][
        ["ds", "yhat", "yhat_lower", "yhat_upper"]
    ].copy()
    forecast["yhat"] = forecast["yhat"].clip(lower=0)
    forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0)
    forecast["yhat_upper"] = forecast["yhat_upper"].clip(lower=0)

    # Jointure avec la vérité observée
    test = test.rename(columns={"event_date": "ds"})[["ds", "n_events"]]
    compared = forecast.merge(test, on="ds", how="inner")

    # Métriques
    errors = compared["n_events"] - compared["yhat"]
    rmse = float(np.sqrt((errors ** 2).mean()))
    mae = float(errors.abs().mean())

    # MAPE : on évite la division par 0 (pays peu actifs)
    baseline_mean = compared["n_events"].mean()
    if baseline_mean > 0.5:
        mape = float((errors.abs() / compared["n_events"].clip(lower=1)).mean() * 100)
    else:
        mape = float("nan")

    in_ci = (
        (compared["n_events"] >= compared["yhat_lower"]) &
        (compared["n_events"] <= compared["yhat_upper"])
    )
    coverage = float(in_ci.mean())

    return BacktestResult(
        compared=compared,
        train_end=cutoff,
        rmse=rmse,
        mae=mae,
        mape=mape,
        coverage=coverage,
        interval_width=interval_width,
    )
