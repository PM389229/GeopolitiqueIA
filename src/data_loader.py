"""
Chargement et préparation des données ACLED (ou du sample synthétique).

Le loader cherche par ordre de priorité :
    1. data/acled.csv  (vraies données ACLED téléchargées par l'utilisateur)
    2. data/sample_acled.csv  (sample synthétique, généré par generate_sample_data.py)

Si aucun n'est trouvé, le sample est généré automatiquement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Mapping des colonnes ACLED réelles -> colonnes utilisées dans le projet.
# Permet de gérer aussi bien le format ACLED standard que notre sample.
ACLED_COLUMN_MAP = {
    "event_id_cnty": "event_id_cnty",
    "event_date":    "event_date",
    "year":          "year",
    "country":       "country",
    "event_type":    "event_type",
    "fatalities":    "fatalities",
    "latitude":      "latitude",
    "longitude":     "longitude",
}

REQUIRED_COLUMNS = list(ACLED_COLUMN_MAP.values())


def _resolve_path(custom: Optional[str | Path] = None) -> Path:
    if custom is not None:
        p = Path(custom)
        if p.exists():
            return p
        raise FileNotFoundError(f"Fichier introuvable : {p}")

    real = DATA_DIR / "acled.csv"
    if real.exists():
        return real

    sample = DATA_DIR / "sample_acled.csv"
    if sample.exists():
        return sample

    # Sinon, on génère le sample à la volée.
    print("[data_loader] Aucun dataset trouvé, génération du sample synthétique…")
    from src.generate_sample_data import main as gen
    gen()
    return sample


def load_events(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Charge les événements ACLED (ou le sample) en DataFrame."""
    p = _resolve_path(path)
    df = pd.read_csv(p)

    # Ne garder que les colonnes utiles, en étant tolérant à la casse / espaces.
    df.columns = [c.strip() for c in df.columns]
    keep = [c for c in df.columns if c in ACLED_COLUMN_MAP]
    df = df[keep].rename(columns=ACLED_COLUMN_MAP)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Colonnes manquantes dans {p.name} : {missing}. "
            f"Attendu (format ACLED) : {REQUIRED_COLUMNS}"
        )

    df["event_date"] = pd.to_datetime(df["event_date"])
    df["fatalities"] = df["fatalities"].fillna(0).astype(int)
    df = df.dropna(subset=["country", "event_type", "latitude", "longitude"])
    df["country"] = df["country"].astype(str).str.strip()
    df["event_type"] = df["event_type"].astype(str).str.strip()

    return df.reset_index(drop=True)


def aggregate_daily(df: pd.DataFrame, country: Optional[str] = None) -> pd.DataFrame:
    """Renvoie le nombre d'événements + total fatalités par jour (et par pays)."""
    if country is not None:
        df = df[df["country"] == country]

    if df.empty:
        return pd.DataFrame(columns=["event_date", "country", "n_events", "fatalities"])

    grp = (
        df.groupby([pd.Grouper(key="event_date", freq="D"), "country"])
          .agg(n_events=("event_id_cnty", "count"),
               fatalities=("fatalities", "sum"))
          .reset_index()
    )
    return grp


def aggregate_weekly(df: pd.DataFrame, country: Optional[str] = None) -> pd.DataFrame:
    """Aggrégation hebdomadaire (lundi début de semaine)."""
    if country is not None:
        df = df[df["country"] == country]
    if df.empty:
        return pd.DataFrame(columns=["event_date", "country", "n_events", "fatalities"])
    grp = (
        df.groupby([pd.Grouper(key="event_date", freq="W-MON"), "country"])
          .agg(n_events=("event_id_cnty", "count"),
               fatalities=("fatalities", "sum"))
          .reset_index()
    )
    return grp


if __name__ == "__main__":
    df = load_events()
    print(f"Chargé : {len(df):,} événements")
    print(f"Pays   : {sorted(df['country'].unique())}")
    print(df.head())
