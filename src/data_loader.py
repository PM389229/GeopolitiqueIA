"""
Chargement et préparation des données ACLED (ou du sample synthétique).

===========================================================================
VUE D'ENSEMBLE
===========================================================================

Rôle unique de ce fichier : transformer un CSV brut (ACLED ou sample) en
un DataFrame pandas propre, utilisable par le reste du projet. Il fait
aussi les agrégations temporelles (par jour, par semaine).

Pourquoi un fichier dédié ?
    On applique le « Single Responsibility Principle » : un fichier = une
    responsabilité. Avantages :
        - Si la source de données change demain (autre format, API…), on
          modifie un seul endroit.
        - Chaque morceau peut être testé indépendamment.
        - Le code reste lisible : `data_loader.py` ne parle que de données,
          `anomaly_detection.py` ne parle que de modèle, etc.

Ce que contient ce fichier :
    1. La constante DATA_DIR : où chercher les fichiers de données.
    2. Le dictionnaire ACLED_COLUMN_MAP : les colonnes attendues dans le
       CSV (permet de gérer des renommages futurs).
    3. Une fonction privée _resolve_path() : décide quel CSV charger.
    4. Trois fonctions publiques :
        - load_events()       : charge et nettoie le CSV.
        - aggregate_daily()   : agrège les événements par jour et par pays.
        - aggregate_weekly()  : pareil mais par semaine.

===========================================================================
STRATÉGIE DE RECHERCHE DU FICHIER
===========================================================================

Le loader cherche par ordre de priorité :
    1. data/acled.csv          (vraies données ACLED téléchargées par
                                l'utilisateur — priorité maximale)
    2. data/sample_acled.csv   (sample synthétique généré par
                                generate_sample_data.py)
    3. Aucun des deux ?        → on génère le sample à la volée.

Ce fallback en cascade garantit que le projet fonctionne immédiatement
après `git clone`, sans étape manuelle.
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
