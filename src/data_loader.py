"""
Chargement et préparation des données de conflit.

===========================================================================
VUE D'ENSEMBLE
===========================================================================

Rôle unique de ce fichier : transformer un CSV brut (UCDP, ACLED, ou notre
sample synthétique) en un DataFrame pandas propre, utilisable par le reste
du projet. Il fait aussi les agrégations temporelles (par jour, par semaine).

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
    2. Les mappings de colonnes pour les deux formats supportés (UCDP, ACLED).
    3. Une fonction privée _resolve_path() : décide quel CSV charger.
    4. Trois fonctions publiques :
        - load_events()       : charge et nettoie le CSV (auto-détection
                                du format UCDP vs ACLED).
        - aggregate_daily()   : agrège les événements par jour et par pays.
        - aggregate_weekly()  : pareil mais par semaine.

===========================================================================
STRATÉGIE DE RECHERCHE DU FICHIER
===========================================================================

Le loader cherche par ordre de priorité :
    1. data/ucdp.csv            (UCDP complet, 385k évts, ~240 MB,
                                 PAS commité dans le repo car trop gros).
    2. data/ucdp_recent.csv.gz  (subset UCDP 2014-2024 compressé,
                                 ~150k évts, ~15 MB, commité dans le repo
                                 pour que Streamlit Cloud puisse tourner
                                 sur de vraies données).
    3. data/acled.csv           (vraies données ACLED téléchargées par
                                 l'utilisateur, format ACLED).
    4. data/sample_acled.csv    (sample synthétique généré par
                                 generate_sample_data.py).
    5. Aucun des quatre ?       → on génère le sample à la volée.

Ce fallback en cascade garantit que le projet fonctionne immédiatement
après `git clone`, sans étape manuelle.

===========================================================================
FORMATS SUPPORTÉS
===========================================================================

UCDP GED (https://ucdp.uu.se/downloads/) :
    - Colonnes utilisées : id, date_start, year, country, type_of_violence,
                           best, latitude, longitude.
    - `type_of_violence` (1/2/3) est traduit en libellés lisibles.
    - `date_start` parsé en datetime.

ACLED (https://acleddata.com/) :
    - Colonnes utilisées : event_id_cnty, event_date, year, country,
                           event_type, fatalities, latitude, longitude.

Quel que soit le format en entrée, la sortie est uniforme : un DataFrame
avec les colonnes [event_id_cnty, event_date, year, country, event_type,
fatalities, latitude, longitude]. Le reste du projet ne voit qu'un seul
format, peu importe la source.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Format ACLED : noms de colonnes identiques en entrée et en sortie.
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

# Format UCDP : on renomme les colonnes vers notre format unifié.
UCDP_COLUMN_MAP = {
    "id":               "event_id_cnty",
    "date_start":       "event_date",
    "year":             "year",
    "country":          "country",
    "type_of_violence": "event_type",
    "best":             "fatalities",
    "latitude":         "latitude",
    "longitude":        "longitude",
}

# UCDP code "type_of_violence" (1, 2, 3) -> libellé lisible.
# Source : UCDP GED Codebook v25.1.
UCDP_VIOLENCE_LABELS = {
    1: "State-based conflict",       # Combats impliquant un gouvernement.
    2: "Non-state conflict",         # Combats entre groupes armés non-étatiques.
    3: "One-sided violence",         # Violence contre des civils.
}

REQUIRED_COLUMNS = list(ACLED_COLUMN_MAP.values())


# --------------------------------------------------------------------------- #
# Résolution du fichier source
# --------------------------------------------------------------------------- #

def _resolve_path(custom: Optional[str | Path] = None) -> Path:
    """Renvoie le chemin du CSV à charger, selon la cascade de priorités."""
    if custom is not None:
        p = Path(custom)
        if p.exists():
            return p
        raise FileNotFoundError(f"Fichier introuvable : {p}")

    # Ordre de priorité : UCDP complet > UCDP subset compressé > ACLED > sample.
    for name in ["ucdp.csv", "ucdp_recent.csv.gz", "acled.csv", "sample_acled.csv"]:
        p = DATA_DIR / name
        if p.exists():
            return p

    # Aucun fichier trouvé : on génère le sample à la volée.
    print("[data_loader] Aucun dataset trouvé, génération du sample synthétique…")
    from src.generate_sample_data import main as gen
    gen()
    return DATA_DIR / "sample_acled.csv"


def _detect_format(path: Path) -> str:
    """Détecte le format d'un CSV en regardant ses colonnes.

    Renvoie 'ucdp' ou 'acled'. UCDP est reconnu à la présence simultanée
    de `date_start` et `type_of_violence` ; sinon on suppose ACLED.
    """
    # On ne lit que l'en-tête, pas tout le fichier.
    header = pd.read_csv(path, nrows=0).columns.tolist()
    header_set = {c.strip() for c in header}

    if {"date_start", "type_of_violence"}.issubset(header_set):
        return "ucdp"
    return "acled"


# --------------------------------------------------------------------------- #
# Loaders spécifiques à chaque format
# --------------------------------------------------------------------------- #

def _load_ucdp(path: Path) -> pd.DataFrame:
    """Charge un CSV UCDP et le transforme en format unifié."""
    # On ne lit que les colonnes utiles : économise de la RAM sur les gros CSV.
    usecols = list(UCDP_COLUMN_MAP.keys())
    df = pd.read_csv(path, usecols=usecols)
    df = df.rename(columns=UCDP_COLUMN_MAP)

    # Le format date UCDP est "2017-07-31 00:00:00.000" -> on garde juste la date.
    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")

    # event_id_cnty doit être une string (notre code l'utilise comme identifiant).
    df["event_id_cnty"] = df["event_id_cnty"].astype(str)

    # Conversion des codes type_of_violence en libellés lisibles.
    df["event_type"] = (
        df["event_type"].map(UCDP_VIOLENCE_LABELS).fillna("Unknown")
    )

    return df


def _load_acled(path: Path) -> pd.DataFrame:
    """Charge un CSV ACLED (ou notre sample) et l'aligne sur le format unifié."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    keep = [c for c in df.columns if c in ACLED_COLUMN_MAP]
    df = df[keep].rename(columns=ACLED_COLUMN_MAP)

    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")
    return df


# --------------------------------------------------------------------------- #
# API publique
# --------------------------------------------------------------------------- #

def load_events(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Charge un dataset d'événements de conflit et renvoie un DataFrame propre.

    Le format est auto-détecté (UCDP vs ACLED) à partir des colonnes du CSV.
    En sortie, le DataFrame a toujours les mêmes colonnes, quel que soit le
    format d'entrée.
    """
    p = _resolve_path(path)
    fmt = _detect_format(p)

    print(f"[data_loader] Chargement de {p.name} (format détecté : {fmt})…")
    df = _load_ucdp(p) if fmt == "ucdp" else _load_acled(p)

    # Vérification que toutes les colonnes attendues sont là.
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Colonnes manquantes dans {p.name} après mapping : {missing}. "
            f"Attendu : {REQUIRED_COLUMNS}"
        )

    # Nettoyage final, commun aux deux formats.
    df["fatalities"] = pd.to_numeric(df["fatalities"], errors="coerce").fillna(0).astype(int)
    df = df.dropna(subset=["event_date", "country", "event_type",
                           "latitude", "longitude"])
    df["country"] = df["country"].astype(str).str.strip()
    df["event_type"] = df["event_type"].astype(str).str.strip()

    return df.reset_index(drop=True)


def aggregate_daily(df: pd.DataFrame, country: Optional[str] = None) -> pd.DataFrame:
    """Renvoie le nombre d'événements + total fatalités par jour (et par pays).

    IMPORTANT : on remplit aussi les jours SANS événement avec des zéros, dans
    la plage temporelle de chaque pays. Sans ça :
      - le Z-score glissant de 30 jours compterait 30 *événements* au lieu de
        30 *jours calendaires* (résultats faussés sur les pays peu actifs) ;
      - les visualisations relieraient des points distants par une ligne droite
        trompeuse (les "gaps" temporels disparaissent visuellement).
    """
    if country is not None:
        df = df[df["country"] == country]

    if df.empty:
        return pd.DataFrame(columns=["event_date", "country", "n_events", "fatalities"])

    # Comptes bruts (jours avec événement uniquement).
    grp = (
        df.groupby([pd.Grouper(key="event_date", freq="D"), "country"])
          .agg(n_events=("event_id_cnty", "count"),
               fatalities=("fatalities", "sum"))
          .reset_index()
    )

    # Pour chaque pays, on reindexe sur toute la plage de dates entre son
    # premier et son dernier événement, en remplissant les jours manquants
    # par 0. On reste localisé à la plage du pays pour ne pas inventer des
    # zéros avant qu'on ait commencé à observer ce pays.
    # On exclut la colonne `country` du reindex pour éviter une erreur de
    # type (fill_value=0 vs colonne string), on la rajoute après.
    parts = []
    for c, sub in grp.groupby("country"):
        sub = sub.sort_values("event_date").drop(columns="country")
        full_range = pd.date_range(
            start=sub["event_date"].min(),
            end=sub["event_date"].max(),
            freq="D",
        )
        sub = (
            sub.set_index("event_date")
               .reindex(full_range, fill_value=0)
               .rename_axis("event_date")
               .reset_index()
        )
        sub["country"] = c
        parts.append(sub)

    return pd.concat(parts, ignore_index=True)


def aggregate_weekly(df: pd.DataFrame, country: Optional[str] = None) -> pd.DataFrame:
    """Agrégation hebdomadaire (lundi début de semaine).

    Comme aggregate_daily, on comble les semaines sans événement par 0 pour
    avoir une série temporelle continue.
    """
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

    parts = []
    for c, sub in grp.groupby("country"):
        sub = sub.sort_values("event_date").drop(columns="country")
        full_range = pd.date_range(
            start=sub["event_date"].min(),
            end=sub["event_date"].max(),
            freq="W-MON",
        )
        sub = (
            sub.set_index("event_date")
               .reindex(full_range, fill_value=0)
               .rename_axis("event_date")
               .reset_index()
        )
        sub["country"] = c
        parts.append(sub)

    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    df = load_events()
    print(f"Chargé : {len(df):,} événements")
    print(f"Pays   : {df['country'].nunique()}")
    print(f"Période: {df['event_date'].min().date()} → {df['event_date'].max().date()}")
    print(df.head())
