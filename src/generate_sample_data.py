"""
Génère un jeu de données synthétique imitant le format ACLED.

L'objectif n'est PAS de remplacer les vraies données ACLED, mais de fournir
un dataset réaliste pour que le projet tourne immédiatement après clone, sans
que l'utilisateur ait besoin de s'inscrire à ACLED.

Le dataset inclut volontairement des anomalies (escalades brutales d'événements
sur certaines périodes) pour que le modèle de détection ait quelque chose à
trouver.

Pour utiliser de vraies données ACLED :
    1. Créer un compte gratuit sur https://acleddata.com/
    2. Télécharger un export CSV (ex: Africa, Middle East, dernière année)
    3. Le placer dans data/acled.csv
    4. Le data_loader le détectera automatiquement
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path


# Pays inclus + coordonnées approximatives de leur capitale (pour la viz).
# Sélection volontairement géopolitiquement variée.
COUNTRIES = {
    "Ukraine":      (50.45, 30.52),
    "Syria":        (33.51, 36.29),
    "Yemen":        (15.35, 44.20),
    "Sudan":        (15.50, 32.55),
    "Mali":         (12.65, -8.00),
    "Burkina Faso": (12.37, -1.52),
    "Nigeria":      ( 9.07,  7.49),
    "Somalia":      ( 2.04, 45.34),
    "Myanmar":      (16.87, 96.20),
    "Ethiopia":     ( 9.03, 38.74),
    "Mexico":       (19.43, -99.13),
    "Colombia":     ( 4.71, -74.07),
}

EVENT_TYPES = [
    "Battles",
    "Violence against civilians",
    "Explosions/Remote violence",
    "Protests",
    "Riots",
    "Strategic developments",
]

# Probabilité de base de chaque type d'événement (somme = 1)
EVENT_PROBS = [0.25, 0.20, 0.15, 0.20, 0.12, 0.08]

# Niveau de "tension de fond" par pays (multiplicateur du nombre d'événements
# par jour). Plus le chiffre est élevé, plus le pays a d'événements quotidiens.
COUNTRY_BASELINE = {
    "Ukraine":      18.0,
    "Syria":        12.0,
    "Yemen":         8.0,
    "Sudan":        10.0,
    "Mali":          5.0,
    "Burkina Faso":  6.0,
    "Nigeria":       9.0,
    "Somalia":       7.0,
    "Myanmar":       8.0,
    "Ethiopia":      6.0,
    "Mexico":        7.0,
    "Colombia":      5.0,
}

# Anomalies à injecter : (pays, date_debut, duree_jours, multiplicateur).
# Ces périodes simulent des escalades brutales (offensive, vague d'attentats...)
# que notre modèle devra pouvoir retrouver.
INJECTED_ANOMALIES = [
    ("Ukraine",      "2024-02-20",  21, 4.5),
    ("Sudan",        "2023-04-15",  30, 3.8),
    ("Burkina Faso", "2023-09-10",  14, 3.2),
    ("Yemen",        "2024-07-05",  10, 3.5),
    ("Mali",         "2023-11-25",  18, 3.0),
    ("Nigeria",      "2024-05-12",  12, 2.8),
]


def _build_daily_event_counts(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Pour chaque pays et chaque jour, tire un nombre d'événements.

    Le nombre suit une loi de Poisson dont le lambda dépend :
    - du baseline du pays
    - d'une saisonnalité hebdomadaire (un peu plus le week-end)
    - des anomalies injectées
    """
    dates = pd.date_range(start_date, end_date, freq="D")
    rows = []
    for country, baseline in COUNTRY_BASELINE.items():
        # Base + petite saisonnalité hebdo + bruit lent
        weekly = 1.0 + 0.15 * np.sin(2 * np.pi * np.arange(len(dates)) / 7)
        slow_noise = rng.normal(1.0, 0.10, size=len(dates))
        lam = baseline * weekly * slow_noise
        lam = np.clip(lam, 0.5, None)

        # Injection des anomalies
        for c, ad, dur, mult in INJECTED_ANOMALIES:
            if c != country:
                continue
            ad_ts = pd.Timestamp(ad)
            mask = (dates >= ad_ts) & (dates < ad_ts + pd.Timedelta(days=dur))
            lam = np.where(mask, lam * mult, lam)

        counts = rng.poisson(lam)
        for d, c in zip(dates, counts):
            rows.append((country, d, int(c)))

    return pd.DataFrame(rows, columns=["country", "event_date", "n_events"])


def _expand_to_event_rows(daily: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Transforme les comptes journaliers en lignes événement par événement,
    au format ACLED-like (1 ligne = 1 événement).
    """
    records = []
    for _, row in daily.iterrows():
        country = row["country"]
        date = row["event_date"]
        n = row["n_events"]
        if n == 0:
            continue
        lat0, lon0 = COUNTRIES[country]
        for _ in range(n):
            etype = rng.choice(EVENT_TYPES, p=EVENT_PROBS)

            # Fatalités : queue lourde, dépend du type
            if etype == "Battles":
                fatalities = int(rng.negative_binomial(1, 0.25))
            elif etype == "Violence against civilians":
                fatalities = int(rng.negative_binomial(1, 0.4))
            elif etype == "Explosions/Remote violence":
                fatalities = int(rng.negative_binomial(1, 0.3))
            else:
                fatalities = int(rng.negative_binomial(1, 0.85))

            # Coordonnées : autour de la capitale + dispersion
            lat = lat0 + rng.normal(0, 1.2)
            lon = lon0 + rng.normal(0, 1.2)

            records.append({
                "event_date": date,
                "year": date.year,
                "country": country,
                "event_type": etype,
                "fatalities": fatalities,
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
            })

    df = pd.DataFrame.from_records(records)
    # event_id_cnty : identifiant unique à la ACLED
    df.insert(0, "event_id_cnty", [f"SYN{i:08d}" for i in range(len(df))])
    return df


def generate(
    start_date: str = "2023-01-01",
    end_date: str = "2024-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    """Génère le dataset complet."""
    rng = np.random.default_rng(seed)
    daily = _build_daily_event_counts(
        pd.Timestamp(start_date), pd.Timestamp(end_date), rng
    )
    df = _expand_to_event_rows(daily, rng)
    df = df.sort_values("event_date").reset_index(drop=True)
    return df


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "data" / "sample_acled.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(out, index=False)
    print(f"Dataset généré : {len(df):,} événements")
    print(f"Période : {df['event_date'].min().date()} -> {df['event_date'].max().date()}")
    print(f"Pays    : {df['country'].nunique()}")
    print(f"Sauvegardé dans : {out}")


if __name__ == "__main__":
    main()
