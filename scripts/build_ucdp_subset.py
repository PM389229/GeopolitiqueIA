"""
Construit un subset compressé de UCDP, à committer dans le repo.

===========================================================================
POURQUOI
===========================================================================

Le CSV UCDP global fait ~240 MB et dépasse la limite de 100 MB par fichier
de GitHub. On ne peut donc pas le pusher tel quel. Mais on peut committer
un subset filtré et compressé :

    - Filtre temporel : 2014 → 2024 (couvre toutes les escalades modernes
      intéressantes pour la démo : Ukraine 2014 Ilovaisk, Ukraine 2022
      invasion, Israël 2023, Soudan 2023, Syrie, Mali, Burkina Faso, etc.)
    - Compression gzip : un CSV compresse ~10x en .gz
    - Résultat : ~10-15 MB, commitable sans souci sur GitHub.

Le data_loader pickera ce subset automatiquement si data/ucdp.csv n'est
pas présent. Donc :
    - En local avec UCDP complet → data_loader utilise ucdp.csv (385k évts)
    - En cloud (Streamlit Cloud) → data_loader utilise ucdp_recent.csv.gz
      (~150k évts, 2014-2024)

===========================================================================
USAGE
===========================================================================

    python scripts/build_ucdp_subset.py

Le fichier de sortie sera dans data/ucdp_recent.csv.gz.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT_ROOT / "data" / "ucdp.csv"
OUTPUT = PROJECT_ROOT / "data" / "ucdp_recent.csv.gz"

YEAR_MIN = 2014  # Couvre Ukraine 2014, Syrie civile, Ukraine 2022, Gaza, etc.


def main() -> None:
    if not SOURCE.exists():
        print(f"[!] {SOURCE} introuvable.")
        print("    Télécharge d'abord UCDP GED depuis https://ucdp.uu.se/downloads/")
        print("    et place le fichier dans data/ucdp.csv, puis relance ce script.")
        sys.exit(1)

    print(f"[1/3] Lecture de {SOURCE.name}…")
    df = pd.read_csv(SOURCE)
    print(f"      {len(df):,} événements au total")

    print(f"\n[2/3] Filtrage à year >= {YEAR_MIN}…")
    df_recent = df[df["year"] >= YEAR_MIN].copy()
    print(f"      {len(df_recent):,} événements gardés ({len(df_recent)/len(df):.1%} du total)")

    print(f"\n[3/3] Écriture compressée vers {OUTPUT.name}…")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df_recent.to_csv(OUTPUT, index=False, compression="gzip")

    size_mb = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"      Fichier créé : {OUTPUT} ({size_mb:.1f} MB compressé)")

    if size_mb > 95:
        print(
            f"\n[!] Attention : {size_mb:.1f} MB approche la limite GitHub "
            f"de 100 MB par fichier. Considère un filtre plus restrictif "
            f"(year >= 2018, ou top N pays uniquement)."
        )


if __name__ == "__main__":
    main()
