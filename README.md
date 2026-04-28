# Geopolitical Anomaly Detector

Détection automatique d'**escalades inhabituelles** dans l'activité événementielle de pays en conflit, à partir de données type [ACLED](https://acleddata.com/).

L'idée : appliquer la même logique qu'un système de **détection de pannes industrielles** (apprendre le comportement normal d'un capteur, alerter quand il dévie) à des séries temporelles géopolitiques. Quand un pays passe brutalement de 10 à 50 événements/jour, c'est un signal — exactement comme un capteur qui passe de 60 °C à 95 °C.

![Timeline Sudan](reports/figures/timeline_sudan.png)

*Détection automatique de l'escalade au Soudan en avril 2023.*

---

## Sommaire

- [Stack](#stack)
- [Fonctionnalités](#fonctionnalités)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Comment ça marche](#comment-ça-marche)
- [Structure du projet](#structure-du-projet)
- [Données](#données)
- [Personnalisation](#personnalisation)
- [Pistes d'extension](#pistes-dextension)

---

## Stack

| Catégorie       | Outils |
|-----------------|--------|
| Langage         | Python 3.10+ |
| Data            | pandas, numpy |
| ML              | scikit-learn (Isolation Forest) |
| Viz statiques   | matplotlib, seaborn |
| Viz interactives| plotly |
| Dashboard       | Streamlit |

## Fonctionnalités

- Détection d'anomalies par **deux méthodes complémentaires** (Z-score glissant + Isolation Forest), avec mode "consensus".
- **Dashboard Streamlit** avec 4 onglets : vue d'ensemble, focus pays, carte mondiale, liste des épisodes anormaux.
- **Carte interactive** (plotly) géolocalisant les événements, filtrable par fatalités ou par année.
- **Heatmap** pays × mois pour voir d'un coup d'œil les périodes de tension.
- **Sample synthétique** de 77 000 événements généré automatiquement, pour que le projet tourne sans télécharger de données.
- **Compatible ACLED réel** : déposer un export CSV dans `data/acled.csv` et le projet bascule dessus automatiquement.

## Installation

### Pré-requis
- Python 3.10 ou supérieur
- pip
- (Recommandé) un environnement virtuel

### Étapes

```bash
# 1. Cloner le projet
git clone https://github.com/<votre-username>/geopolitical-anomaly-detector.git
cd geopolitical-anomaly-detector

# 2. Créer et activer un environnement virtuel
python -m venv .venv

# Sur macOS / Linux
source .venv/bin/activate

# Sur Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Sur Windows (cmd)
.venv\Scripts\activate.bat

# 3. Installer les dépendances
pip install -r requirements.txt
```

> **Note Windows** : si PowerShell refuse d'activer le venv (« execution of scripts is disabled »), lancer une fois `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` puis réessayer.

## Utilisation

Deux façons de lancer le projet :

### 1. Démo en ligne de commande (rapide)

```bash
python demo.py
```

Cela charge les données, lance la détection, affiche les épisodes anormaux dans le terminal et exporte les figures statiques dans `reports/figures/`.

### 2. Dashboard interactif

```bash
streamlit run app.py
```

Le dashboard s'ouvre sur http://localhost:8501. Tu peux y :
- Modifier les paramètres de détection (méthode, seuils) via la sidebar
- Filtrer par pays
- Explorer la carte mondiale
- Consulter la liste des épisodes anormaux détectés

## Comment ça marche

### Étape 1 — Agrégation
Les événements bruts (1 ligne = 1 événement) sont agrégés en **séries temporelles quotidiennes** par pays : pour chaque pays et chaque jour, on compte le nombre d'événements et la somme des fatalités.

### Étape 2 — Détection d'anomalies (deux méthodes en parallèle)

**A. Z-score glissant** *(statistique, simple, interprétable)*
Pour chaque jour, on compare l'activité observée à la moyenne et l'écart-type des **30 jours précédents**. Si `|Z| > 2.5`, le jour est marqué anormal. Avantage : facile à expliquer, robuste aux changements de régime sur le long terme.

**B. Isolation Forest** *(ML non-supervisé)*
On construit pour chaque pays des **features temporelles** :
- valeur courante
- moyennes mobiles 7j et 30j
- delta j-1 (vitesse de variation)
- écart à la moyenne 30j

Puis un Isolation Forest est entraîné par pays avec un taux de contamination de 3 %. Avantage : capture des patterns multivariés que le Z-score rate.

### Étape 3 — Consensus
Un jour est marqué anormal si **au moins une des deux méthodes** lève un drapeau. Cela donne un bon compromis rappel / précision.

### Étape 4 — Regroupement en épisodes
Les jours anormaux contigus sont regroupés en **épisodes** lisibles (date début, date fin, pic, total) — utile pour lire un dashboard comme un opérateur en salle de contrôle.

## Structure du projet

```
geopolitical-anomaly-detector/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                          # dashboard Streamlit
├── demo.py                         # pipeline complet en CLI
├── data/
│   └── sample_acled.csv            # dataset synthétique (généré au besoin)
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # chargement ACLED + agrégations
│   ├── generate_sample_data.py     # génération du sample synthétique
│   ├── anomaly_detection.py        # Z-score + Isolation Forest
│   └── visualization.py            # mpl + seaborn + plotly
└── reports/
    └── figures/                    # figures statiques exportées
```

## Données

### Sample synthétique

Le projet inclut un générateur de données synthétiques qui produit ~77 000 événements sur 12 pays et 2 ans, **avec des anomalies volontairement injectées** (pour avoir quelque chose à détecter). Il se génère automatiquement la première fois qu'on lance le projet.

Pour le régénérer manuellement :

```bash
python -m src.generate_sample_data
```

### Vraies données ACLED

Pour utiliser les vraies données :

1. Créer un compte gratuit sur [acleddata.com](https://acleddata.com/).
2. Télécharger un export CSV (par région ou pays, sur la période voulue).
3. Renommer le fichier en `acled.csv` et le placer dans `data/`.

Le `data_loader.py` détecte automatiquement la présence du fichier et l'utilise en priorité sur le sample synthétique. Le code attend les colonnes ACLED standard (`event_id_cnty`, `event_date`, `country`, `event_type`, `fatalities`, `latitude`, `longitude`).

## Personnalisation

Tous les paramètres de détection sont exposés dans la sidebar Streamlit, mais peuvent aussi être modifiés en code :

```python
from src.anomaly_detection import detect_all
from src.data_loader import load_events, aggregate_daily

df = load_events()
daily = aggregate_daily(df)

detected = detect_all(
    daily,
    z_window=30,        # taille de la fenêtre du z-score (jours)
    z_threshold=2.5,    # seuil au-delà duquel on flague
    contamination=0.03, # proportion attendue d'anomalies (Isolation Forest)
)
```

## Pistes d'extension

- **NLP** sur les descriptions textuelles ACLED (sentiment, embeddings d'événements).
- **Autoencoder** (Keras / PyTorch) pour comparer avec un modèle deep learning.
- **Forecasting** des séries (Prophet, LSTM) pour prédire l'activité à H+7j.
- **Clustering** de pays par profil temporel (k-means sur les patterns).
- **Déploiement** sur Streamlit Cloud pour avoir une démo publique.

## Licence

MIT — utiliser librement.

---

*Projet portfolio — détection d'anomalies sur séries temporelles géopolitiques.*
