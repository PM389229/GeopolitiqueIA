# Geopolitical Anomaly Detector

> **En une phrase** : un programme qui surveille les événements de conflit dans plusieurs pays et **alerte automatiquement quand quelque chose d'anormal se passe** — par exemple, quand un pays passe brutalement de 10 à 50 événements violents par jour.

![Timeline Sudan](reports/figures/timeline_sudan.png)

*Exemple : le programme détecte automatiquement l'escalade au Soudan en avril 2023 (les points rouges sont les jours marqués comme anormaux).*

---

## Sommaire

- [À quoi ça sert ?](#à-quoi-ça-sert-)
- [Glossaire express](#glossaire-express)
- [Comment ça marche, en clair](#comment-ça-marche-en-clair)
- [Installation](#installation)
- [Lancer le projet](#lancer-le-projet)
- [Les données : sample synthétique vs ACLED réel](#les-données--sample-synthétique-vs-acled-réel)
- [Structure du projet](#structure-du-projet)
- [Stack technique](#stack-technique)
- [Personnalisation des paramètres](#personnalisation-des-paramètres)
- [Pistes d'amélioration](#pistes-damélioration)
- [Licence](#licence)

---

## À quoi ça sert ?

Imagine un opérateur dans une centrale industrielle : il regarde des écrans avec des courbes de capteurs (température, pression, vibration...) et son rôle est de **réagir vite quand une courbe sort de sa zone normale**. C'est de la *détection d'anomalies*.

Ce projet applique exactement la même logique, mais sur des données **géopolitiques** : au lieu de capteurs physiques, on observe des séries temporelles d'événements de conflit (combats, manifestations, attaques) par pays. Le programme apprend ce qui est "normal" pour chaque pays, puis lève une alerte quand l'activité devient anormalement élevée.

Pourquoi c'est intéressant ? Parce que **les techniques sont les mêmes** dans les deux cas : c'est ce qu'on appelle de la *maintenance prédictive* en industrie, et de l'*early warning* en relations internationales. Le code, lui, ne fait pas la différence.

### Ce que le programme te donne

1. **Un dashboard interactif** (Streamlit) où tu peux choisir un pays, une période, des paramètres de détection, et voir en temps réel quels jours sont marqués comme anormaux.
2. **Une carte mondiale** des événements, colorée selon leur gravité.
3. **Une liste d'épisodes** : quand plusieurs jours anormaux se suivent, ils sont regroupés en un seul "épisode" (par exemple, une offensive militaire qui dure 3 semaines = 1 épisode).
4. **Des graphiques exportables** au format image, prêts à mettre dans un rapport.

---

## Glossaire express

Termes utilisés dans le projet, expliqués simplement :

| Terme | Explication |
|-------|-------------|
| **ACLED** | *Armed Conflict Location & Event Data*. Un projet de recherche international qui catalogue tous les événements de conflit dans le monde (combats, attentats, manifestations, etc.) avec leur date, lieu, et nombre de victimes. C'est la base de données de référence pour ce type d'analyse. |
| **Série temporelle** | Une suite de mesures dans le temps. Exemple : "le nombre d'événements par jour au Soudan, sur 2 ans". |
| **Anomalie** | Un point qui s'écarte fortement du comportement habituel. Concrètement : un jour avec beaucoup plus (ou beaucoup moins) d'événements que d'habitude. |
| **Épisode anormal** | Plusieurs jours anormaux qui se suivent sans interruption. On les regroupe pour donner une vue plus lisible : au lieu de "10 jours anormaux entre le 15 et le 25 avril", on parle d'**un épisode** du 15 au 25 avril. C'est ce que voit un opérateur dans un dashboard de monitoring : pas une liste de points isolés mais des "incidents" cohérents. |
| **Z-score** | Une mesure statistique qui dit "à combien d'écarts-types on est de la moyenne". Si Z = 3, ça veut dire qu'on est très loin de la normale (statistiquement, ça arrive moins de 1 fois sur 100). |
| **Isolation Forest** | Un algorithme de machine learning qui détecte les anomalies en cherchant les points "faciles à isoler du reste". Utilisé partout en industrie pour la détection de pannes ou de fraude. |
| **Apprentissage non-supervisé** | Le modèle apprend à partir des données **sans qu'on lui dise à l'avance** ce qui est normal ou anormal. Il fait ce constat tout seul. C'est utile parce qu'on n'a pas toujours d'historique étiqueté. |
| **Streamlit** | Un outil Python qui transforme un script en site web interactif en quelques lignes. Pratique pour créer des dashboards. |
| **Dashboard** | Une interface visuelle qui rassemble plusieurs graphiques et indicateurs sur une même page. |

---

## Comment ça marche, en clair

Le programme suit 4 étapes, à chaque fois qu'on le lance :

### Étape 1 — On charge et on agrège les données

On prend les événements bruts (chaque ligne = 1 événement avec sa date, son pays, son type, etc.) et on les **agrège par jour et par pays**. Ça donne une série temporelle simple : "combien d'événements par jour, dans chaque pays". C'est le format qu'aime l'algorithme.

### Étape 2 — On applique deux détecteurs en parallèle

**Détecteur A — le Z-score glissant** (statistique classique).
Pour chaque jour, on regarde les **30 jours précédents**, on calcule la moyenne et l'écart-type, et on demande "le jour d'aujourd'hui est-il loin de cette normale ?". Si oui (Z > 2.5), on marque ce jour comme anormal. C'est simple, lisible, robuste.

**Détecteur B — l'Isolation Forest** (machine learning).
On construit pour chaque jour un petit "profil" composé de plusieurs nombres : la valeur du jour, la moyenne mobile sur 7 jours, sur 30 jours, la variation par rapport à la veille, etc. Puis un Isolation Forest est entraîné pour repérer les profils qui sortent du lot. C'est plus subtil que le Z-score parce que ça regarde **plusieurs dimensions à la fois**.

### Étape 3 — On combine les deux

Un jour est considéré comme anormal si **au moins une des deux méthodes** lève le drapeau. Cette logique de "consensus mou" donne un bon équilibre : on rate moins d'événements importants, sans pour autant crier au loup à chaque petit pic.

### Étape 4 — On regroupe en épisodes

Au lieu d'afficher une liste brute de jours anormaux ("3 mai, 4 mai, 5 mai, 8 mai..."), on regroupe les **jours consécutifs** en un seul épisode ("du 3 au 5 mai" + "le 8 mai"). C'est plus lisible, et ça correspond mieux à la réalité : une crise géopolitique, c'est rarement un seul jour, c'est une **séquence**.

---

## Installation

### Pré-requis
- **Python 3.10 ou plus récent**. Vérifier avec : `python --version`
- **pip** (installé avec Python par défaut)
- (Recommandé) un environnement virtuel pour ne pas polluer ton Python global

### Étapes

```bash
# 1. Cloner le projet
git clone https://github.com/PM389229/GeopolitiqueIA.git
cd GeopolitiqueIA

# 2. Créer et activer un environnement virtuel
python -m venv .venv
```

Puis activer le venv selon ton système :

```bash
# macOS / Linux
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate
```

```cmd
:: Windows cmd
.venv\Scripts\activate.bat
```

Enfin, installer les dépendances :

```bash
pip install -r requirements.txt
```

> **Note Windows / PowerShell** : si l'activation est refusée avec un message du type *"execution of scripts is disabled on this system"*, lancer une fois (en admin) :
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```

---

## Lancer le projet

Deux modes au choix :

### Mode 1 — Démo en ligne de commande (le plus rapide)

```bash
python demo.py
```

Le programme charge les données, lance les deux détecteurs, affiche les épisodes anormaux dans la console et sauvegarde les graphiques dans `reports/figures/`. C'est utile pour vérifier que tout marche, ou pour générer des images à coller dans un rapport.

### Mode 2 — Dashboard interactif (le plus parlant)

```bash
streamlit run app.py
```

Streamlit ouvre automatiquement http://localhost:8501 dans ton navigateur. Tu peux :
- Choisir la **méthode de détection** (Z-score, Isolation Forest, ou combinaison) dans la sidebar gauche.
- Régler les **seuils** avec des sliders pour voir leur impact en temps réel.
- Filtrer par **pays**.
- Explorer une **carte mondiale** des événements.
- Consulter la **liste des épisodes anormaux** sous forme de tableau.

Pour arrêter le dashboard : `Ctrl + C` dans le terminal.

---

## Les données : sample synthétique vs ACLED réel

### Par défaut : un sample synthétique de 77 000 événements

Le projet **fonctionne immédiatement après installation**, sans avoir à télécharger quoi que ce soit. Un script (`src/generate_sample_data.py`) génère un dataset synthétique de ~77 000 événements répartis sur **12 pays** et **2 ans** (2023-2024). Il imite le format ACLED réel et **inclut volontairement des anomalies injectées** (des "fausses crises" connues) pour que l'algorithme ait quelque chose à détecter.

C'est utile pour :
- Tester le projet sans inscription
- Comprendre comment il fonctionne avec des cas connus
- Faire une démo à un recruteur ou un prof sans dépendre d'une API externe

### Pour aller plus loin : utiliser de vraies données ACLED

ACLED (Armed Conflict Location & Event Data Project) est un projet de recherche universitaire qui catalogue les événements de conflit dans le monde entier. Leur base est utilisée par des chercheurs, des ONG, des journalistes, et des institutions internationales (ONU, Banque Mondiale...).

#### Comment obtenir l'accès aux données ACLED

L'accès aux données ACLED est **gratuit pour un usage non commercial** (recherche, étude, journalisme, ONG, projets personnels), mais nécessite une inscription. Voici la procédure :

1. Aller sur [acleddata.com/data-export-tool/](https://acleddata.com/data-export-tool/).
2. Créer un compte gratuit. Le formulaire demande :
   - Ton nom et email
   - Une **affiliation** : tu peux mettre `Étudiant`, `Particulier` ou le nom de ton école (peu importe, ils sont permissifs pour un usage perso/académique)
   - Le **but de ton utilisation** : tu peux écrire quelque chose comme *"Personal data science project on conflict event time series"*
3. Une fois validé (souvent quelques heures à 1 jour), tu peux télécharger des exports CSV en filtrant par région, pays, période.
4. Renomme le fichier téléchargé en **`acled.csv`** et place-le dans le dossier `data/` du projet.

Le `data_loader.py` détecte automatiquement la présence du fichier et l'utilise en priorité sur le sample synthétique. **Aucune autre modification du code n'est nécessaire**.

#### Format de fichier attendu

Les colonnes minimales que le projet attend (toutes présentes dans un export ACLED standard) :
- `event_id_cnty` : identifiant unique de l'événement
- `event_date` : date de l'événement
- `country` : pays
- `event_type` : type d'événement (combat, manifestation, etc.)
- `fatalities` : nombre de victimes
- `latitude`, `longitude` : géolocalisation

---

## Structure du projet

```
GeopolitiqueIA/
├── README.md                       # ce fichier
├── requirements.txt                # liste des librairies Python à installer
├── .gitignore                      # fichiers à exclure de git
├── app.py                          # le dashboard Streamlit
├── demo.py                         # pipeline complet en ligne de commande
├── data/
│   └── sample_acled.csv            # le dataset synthétique (généré au besoin)
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # chargement des données + agrégations
│   ├── generate_sample_data.py     # génère le sample synthétique
│   ├── anomaly_detection.py        # les algos Z-score + Isolation Forest
│   └── visualization.py            # les fonctions graphiques (mpl + seaborn + plotly)
└── reports/
    └── figures/                    # graphiques exportés au format PNG
```

Chaque fichier `.py` est commenté pour expliquer ce qu'il fait — un dev peut l'ouvrir et comprendre en moins d'une minute.

---

## Stack technique

| Catégorie | Outil | Pourquoi celui-là |
|-----------|-------|-------------------|
| Langage | **Python 3.10+** | Standard de l'industrie pour la data science |
| Manipulation de données | **pandas, numpy** | Indispensables pour les séries temporelles |
| Machine learning | **scikit-learn** | Pour l'Isolation Forest |
| Visualisations statiques | **matplotlib, seaborn** | Graphiques propres pour rapports / impressions |
| Visualisations interactives | **plotly** | Cartes et timelines avec zoom et hover |
| Interface web | **Streamlit** | Transforme un script Python en dashboard en 50 lignes |

---

## Personnalisation des paramètres

Tous les paramètres importants sont accessibles dans la sidebar du dashboard, mais tu peux aussi les changer en code :

```python
from src.data_loader import load_events, aggregate_daily
from src.anomaly_detection import detect_all

df = load_events()
daily = aggregate_daily(df)

detected = detect_all(
    daily,
    z_window=30,        # taille de la fenêtre du Z-score (en jours)
    z_threshold=2.5,    # à partir de quel Z-score on flague (plus haut = moins d'alertes)
    contamination=0.03, # proportion attendue d'anomalies (Isolation Forest)
)
```

**Comment régler ces paramètres ?**
- `z_threshold = 2.0` : très sensible (beaucoup d'alertes, certaines fausses).
- `z_threshold = 2.5` : équilibre par défaut.
- `z_threshold = 3.5` : très restrictif (seulement les pics extrêmes).

`contamination` suit la même logique : 0.01 = très restrictif, 0.05 = plus large.

---

## Pistes d'amélioration

Idées pour aller plus loin (et qui peuvent faire l'objet d'extensions futures) :
- **NLP** sur les descriptions textuelles ACLED : analyse de sentiment, embeddings d'événements pour clustering thématique.
- **Réseau de neurones (autoencoder)** pour comparer avec un modèle deep learning.
- **Forecasting** des séries (Prophet, LSTM) pour prédire l'activité à 7 jours.
- **Clustering** de pays par profil d'activité similaire (k-means, DBSCAN).
- **Intégration temps réel** : auto-refresh des données via l'API ACLED.

---

## Licence

MIT — utilisation libre, y compris commerciale, à condition de mentionner l'auteur.

---

*Projet portfolio — détection d'anomalies sur séries temporelles géopolitiques.*
