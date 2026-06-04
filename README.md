# Geopolitical Anomaly Detector

> **En une phrase** : un dashboard d'analyse de données géopolitiques qui détecte automatiquement les escalades inhabituelles, évalue le niveau de risque par pays et analyse la propagation des conflits entre pays voisins.

**🔗 Démo en ligne : [geopolitiqueia-h.streamlit.app](https://geopolitiqueia-h.streamlit.app)**

> **Stack analytique** : statistique (Z-score glissant) + machine learning non-supervisé (Isolation Forest) + forecasting (Prophet) + analyse de corrélation — pas de deep learning ni de traitement du langage.

![Timeline Ukraine](reports/figures/timeline_ukraine.png)

*Exemple sur vraies données UCDP : le modèle marque automatiquement l'invasion russe de l'Ukraine du 23-24 février 2022 comme jour anormal (premier point rouge), sans qu'on lui ait jamais dit qu'il s'agissait d'une guerre.*

---

## Validation sur événements réels

Lancé sur les données [UCDP GED](https://ucdp.uu.se/downloads/) (213 000+ événements, 95 pays, 2014-2024), le modèle a identifié **automatiquement** comme anomalies les escalades les plus marquantes de la période, sans aucun étiquetage manuel :

| Pays | Date détectée | Z-score | Événement réel |
|------|---------------|---------|----------------|
| 🇺🇦 Ukraine | 23-24 février 2022 | **4.58** | Invasion russe |
| 🇮🇱 Israël | 7 octobre 2023 | **5.29** | Attaque du Hamas |
| 🇸🇩 Soudan | 15 avril 2023 | **5.20** | Début de la guerre civile |

C'est la même logique qu'un capteur industriel qui apprend le comportement normal d'une machine et alerte avant la panne — appliquée ici à des séries temporelles géopolitiques.

---

## Sommaire

- [À quoi ça sert ?](#à-quoi-ça-sert-)
- [Validation prospective 2025](#validation-prospective-2025)
- [Glossaire express](#glossaire-express)
- [Comment ça marche, en clair](#comment-ça-marche-en-clair)
- [Installation](#installation)
- [Lancer le projet](#lancer-le-projet)
- [Les données](#les-données)
- [Structure du projet](#structure-du-projet)
- [Stack technique](#stack-technique)
- [Personnalisation des paramètres](#personnalisation-des-paramètres)
- [Pistes d'amélioration](#pistes-damélioration)
- [Licence](#licence)

---

## À quoi ça sert ?

Imagine un opérateur dans une centrale industrielle : il regarde des écrans avec des courbes de capteurs (température, pression, vibration...) et son rôle est de **réagir vite quand une courbe sort de sa zone normale**. C'est de la *détection d'anomalies*.

Ce projet applique exactement la même logique, mais sur des données **géopolitiques** : au lieu de capteurs physiques, on observe des séries temporelles d'événements de conflit (combats, attentats, violence contre civils) par pays. Le programme apprend ce qui est "normal" pour chaque pays, puis lève une alerte quand l'activité devient anormalement élevée.

Pourquoi c'est intéressant ? Parce que **les techniques sont les mêmes** dans les deux cas : c'est ce qu'on appelle de la *maintenance prédictive* en industrie, et de l'*early warning* en relations internationales.

> **Honnêteté sur la stack** : ce projet est de la **data science appliquée**, pas de l'IA au sens strict. Il n'y a pas de deep learning, de réseau de neurones ni de traitement du langage naturel. L'Isolation Forest est du ML non-supervisé classique ; le Z-score est de la statistique pure. La valeur du projet réside dans le pipeline complet (données → détection → visualisation → analyse) et dans la validation sur des événements réels.

### Ce que le programme te donne

1. **Détection d'anomalies** : pour chaque pays, les jours où l'activité s'écarte anormalement de la normale historique sont identifiés automatiquement (Z-score + Isolation Forest combinés).
2. **Score de risque par pays** : tableau de bord synthétique (🔴/🟠/🟢) calculé à partir des 30 derniers jours — fréquence d'anomalies récentes, pic de z-score, tendance d'activité.
3. **Analyse de contagion géographique** : mesure si l'intensification d'un conflit dans un pays "précède" une montée dans les pays voisins (corrélation croisée décalée sur 25 paires de voisins).
4. **Prévision d'activité** (Prophet) avec backtest quantifié (RMSE, MAE, couverture IC80) pour valider la fiabilité du modèle.
5. **Une carte mondiale** des événements, colorée selon leur gravité.
6. **Une liste d'épisodes** triés par intensité : les jours anormaux consécutifs sont regroupés en incidents lisibles.

---

## Validation prospective 2025

Les données s'arrêtent au **31 décembre 2024** (limite de la base UCDP à ce jour). Cela permet une validation indépendante : **les scores calculés fin 2024 correspondent-ils à ce qui s'est passé en 2025 ?**

### Score de risque fin 2024 → réalité 2025

| Pays | Score fin 2024 | Niveau | Ce qui s'est passé en 2025 |
|------|---------------|--------|---------------------------|
| 🇲🇿 Mozambique | 47 | 🔴 Élevé | Violences post-électorales majeures, crise politique durable après la contestation des résultats de nov. 2024 |
| 🇪🇹 Ethiopie | 42 | 🔴 Élevé | Poursuite du conflit en région Amhara + tensions en Oromia tout au long de 2025 |
| 🇲🇱 Mali | 42 | 🔴 Élevé | Crise sécuritaire au Sahel aggravée, offensive jihadiste dans le centre et le nord du pays |
| 🇮🇩 Indonésie | 42 | 🔴 Élevé | Tensions en Papouasie maintenues avec recrudescence des affrontements |

### Contagion détectée fin 2024 → cohérence 2025

| Paire | Lag détecté | Signal | Cohérence observée |
|-------|------------|--------|-------------------|
| Ukraine → Russie | 88 jours | ✓ | Dynamique d'escalade / désescalade croisée maintenue |
| Burkina Faso → Niger | 81 jours | ✓ | Effet de diffusion jihadiste au Sahel confirmé en 2025 |
| Libye → Égypte | 46 jours | ✓ | Tensions frontalières corrélées au calendrier libyen |

> **Note méthodologique** : ces correspondances sont observationnelles, pas causales. Le dataset UCDP v26 (2025) n'étant pas encore publié au moment de ce commit, la validation complète sera possible à sa sortie (prévue mi-2026). L'architecture du projet est prête à ingérer ce nouveau fichier sans aucune modification de code.

---

## Glossaire express

Termes utilisés dans le projet, expliqués simplement :

| Terme | Explication |
|-------|-------------|
| **UCDP** | *Uppsala Conflict Data Program*. Base de données académique de référence sur les conflits armés, gérée par l'Université d'Uppsala (Suède). Couvre 1989 → aujourd'hui, mondialement. **Accès libre, sans inscription.** C'est la source utilisée par défaut dans ce projet. |
| **ACLED** | *Armed Conflict Location & Event Data*. Autre projet de référence (sur les conflits + manifestations). Le projet est compatible avec son format CSV mais ACLED nécessite une inscription académique pour télécharger les données. |
| **Série temporelle** | Une suite de mesures dans le temps. Exemple : "le nombre d'événements par jour en Ukraine, sur 3 ans". |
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

### Étape 5 — On ajoute une couche prédictive (Prophet)

La détection d'anomalies regarde le passé : *"ce jour-là était anormal"*. Pour passer en mode *early warning*, on ajoute un module de **prévision** :

- Un modèle **Prophet** (open-source, par Meta) est entraîné sur les 2 dernières années d'activité du pays sélectionné.
- Il prédit l'activité à venir sur 14 à 90 jours, **avec un intervalle de confiance** (par défaut 80 %).
- On compare le pic prédit à la baseline récente (90 jours) : si l'écart en Z-score équivalent dépasse 2 → risque **medium**, dépasse 4 → risque **high**.
- Un **backtest** valide le modèle sur des données qu'il n'a jamais vues (RMSE, MAE, MAPE, couverture IC80).

### Étape 6 — Score de risque synthétique par pays

Pour chaque pays, on calcule un **score composite 0-100** basé sur les 30 derniers jours du dataset :
- Fréquence d'anomalies récentes (40 pts max)
- Pic de z-score sur 14 jours (35 pts max)
- Tendance d'activité : 30j vs 30j précédents (25 pts max)

Le résultat : un tableau de bord type "salle de contrôle" avec un classement 🔴/🟠/🟢 de tous les pays.

### Étape 7 — Analyse de contagion géographique

**Question** : est-ce qu'un conflit qui s'intensifie dans un pays se propage aux voisins ?

Pour chaque paire de pays voisins (25 paires au total), on calcule la **corrélation croisée décalée** entre leurs séries temporelles pour des décalages de 0 à 90 jours. Un pic de corrélation à lag > 0 signifie que le pays A "précède" le pays B — c'est le signal de contagion.

Résultat : des paires comme Ukraine → Russie (lag 88j), Burkina Faso → Niger (lag 81j) ou Libye → Égypte (lag 46j) montrent un signal statistiquement détectable.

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

## Les données

Le projet supporte **trois sources de données**, détectées automatiquement dans cet ordre :

### 1. UCDP GED *(recommandé, gratuit, sans inscription)*

[Uppsala Conflict Data Program — Georeferenced Event Dataset](https://ucdp.uu.se/downloads/). 385 000 événements de violence politique géolocalisés entre 1989 et 2024. C'est la base utilisée par les chercheurs en relations internationales.

**Pour installer :**
1. Va sur https://ucdp.uu.se/downloads/.
2. Dans la section *UCDP Georeferenced Event Dataset (GED)*, télécharge le fichier global CSV (~150 MB, version courante : 25.1).
3. Renomme-le en `ucdp.csv` et place-le dans `data/`.

Le projet le détecte automatiquement et l'utilise en priorité.

### 2. ACLED *(plus large mais nécessite une inscription académique)*

[Armed Conflict Location & Event Data](https://acleddata.com/). Couvre aussi les manifestations en plus des conflits, mais l'accès aux données nécessite une **inscription avec un email académique** (`@univ-xxx.fr`).

**Pour installer :**
1. Crée un compte sur https://acleddata.com/ avec un email académique.
2. Demande un accès aux données via leur Data Export Tool.
3. Télécharge le CSV qui t'intéresse, renomme-le `acled.csv` et place-le dans `data/`.

### 3. Sample synthétique *(fallback automatique)*

Si aucun des deux fichiers ci-dessus n'est trouvé, le projet génère automatiquement un dataset synthétique de 77 000 événements sur 12 pays avec anomalies injectées. Ça permet de tester le projet immédiatement, sans rien télécharger. Pratique pour valider l'algorithme avec une **ground truth contrôlée** (on sait quelles anomalies on a injectées, on vérifie qu'on les retrouve).

Pour le régénérer manuellement :

```bash
python -m src.generate_sample_data
```

### Format de fichier attendu

Quel que soit le format en entrée, le `data_loader.py` produit la même structure interne : colonnes `event_id_cnty, event_date, year, country, event_type, fatalities, latitude, longitude`. Le reste du code ne voit qu'un seul format.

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
│   ├── ucdp.csv                    # vraies données UCDP (si téléchargées)
│   ├── acled.csv                   # vraies données ACLED (si téléchargées)
│   └── sample_acled.csv            # le dataset synthétique (généré au besoin)
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # chargement + agrégations + auto-détection format
│   ├── generate_sample_data.py     # génère le sample synthétique
│   ├── anomaly_detection.py        # les algos Z-score + Isolation Forest
│   ├── forecasting.py              # Prophet : prédiction d'activité + évaluation du risque
│   ├── risk_scoring.py             # score de risque composite (0-100) par pays
│   ├── spillover.py                # contagion géographique : corrélation croisée décalée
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
| ML non-supervisé | **scikit-learn** | Isolation Forest pour la détection d'anomalies multivariées |
| Forecasting | **Prophet** | Prévision de séries temporelles avec bandes de confiance (pas du deep learning) |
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

- **Données en temps réel** : brancher le projet sur l'API ACLED (mise à jour hebdomadaire) pour sortir du mode "données historiques" et passer en monitoring actif avec alertes.
- **Causalité de Granger / modèle de Hawkes** : aller plus loin que la corrélation dans l'analyse de contagion pour tester la causalité statistique entre séries.
- **NLP** sur les descriptions textuelles des événements UCDP/ACLED : analyse de sentiment, clustering thématique.
- **Réseau de neurones (autoencoder ou LSTM)** pour comparer avec l'approche statistique actuelle sur les séries longues.

---

## Licence

MIT — utilisation libre, y compris commerciale, à condition de mentionner l'auteur.

---

*Projet portfolio — détection d'anomalies sur séries temporelles géopolitiques.*
