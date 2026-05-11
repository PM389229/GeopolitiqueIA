"""
Dashboard Streamlit — Détection d'anomalies géopolitiques.

===========================================================================
VUE D'ENSEMBLE
===========================================================================

Ce fichier est l'INTERFACE UTILISATEUR du projet. C'est le seul fichier
qui parle de boutons, de sliders, de pages web. Toute la logique métier
(chargement, détection, visu) vit dans `src/` — `app.py` ne fait que
les orchestrer et les afficher.

Pourquoi cette séparation est importante :
    - Tu peux changer complètement le dashboard (passer à Dash, à Flask, à
      un script CLI…) sans toucher au reste du code.
    - Tu peux tester `src/` indépendamment, sans lancer Streamlit.
    - C'est une bonne pratique professionnelle (séparation logique métier
      / interface).

===========================================================================
LANCEMENT
===========================================================================

    streamlit run app.py

Streamlit ouvre automatiquement http://localhost:8501 dans le navigateur.

===========================================================================
COMMENT STREAMLIT FONCTIONNE (RAPPEL)
===========================================================================

Streamlit re-exécute le script Python en entier à CHAQUE interaction
utilisateur (changement de slider, clic, etc.). C'est pour ça qu'on
utilise @st.cache_data sur les fonctions coûteuses (chargement,
détection) : sans ça, on rechargerait le CSV et on ré-entraînerait le
modèle à chaque clic — c'est lent.

Avec @st.cache_data : si les arguments n'ont pas changé, Streamlit
renvoie le résultat précédent depuis un cache interne. Magique.

===========================================================================
STRUCTURE DE LA PAGE
===========================================================================

1. Header        : titre + sous-titre explicatif.
2. Sidebar       : tous les paramètres (méthode, seuils).
3. KPIs (4)      : événements totaux, pays, période, jours flagués.
4. Tabs (4)      :
       a. Vue d'ensemble   — top countries, heatmap, distribution types.
       b. Focus pays       — timeline interactive d'un pays au choix.
       c. Carte            — scatter geo monde.
       d. Épisodes         — tableau des épisodes anormaux.
5. Footer        : caption discrète.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd

from src.data_loader import load_events, aggregate_daily
from src.anomaly_detection import (
    detect_anomalies_zscore,
    detect_anomalies_isoforest,
    detect_all,
    summarize_anomalies,
)
from src.visualization import (
    plot_world_map,
    plot_interactive_timeline,
    plot_top_countries_bar,
    plot_country_month_heatmap,
    plot_event_type_distribution,
)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="Geopolitical Anomaly Detector",
    page_icon="🌍",
    layout="wide",
)


@st.cache_data(show_spinner="Chargement des événements…")
def _load() -> pd.DataFrame:
    return load_events()


@st.cache_data(show_spinner="Détection des anomalies…")
def _detect(daily: pd.DataFrame, method: str, z_threshold: float, contamination: float):
    if method == "Z-score":
        out = detect_anomalies_zscore(daily, threshold=z_threshold)
        out["is_anomaly"] = out["is_anomaly_z"]
        return out
    if method == "Isolation Forest":
        res = detect_anomalies_isoforest(daily, contamination=contamination)
        res.df["is_anomaly"] = res.df["is_anomaly_if"]
        return res.df
    # Combinaison
    return detect_all(
        daily, z_threshold=z_threshold, contamination=contamination,
    )


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #

st.title("🌍 Geopolitical Anomaly Detector")
st.markdown(
    "Détection automatique d'**escalades inhabituelles** dans l'activité "
    "événementielle des pays en conflit. La même logique qu'un détecteur de "
    "panne industrielle, appliquée à des séries temporelles géopolitiques."
)

# --------------------------------------------------------------------------- #
# Sidebar — paramètres
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.header("⚙️ Paramètres")

    method = st.selectbox(
        "Méthode de détection",
        ["Z-score", "Isolation Forest", "Combinaison (Z + IF)"],
        index=2,
        help="Z-score : statistique simple. Isolation Forest : ML non supervisé. "
             "Combinaison : alerte si l'une des deux méthodes lève un drapeau.",
    )

    z_threshold = st.slider(
        "Seuil Z-score",
        min_value=1.5, max_value=4.0, value=2.5, step=0.1,
        help="Plus haut = moins d'alertes (plus restrictif).",
    )
    contamination = st.slider(
        "Contamination (Isolation Forest)",
        min_value=0.005, max_value=0.10, value=0.03, step=0.005,
        help="Proportion attendue d'anomalies dans le dataset.",
    )

    st.markdown("---")
    st.caption(
        "Données : sample synthétique imitant le format ACLED. Pour utiliser "
        "de vraies données, déposer le CSV dans `data/acled.csv`."
    )

# --------------------------------------------------------------------------- #
# Chargement & détection
# --------------------------------------------------------------------------- #

df = _load()
daily = aggregate_daily(df)
detected = _detect(daily, method, z_threshold, contamination)

# --------------------------------------------------------------------------- #
# KPIs (haut du dashboard)
# --------------------------------------------------------------------------- #

col1, col2, col3, col4 = st.columns(4)
col1.metric("Événements totaux", f"{len(df):,}".replace(",", " "))
col2.metric("Pays surveillés", df["country"].nunique())
col3.metric("Période", f"{df['event_date'].min().date()} → {df['event_date'].max().date()}")
col4.metric("Jours marqués anormaux", int(detected["is_anomaly"].fillna(False).sum()))

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #

tab_overview, tab_country, tab_map, tab_episodes = st.tabs(
    ["📊 Vue d'ensemble", "🔎 Focus pays", "🗺️ Carte", "🚨 Épisodes"]
)

# ---- Tab 1 : vue d'ensemble ---------------------------------------------- #
with tab_overview:
    st.subheader("Activité par pays")
    st.plotly_chart(plot_top_countries_bar(df), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Heatmap pays × mois")
        st.pyplot(plot_country_month_heatmap(df), use_container_width=True)
    with col_b:
        st.subheader("Types d'événements")
        st.pyplot(plot_event_type_distribution(df), use_container_width=True)

# ---- Tab 2 : focus pays --------------------------------------------------- #
with tab_country:
    countries = sorted(detected["country"].unique())
    selected = st.selectbox("Pays", countries, index=countries.index("Ukraine") if "Ukraine" in countries else 0)
    st.plotly_chart(
        plot_interactive_timeline(detected, selected),
        use_container_width=True,
    )

    sub = detected[detected["country"] == selected]
    n_anom = int(sub["is_anomaly"].fillna(False).sum())
    if n_anom == 0:
        st.info(f"Aucune anomalie détectée pour {selected} avec ces paramètres.")
    else:
        st.success(f"**{n_anom} jours anormaux** détectés pour {selected}.")

# ---- Tab 3 : carte -------------------------------------------------------- #
with tab_map:
    st.subheader("Géolocalisation des événements")
    color_by = st.radio(
        "Coloration",
        ["fatalities", "year"],
        horizontal=True,
    )
    st.plotly_chart(plot_world_map(df, color_by=color_by), use_container_width=True)

# ---- Tab 4 : épisodes ----------------------------------------------------- #
with tab_episodes:
    st.subheader("Liste des épisodes anormaux")
    st.markdown(
        "Les jours anormaux contigus sont regroupés en *épisodes* (utile pour "
        "lire un dashboard comme un opérateur en salle de contrôle)."
    )
    summary = summarize_anomalies(detected)
    if summary.empty:
        st.info("Aucun épisode anormal avec ces paramètres.")
    else:
        st.dataframe(
            summary.style.format({
                "max_zscore": "{:.2f}",
                "peak_events": "{:,}",
                "total_events": "{:,}",
            }),
            use_container_width=True,
            hide_index=True,
        )

st.markdown("---")
st.caption("Projet portfolio — Détection d'anomalies sur séries temporelles géopolitiques.")
