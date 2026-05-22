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
import plotly.graph_objects as go
import plotly.express as px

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
    plot_forecast,
    plot_backtest,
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


@st.cache_data(show_spinner="Entraînement Prophet…")
def _forecast(daily: pd.DataFrame, country: str, horizon_days: int):
    """Cache du forecast Prophet par (pays, horizon). Prophet est lent
    (~5-15 sec par pays) donc on cache agressivement."""
    from src.forecasting import forecast_country, assess_escalation_risk
    fc = forecast_country(daily, country, horizon_days=horizon_days)
    risk = assess_escalation_risk(daily, fc, country)
    return fc, risk


@st.cache_data(show_spinner="Backtest Prophet (peut prendre 10 sec)…")
def _backtest(daily: pd.DataFrame, country: str, test_days: int):
    """Cache du backtest Prophet par (pays, test_days)."""
    from src.forecasting import backtest_country
    return backtest_country(daily, country, test_days=test_days)


@st.cache_data(show_spinner="Calcul des scores de risque…")
def _risk_scores(detected: pd.DataFrame) -> pd.DataFrame:
    from src.risk_scoring import compute_risk_scores
    return compute_risk_scores(detected)


@st.cache_data(show_spinner="Analyse de contagion géographique (peut prendre 20 sec)…")
def _spillover(daily: pd.DataFrame):
    from src.spillover import analyze_spillover
    return analyze_spillover(daily)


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
        "Sources de données supportées, par ordre de priorité :\n"
        "1. `data/ucdp.csv` — UCDP GED (gratuit, sans inscription)\n"
        "2. `data/acled.csv` — ACLED (email académique requis)\n"
        "3. `data/sample_acled.csv` — sample synthétique (fallback)"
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

tab_overview, tab_country, tab_forecast, tab_map, tab_episodes, tab_risk, tab_spillover = st.tabs(
    ["📊 Vue d'ensemble", "🔎 Focus pays", "🔮 Prévision",
     "🗺️ Carte", "🚨 Épisodes", "🌡️ Risque actuel", "🌍 Contagion"]
)

# ---- Tab 1 : vue d'ensemble ---------------------------------------------- #
with tab_overview:
    # --- Preuve de fonctionnement : événements réels détectés automatiquement ---
    st.subheader("✅ Validation sur événements réels")
    st.markdown(
        "Lancé sur les données UCDP (213 000+ événements, 95 pays, 2014-2024), "
        "le modèle a identifié **automatiquement** les escalades les plus marquantes "
        "— sans qu'on lui ait jamais dit ce qui s'était passé :"
    )
    validation_data = {
        "Pays": ["🇺🇦 Ukraine", "🇮🇱 Israël", "🇸🇩 Soudan"],
        "Date détectée": ["23-24 février 2022", "7 octobre 2023", "15 avril 2023"],
        "Z-score": ["4.58", "5.29", "5.20"],
        "Événement réel": ["Invasion russe", "Attaque du Hamas", "Début de la guerre civile"],
    }
    st.dataframe(
        pd.DataFrame(validation_data),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "💡 Même logique qu'un capteur industriel qui apprend le comportement normal "
        "d'une machine et alerte avant la panne — appliqué ici à des séries temporelles géopolitiques."
    )

    st.markdown("---")
    st.subheader("Activité par pays")
    st.plotly_chart(plot_top_countries_bar(df), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Types d'événements")
        st.pyplot(plot_event_type_distribution(df), use_container_width=True)
    with col_b:
        with st.expander("🗓️ Voir la heatmap pays × mois", expanded=False):
            st.pyplot(plot_country_month_heatmap(df), use_container_width=True)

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

# ---- Tab 3 : forecast ----------------------------------------------------- #
with tab_forecast:
    st.subheader("Prévision d'activité — Prophet")
    st.markdown(
        "Modèle Prophet entraîné sur l'historique récent du pays. On prédit "
        "le nombre d'événements par jour à venir, avec une **bande de "
        "confiance** à 80 %. Un niveau de risque d'escalade est calculé en "
        "comparant le pic prévu à la baseline récente."
    )

    data_end = df["event_date"].max().date()
    st.info(
        f"**Note importante** : la base UCDP s'arrête au **{data_end}**. "
        f"La 'prévision' projette donc l'activité **à partir de cette date**, "
        f"pas à partir d'aujourd'hui. Pour un usage opérationnel, le projet "
        f"devrait être branché sur un flux de données continu (API ACLED "
        f"hebdomadaire, ou re-téléchargement annuel d'UCDP)."
    )

    col_fc1, col_fc2 = st.columns([3, 1])
    with col_fc1:
        countries_fc = sorted(daily["country"].unique())
        fc_country = st.selectbox(
            "Pays à prévoir",
            countries_fc,
            index=countries_fc.index("Ukraine") if "Ukraine" in countries_fc else 0,
            key="fc_country",
        )
    with col_fc2:
        horizon = st.slider(
            "Horizon (jours)", min_value=14, max_value=90, value=30, step=7,
        )

    try:
        fc, risk = _forecast(daily, fc_country, horizon)
    except Exception as exc:
        st.error(
            f"Impossible d'entraîner Prophet pour {fc_country} : {exc}. "
            "Astuce : Prophet a besoin d'au moins quelques mois de données "
            "non nulles. Essaie un pays plus actif."
        )
    else:
        st.plotly_chart(plot_forecast(daily, fc, fc_country),
                        use_container_width=True)

        st.caption(
            "⚠️ **Lecture du graphique** : Prophet extrapole la tendance récente des données. "
            "Si l'activité baissait en fin de période, il prédit qu'elle continue à baisser — "
            "il ne prédit pas la fin d'un conflit, il modélise la dynamique statistique observée. "
            "Pour des conflits en cours, privilégier le backtest ci-dessous qui mesure "
            "la précision réelle du modèle sur des données qu'il n'a jamais vues."
        )

        # Indicateur de risque visuel
        color = {"low": "🟢", "medium": "🟠", "high": "🔴"}[risk.level]
        st.markdown(
            f"### {color} Niveau de risque d'escalade : **{risk.level.upper()}**"
        )
        st.caption(risk.reasoning)

    # --- Validation du modèle par backtest --------------------------------
    with st.expander(
        "🔬 Valider le modèle sur des données connues (backtest)",
        expanded=False,
    ):
        st.markdown(
            "On entraîne Prophet uniquement sur les données **avant** une date "
            "de coupure, puis on compare sa prévision aux vraies valeurs "
            "**après** cette coupure (que le modèle n'a jamais vues). C'est la "
            "méthode standard pour évaluer un modèle de forecasting : on "
            "simule une prédiction du futur sur du *futur déjà connu*."
        )
        bt_days = st.slider(
            "Période de test (jours)",
            min_value=30, max_value=180, value=60, step=10,
            help="Plus c'est long, plus la prévision est difficile.",
        )

        try:
            bt = _backtest(daily, fc_country, bt_days)
        except Exception as exc:
            st.warning(f"Backtest impossible pour {fc_country} : {exc}")
        else:
            st.plotly_chart(
                plot_backtest(daily, bt.compared, fc_country, bt.train_end),
                use_container_width=True,
            )

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("RMSE", f"{bt.rmse:.2f}",
                        help="Erreur quadratique moyenne (en évts/jour)")
            col2.metric("MAE", f"{bt.mae:.2f}",
                        help="Erreur absolue moyenne (en évts/jour)")
            mape_txt = "N/A" if pd.isna(bt.mape) else f"{bt.mape:.1f} %"
            col3.metric("MAPE", mape_txt,
                        help="Erreur relative moyenne (NaN si baseline ≈ 0)")
            target = int(bt.interval_width * 100)
            col4.metric(
                f"Couverture IC{target}",
                f"{bt.coverage*100:.1f} %",
                help=f"Fraction des vraies valeurs tombant dans l'IC nominal "
                     f"de {target}%. Idéalement proche de {target}%.",
            )

            st.caption(
                "**Lecture** : un MAE faible et une couverture proche de la "
                "largeur nominale de l'IC indiquent un modèle bien calibré. "
                "Un MAE élevé sur les pays en escalade brutale (Ukraine 2022) "
                "est attendu — Prophet ne modélise pas les ruptures causales."
            )

# ---- Tab 4 : carte -------------------------------------------------------- #
with tab_map:
    st.subheader("Géolocalisation des événements")
    color_by = st.radio(
        "Coloration",
        ["fatalities", "year"],
        horizontal=True,
    )
    st.plotly_chart(plot_world_map(df, color_by=color_by), use_container_width=True)

# ---- Tab 5 : épisodes ----------------------------------------------------- #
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
        summary = summary.sort_values("max_zscore", ascending=False).reset_index(drop=True)
        st.dataframe(
            summary.style.format({
                "max_zscore": "{:.2f}",
                "peak_events": "{:,}",
                "total_events": "{:,}",
            }),
            use_container_width=True,
            hide_index=True,
        )

# ---- Tab 6 : risque actuel ----------------------------------------------- #
with tab_risk:
    st.subheader("🌡️ Tableau de bord du risque par pays")
    st.markdown(
        "Score composite (0-100) calculé à partir des **30 derniers jours** du dataset "
        "(référence : fin du dataset UCDP, 2024-12-31). Trois composantes pondérées : "
        "fréquence d'anomalies récentes, pic de z-score, tendance d'activité."
    )

    risk_df = _risk_scores(detected)

    # KPIs rapides
    n_high   = int((risk_df["Risque"] == "high").sum())
    n_medium = int((risk_df["Risque"] == "medium").sum())
    n_low    = int((risk_df["Risque"] == "low").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 Risque élevé",  n_high)
    c2.metric("🟠 Risque modéré", n_medium)
    c3.metric("🟢 Risque faible", n_low)

    st.markdown("---")

    # Bar chart horizontal, coloré par niveau de risque
    color_map = {"high": "#e74c3c", "medium": "#e67e22", "low": "#27ae60"}
    risk_display = risk_df.head(30)  # top 30 pour la lisibilité

    fig_risk = go.Figure(go.Bar(
        x=risk_display["Score"],
        y=risk_display["Pays"],
        orientation="h",
        marker_color=[color_map[lvl] for lvl in risk_display["Risque"]],
        text=risk_display["Score"].apply(lambda s: f"{s:.0f}"),
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Score : %{x:.1f}<br>"
            "<extra></extra>"
        ),
    ))
    fig_risk.update_layout(
        title="Top 30 pays — Score de risque (fin de dataset)",
        xaxis=dict(title="Score (0-100)", range=[0, 110]),
        yaxis=dict(autorange="reversed"),
        height=700,
        margin=dict(l=200),
    )
    st.plotly_chart(fig_risk, use_container_width=True)

    # Table détaillée (tous les pays)
    with st.expander("📋 Voir le tableau complet (tous les pays)", expanded=False):
        emoji_map = {"high": "🔴", "medium": "🟠", "low": "🟢"}
        risk_table = risk_df.copy()
        risk_table["Risque"] = risk_table["Risque"].map(emoji_map)
        st.dataframe(
            risk_table.style.format({
                "Score":              "{:.1f}",
                "Anomalies 30j (%)":  "{:.1f} %",
                "Z-score max 14j":    "{:.2f}",
                "Tendance 30j (%)":   "{:+.1f} %",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "⚠️ Ce score mesure l'intensité récente relative à la baseline historique du pays — "
        "il ne prédit pas directement un futur conflit. Un pays déjà très actif (Syrie, Ukraine) "
        "peut avoir un score modéré si son activité est stable, tandis qu'un pays calme "
        "qui s'emballe soudainement atteindra un score élevé."
    )

# ---- Tab 7 : contagion géographique --------------------------------------- #
with tab_spillover:
    st.subheader("🌍 Contagion géographique")
    st.markdown(
        "**Question** : quand un conflit s'intensifie dans un pays, "
        "est-ce que ça se propage aux pays voisins dans les semaines suivantes ?\n\n"
        "**Méthode** : corrélation croisée décalée. Pour chaque paire de pays voisins "
        "(A, B), on mesure si la série temporelle de A 'prédit' celle de B avec un "
        "certain délai. Un pic de corrélation à lag > 0 est un signal de contagion."
    )

    spillover_df, spillover_details = _spillover(daily)

    if spillover_df.empty:
        st.warning("Aucune paire de voisins trouvée dans le dataset.")
    else:
        # Mise en avant des paires avec signal de contagion
        contagion_pairs = spillover_df[spillover_df["Signal contagion ✓"] == True]
        st.success(
            f"**{len(contagion_pairs)} paires** sur {len(spillover_df)} montrent un signal "
            f"de contagion détectable (la corrélation décalée dépasse la corrélation "
            f"simultanée d'au moins 5 points)."
        )

        # Bar chart groupé : corrélation lag 0 vs corrélation max, par paire
        pair_labels = spillover_df.apply(
            lambda r: f"{r['Source']} → {r['Cible']}", axis=1
        ).tolist()
        bar_colors = [
            "#e74c3c" if sig else "#3498db"
            for sig in spillover_df["Signal contagion ✓"]
        ]

        fig_bars = go.Figure()
        fig_bars.add_trace(go.Bar(
            name="Corrélation simultanée (lag 0)",
            x=spillover_df["Corrélation simultanée"],
            y=pair_labels,
            orientation="h",
            marker_color="#bdc3c7",
            hovertemplate="<b>%{y}</b><br>Corrélation lag 0 : %{x:.3f}<extra></extra>",
        ))
        fig_bars.add_trace(go.Bar(
            name="Corrélation max (meilleur lag)",
            x=spillover_df["Corrélation max"],
            y=pair_labels,
            orientation="h",
            marker_color=bar_colors,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Corrélation max : %{x:.3f}<br>"
                "Lag optimal : " +
                spillover_df["Lag optimal (jours)"].astype(str) + " jours" +
                "<extra></extra>"
            ),
        ))
        fig_bars.update_layout(
            barmode="group",
            title="Corrélation simultanée vs corrélation max décalée — par paire de voisins",
            xaxis_title="Corrélation de Pearson",
            yaxis=dict(autorange="reversed"),
            height=max(400, len(spillover_df) * 35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=220),
        )
        st.plotly_chart(fig_bars, use_container_width=True)
        st.caption(
            "Quand la barre **colorée** (corrélation max) dépasse la barre **grise** "
            "(corrélation à lag 0), c'est le signal que A 'précède' B — effet de contagion. "
            "🔴 = signal détecté, 🔵 = corrélation simultanée dominante."
        )

        st.markdown("---")

        # Détail par paire : courbe de corrélation vs lag
        st.subheader("Détail par paire")
        available_pairs = [f"{a} → {b}" for (a, b) in spillover_details.keys()]
        selected_pair_str = st.selectbox("Sélectionner une paire", available_pairs)
        idx = available_pairs.index(selected_pair_str)
        pair_key = list(spillover_details.keys())[idx]
        corrs = spillover_details[pair_key]
        best_lag = int(pd.Series(corrs).idxmax())

        fig_lag = go.Figure()
        fig_lag.add_trace(go.Scatter(
            x=list(range(len(corrs))),
            y=corrs,
            mode="lines",
            name="Corrélation",
            line=dict(color="#3498db", width=2),
        ))
        fig_lag.add_vline(
            x=best_lag, line_dash="dash", line_color="#e74c3c",
            annotation_text=f"Lag optimal : {best_lag}j",
            annotation_position="top right",
        )
        fig_lag.add_hline(y=0, line_color="gray", line_width=1)
        fig_lag.update_layout(
            title=f"Corrélation décalée : {pair_key[0]} → {pair_key[1]}",
            xaxis_title="Décalage (jours) — A précède B",
            yaxis_title="Corrélation de Pearson",
            height=400,
        )
        st.plotly_chart(fig_lag, use_container_width=True)

        row = spillover_df[
            (spillover_df["Source"] == pair_key[0]) &
            (spillover_df["Cible"]  == pair_key[1])
        ].iloc[0]
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Corrélation à lag 0",   f"{row['Corrélation simultanée']:.3f}")
        col_b.metric("Corrélation max",        f"{row['Corrélation max']:.3f}")
        col_c.metric("Lag optimal",            f"{row['Lag optimal (jours)']} jours")

        st.markdown("---")

        # Tableau récapitulatif
        with st.expander("📋 Tableau complet des paires analysées", expanded=False):
            st.dataframe(spillover_df, use_container_width=True, hide_index=True)

    st.caption(
        "⚠️ Corrélation ≠ causalité. Un facteur régional commun (instabilité politique, "
        "crise économique, acteur tiers) peut créer une corrélation sans contagion directe. "
        "Pour tester la causalité, on utiliserait un test de causalité de Granger ou un "
        "modèle de Hawkes — pistes d'amélioration documentées dans le README."
    )


st.markdown("---")
st.caption("Projet portfolio — Détection d'anomalies sur séries temporelles géopolitiques.")
