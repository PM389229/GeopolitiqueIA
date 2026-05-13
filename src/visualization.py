"""
Visualisations : matplotlib + seaborn + plotly.

===========================================================================
VUE D'ENSEMBLE
===========================================================================

Ce fichier regroupe toutes les fonctions de visualisation. Volontairement
séparé du dashboard (app.py) et de la logique de détection
(anomaly_detection.py) — chaque fichier garde une seule responsabilité.

Pourquoi trois librairies ?
    Chacune brille dans un cas différent. Plutôt que d'en forcer une
    seule partout, on prend la meilleure pour chaque type de graphique :

    - matplotlib : graphiques détaillés, contrôle pixel-perfect, parfait
      pour des PNG à exporter dans un rapport ou un poster.
    - seaborn   : statistiques rapides (heatmaps, distributions). C'est
      du sucre syntaxique au-dessus de matplotlib avec un meilleur style
      par défaut.
    - plotly    : interactivité (zoom, hover, sélection). Indispensable
      pour le dashboard web : l'utilisateur peut explorer les données
      sans qu'on ait à coder chaque interaction.

===========================================================================
CONVENTION
===========================================================================

Chaque fonction renvoie l'objet figure (matplotlib Figure ou plotly
Figure). Ne JAMAIS appeler `plt.show()` à l'intérieur — c'est le code
appelant qui décide quoi faire de la figure :
    - Notebook   : `fig` en dernière ligne ou `fig.show()`
    - Script     : `fig.savefig("…")` ou `fig.write_html("…")`
    - Streamlit  : `st.pyplot(fig)` ou `st.plotly_chart(fig)`

===========================================================================
CONTENU DU FICHIER
===========================================================================

Fonctions matplotlib :
    - plot_timeline_with_anomalies(detected, country)
        Trace la série quotidienne d'un pays et surligne les jours
        flagués en rouge. Vue « monitoring » classique.

Fonctions seaborn :
    - plot_country_month_heatmap(df)
        Heatmap pays × mois (intensité = nb événements). Vue d'ensemble
        idéale pour repérer d'un coup d'œil les périodes de tension.
    - plot_event_type_distribution(df)
        Répartition des types d'événements (combats, manifs, etc.).

Fonctions plotly (interactives) :
    - plot_world_map(df, color_by)
        Carte mondiale géolocalisée. Échantillonnée à 5 000 points max
        pour rester fluide dans le navigateur.
    - plot_interactive_timeline(detected, country)
        Équivalent interactif de plot_timeline_with_anomalies, avec
        zoom et hover.
    - plot_top_countries_bar(df, top_n)
        Bar chart des pays les plus actifs, couleur = fatalités.

Détails d'implémentation :
    - sns.set_theme() au top du fichier définit le style global pour
      toutes les figures matplotlib/seaborn.
    - Les imports plotly sont LOCAUX dans chaque fonction : ça permet
      d'utiliser les fonctions matplotlib/seaborn même si plotly n'est
      pas installé.
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")


# --------------------------------------------------------------------------- #
# Matplotlib : timeline avec anomalies surlignées
# --------------------------------------------------------------------------- #

def plot_timeline_with_anomalies(
    detected: pd.DataFrame,
    country: str,
    value_col: str = "n_events",
    figsize: tuple[int, int] = (12, 4),
):
    """Trace la série temporelle d'un pays et marque les points anormaux.

    Vue 'monitoring' classique (équivalent d'un graphique de capteur industriel
    sur lequel on marque les seuils dépassés).
    """
    sub = detected[detected["country"] == country].sort_values("event_date")
    if sub.empty:
        raise ValueError(f"Aucune donnée pour {country}")

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(sub["event_date"], sub[value_col],
            color="#2c3e50", linewidth=1.2, label="Activité quotidienne")

    # Moyenne mobile pour visualiser le 'normal'
    rolling = sub[value_col].rolling(window=14, min_periods=3).mean()
    ax.plot(sub["event_date"], rolling,
            color="#3498db", linewidth=1.5, alpha=0.7,
            label="Moyenne mobile 14j")

    # Anomalies : points rouges
    flag_col = "is_anomaly" if "is_anomaly" in sub.columns else "is_anomaly_z"
    anomalies = sub[sub[flag_col].fillna(False)]
    if not anomalies.empty:
        ax.scatter(anomalies["event_date"], anomalies[value_col],
                   color="#e74c3c", s=40, zorder=3,
                   label=f"Anomalies ({len(anomalies)})")

    ax.set_title(f"Activité événementielle — {country}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Nombre d'événements / jour")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Seaborn : heatmap mensuelle pays × mois
# --------------------------------------------------------------------------- #

def plot_country_month_heatmap(
    df: pd.DataFrame,
    figsize: tuple[int, int] = (12, 6),
):
    """Heatmap pays × mois (intensité = nb événements).

    Vue d'ensemble très utilisée en monitoring : on voit immédiatement quels
    pays ont eu des pics et à quelle période.
    """
    tmp = df.copy()
    tmp["year_month"] = tmp["event_date"].dt.to_period("M").astype(str)
    pivot = (
        tmp.groupby(["country", "year_month"])
           .size()
           .unstack(fill_value=0)
           .sort_index()
    )

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        pivot,
        cmap="rocket_r",
        cbar_kws={"label": "Nombre d'événements"},
        ax=ax,
        linewidths=0.3,
        linecolor="white",
    )
    ax.set_title("Intensité événementielle par pays et par mois", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    return fig


def plot_event_type_distribution(df: pd.DataFrame, figsize=(10, 5)):
    """Distribution des types d'événements par pays (seaborn countplot)."""
    fig, ax = plt.subplots(figsize=figsize)
    order = df["event_type"].value_counts().index
    sns.countplot(
        data=df, y="event_type", order=order,
        hue="event_type", palette="rocket_r", legend=False, ax=ax,
    )
    ax.set_title("Répartition des types d'événements", fontsize=13, fontweight="bold")
    ax.set_xlabel("Nombre d'événements")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Plotly : carte interactive + timeline interactive
# --------------------------------------------------------------------------- #

def plot_world_map(
    df: pd.DataFrame,
    color_by: str = "fatalities",
    max_points: int = 5000,
):
    """Carte interactive (scatter geo) des événements.

    Pour ne pas surcharger, on échantillonne au-delà de `max_points`.
    """
    import plotly.express as px

    if len(df) > max_points:
        sample = df.sample(max_points, random_state=0)
    else:
        sample = df

    fig = px.scatter_geo(
        sample,
        lat="latitude",
        lon="longitude",
        color=color_by,
        size=(sample["fatalities"] + 1).clip(lower=3, upper=25),
        hover_data={
            "country": True,
            "event_type": True,
            "event_date": True,
            "fatalities": True,
            "latitude": False,
            "longitude": False,
        },
        # Plasma : bon contraste sur fond sombre ET clair.
        color_continuous_scale="Plasma",
        projection="natural earth",
        title=f"Géolocalisation des événements — coloration par {color_by}",
        opacity=0.7,
    )
    # Style de la projection : océans bleu nuit, terres grises foncées.
    # Lisible aussi bien en thème clair qu'en thème sombre.
    fig.update_geos(
        showcountries=True,
        countrycolor="#666",
        showcoastlines=True,
        coastlinecolor="#888",
        showland=True,
        landcolor="#2a2a2a",
        showocean=True,
        oceancolor="#0e1a2b",
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=40, b=0),
        height=600,
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_interactive_timeline(detected: pd.DataFrame, country: str):
    """Timeline interactive (zoom, hover) avec anomalies surlignées."""
    import plotly.graph_objects as go

    sub = detected[detected["country"] == country].sort_values("event_date")
    flag_col = "is_anomaly" if "is_anomaly" in sub.columns else "is_anomaly_z"

    fig = go.Figure()

    # Série principale
    fig.add_trace(go.Scatter(
        x=sub["event_date"], y=sub["n_events"],
        mode="lines", name="Événements / jour",
        line=dict(color="#2c3e50", width=1.5),
    ))

    # Moyenne mobile
    rolling = sub["n_events"].rolling(14, min_periods=3).mean()
    fig.add_trace(go.Scatter(
        x=sub["event_date"], y=rolling,
        mode="lines", name="Moyenne mobile 14j",
        line=dict(color="#3498db", width=2, dash="dot"),
    ))

    # Anomalies
    anomalies = sub[sub[flag_col].fillna(False)]
    if not anomalies.empty:
        fig.add_trace(go.Scatter(
            x=anomalies["event_date"], y=anomalies["n_events"],
            mode="markers", name=f"Anomalies ({len(anomalies)})",
            marker=dict(color="#e74c3c", size=9,
                        line=dict(width=1, color="white")),
        ))

    fig.update_layout(
        title=f"Détection d'anomalies — {country}",
        xaxis_title="Date",
        yaxis_title="Nombre d'événements",
        hovermode="x unified",
        height=420,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    # On verrouille l'axe Y à [0, max] pour que le zoom X garde toujours la
    # baseline à 0 visible. Plotly autorise quand même le box-zoom Y si
    # l'utilisateur veut explorer un détail.
    y_max = max(sub["n_events"].max() if not sub.empty else 1, 1)
    fig.update_yaxes(range=[0, y_max * 1.1])
    return fig


def plot_top_countries_bar(df: pd.DataFrame, top_n: int = 10):
    """Bar chart interactif des pays les plus actifs."""
    import plotly.express as px

    counts = (
        df.groupby("country")
          .agg(events=("event_id_cnty", "count"),
               fatalities=("fatalities", "sum"))
          .sort_values("events", ascending=False)
          .head(top_n)
          .reset_index()
    )
    fig = px.bar(
        counts, x="events", y="country", orientation="h",
        color="fatalities", color_continuous_scale="OrRd",
        title=f"Top {top_n} pays par nombre d'événements",
        labels={"events": "Nombre d'événements", "country": "", "fatalities": "Fatalités"},
    )
    fig.update_layout(yaxis=dict(autorange="reversed"),
                      height=400, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def plot_forecast(
    historical: pd.DataFrame,
    forecast: pd.DataFrame,
    country: str,
):
    """Trace l'historique + la prévision Prophet avec bande de confiance.

    Trois couches visuelles :
    - Une zone grisée pour la bande de confiance (yhat_lower → yhat_upper).
    - Une ligne bleue pleine pour la prédiction centrale (yhat).
    - Une ligne foncée pour les valeurs observées passées.

    Une ligne verticale pointillée marque la frontière entre le passé
    (observé) et le futur (prédit) — c'est essentiel pour qu'on comprenne
    visuellement ce qu'on extrapole vs ce qu'on a vu.
    """
    import plotly.graph_objects as go

    hist = (
        historical[historical["country"] == country]
        .sort_values("event_date")
        .copy()
    )

    fig = go.Figure()

    # Bande de confiance (futur seulement, sinon visuellement bruyant)
    future = forecast[forecast["is_forecast"]]
    if not future.empty:
        fig.add_trace(go.Scatter(
            x=future["ds"], y=future["yhat_upper"],
            mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=future["ds"], y=future["yhat_lower"],
            mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(52, 152, 219, 0.2)",
            name="Intervalle de confiance",
            hoverinfo="skip",
        ))

    # Prévision centrale (futur)
    if not future.empty:
        fig.add_trace(go.Scatter(
            x=future["ds"], y=future["yhat"],
            mode="lines", name="Prévision",
            line=dict(color="#3498db", width=2.5),
        ))

    # Historique observé
    fig.add_trace(go.Scatter(
        x=hist["event_date"], y=hist["n_events"],
        mode="lines", name="Historique",
        line=dict(color="#2c3e50", width=1.3),
    ))

    # Ligne verticale séparant passé et futur.
    # On utilise add_shape + add_annotation au lieu de add_vline pour éviter
    # un bug Plotly récent : add_vline appelle sum() sur le Timestamp en
    # interne, ce qui plante avec pandas >= 2.x (refus de Timestamp + int).
    if not future.empty:
        last_obs = hist["event_date"].max()
        fig.add_shape(
            type="line",
            x0=last_obs, x1=last_obs,
            y0=0, y1=1, yref="paper",
            line=dict(color="#e74c3c", width=1.5, dash="dash"),
        )
        fig.add_annotation(
            x=last_obs, y=1, yref="paper",
            text=f"Fin des données ({last_obs.date()})",
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font=dict(color="#e74c3c"),
        )

    fig.update_layout(
        title=f"Prévision Prophet — {country}",
        xaxis_title="Date",
        yaxis_title="Nombre d'événements / jour",
        hovermode="x unified",
        height=450,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    # Range Y verrouillé à [0, max] pour que le zoom X garde la baseline à 0
    # visible (sinon Plotly auto-rescale Y sur la fenêtre X visible).
    y_max_hist = hist["n_events"].max() if not hist.empty else 0
    y_max_fc = future["yhat_upper"].max() if not future.empty else 0
    y_max = max(y_max_hist, y_max_fc, 1)
    fig.update_yaxes(range=[0, y_max * 1.1])
    return fig


def plot_backtest(
    historical: pd.DataFrame,
    compared: pd.DataFrame,
    country: str,
    train_end: pd.Timestamp,
):
    """Visualise un backtest : vérité observée vs prévision avec bande de confiance.

    Trois couches :
        - Historique complet en gris foncé (contexte).
        - Bande de confiance (yhat_lower → yhat_upper) en bleu pâle.
        - Vérité observée pendant la période de test, en rouge (pour bien
          voir si Prophet a tapé juste ou loin).
        - Prévision centrale (yhat) en bleu.

    Une ligne verticale marque la frontière entraînement / test.
    """
    import plotly.graph_objects as go

    hist = (
        historical[historical["country"] == country]
        .sort_values("event_date")
        .copy()
    )

    fig = go.Figure()

    # Bande de confiance sur la période de test
    if not compared.empty:
        fig.add_trace(go.Scatter(
            x=compared["ds"], y=compared["yhat_upper"],
            mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=compared["ds"], y=compared["yhat_lower"],
            mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(52, 152, 219, 0.2)",
            name="Intervalle de confiance",
            hoverinfo="skip",
        ))

        # Prévision centrale
        fig.add_trace(go.Scatter(
            x=compared["ds"], y=compared["yhat"],
            mode="lines", name="Prévision Prophet",
            line=dict(color="#3498db", width=2.5),
        ))

    # Historique complet (avant ET pendant la période de test)
    fig.add_trace(go.Scatter(
        x=hist["event_date"], y=hist["n_events"],
        mode="lines", name="Vérité observée",
        line=dict(color="#2c3e50", width=1.3),
    ))

    # Période de test surlignée par une couleur différente
    if not compared.empty:
        fig.add_trace(go.Scatter(
            x=compared["ds"], y=compared["n_events"],
            mode="lines",
            name="Vérité (période test)",
            line=dict(color="#e74c3c", width=1.5),
        ))

    # Ligne verticale séparant train / test
    fig.add_shape(
        type="line",
        x0=train_end, x1=train_end,
        y0=0, y1=1, yref="paper",
        line=dict(color="#e74c3c", width=1.5, dash="dash"),
    )
    fig.add_annotation(
        x=train_end, y=1, yref="paper",
        text=f"Fin du train ({train_end.date()})",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        font=dict(color="#e74c3c"),
    )

    fig.update_layout(
        title=f"Backtest Prophet — {country} (train/test split)",
        xaxis_title="Date",
        yaxis_title="Nombre d'événements / jour",
        hovermode="x unified",
        height=450,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    # Range Y locké à [0, max]
    y_max = max(
        hist["n_events"].max() if not hist.empty else 0,
        compared["yhat_upper"].max() if not compared.empty else 0,
        1,
    )
    fig.update_yaxes(range=[0, y_max * 1.1])
    return fig
