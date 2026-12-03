"""Plotly figures and pure helpers for the UI."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CITY = "E09000001"
SCENARIOS = {
    "dlr": ("DLR Thamesmead extension (scenario)", ["E09000025", "E09000011", "E09000004"]),
    "bakerloo": ("Bakerloo line extension (scenario)", ["E09000028", "E09000023"]),
}
SCENARIO_PP = 1.0


def apply_scenarios(forecast: pd.DataFrame, dlr: bool, bakerloo: bool) -> pd.DataFrame:
    """Add +1.0 pp to price growth (and bands) of affected boroughs at every h; recompound levels."""
    codes = (SCENARIOS["dlr"][1] if dlr else []) + (SCENARIOS["bakerloo"][1] if bakerloo else [])
    if not codes:
        return forecast
    out = forecast.copy()
    m = (out.target == "price") & out.gss_code.isin(codes)
    for c in ("growth", "lo80", "hi80"):
        out.loc[m, c] = out.loc[m, c] + SCENARIO_PP
    factor = np.exp(SCENARIO_PP / 100 * out.loc[m, "h"])  # growth is 100*dlog, so +1pp/yr compounds as exp(h/100)
    for c in ("level", "level_lo80", "level_hi80"):
        out.loc[m, c] = out.loc[m, c] * factor
    return out


def map_fig(scored: pd.DataFrame, geojson: dict, col: str) -> go.Figure:
    d = scored[["gss_code", "borough", col]].copy()
    d[col] = d[col].replace([np.inf, -np.inf], np.nan)
    d = d[d.gss_code != CITY]
    bad = d[d[col].isna()]
    d = d[d[col].notna()]
    fig = px.choropleth_map(
        d, geojson=geojson, featureidkey="properties.LAD13CD", locations="gss_code", color=col,
        hover_name="borough", map_style="carto-positron", center={"lat": 51.49, "lon": -0.11},
        zoom=8.6, custom_data=["gss_code"], color_continuous_scale="Viridis", opacity=0.75)
    fig.add_trace(go.Choroplethmap(
        geojson=geojson, featureidkey="properties.LAD13CD", locations=[CITY], z=[0],
        colorscale=[[0, "#999999"], [1, "#999999"]], showscale=False, marker_opacity=0.75,
        text=["City of London: insufficient data"], hovertemplate="%{text}<extra></extra>",
        name="City of London"))
    if len(bad):
        why = "not affordable" if col == "fit_score" else "no data"
        fig.add_trace(go.Choroplethmap(
            geojson=geojson, featureidkey="properties.LAD13CD", locations=list(bad.gss_code), z=[0] * len(bad),
            colorscale=[[0, "#e8b4b4"], [1, "#e8b4b4"]], showscale=False, marker_opacity=0.75,
            customdata=bad[["gss_code"]].values, text=[f"{b}: {why}" for b in bad.borough],
            hovertemplate="%{text}<extra></extra>", name=why))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=560, clickmode="event+select")
    return fig


def history_fig(panel: pd.DataFrame, forecast: pd.DataFrame, gss_code: str, target: str) -> go.Figure:
    col = "rent_pcm" if target == "rent" else "price"
    h = panel[panel.gss_code == gss_code].sort_values("year").dropna(subset=[col])
    f = forecast[(forecast.gss_code == gss_code) & (forecast.target == target)].sort_values("year")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h.year, y=h[col], name="History", mode="lines"))
    if len(h) and len(f):
        x0, y0 = h.year.iloc[-1], h[col].iloc[-1]
        xs = [x0] + list(f.year)
        fig.add_trace(go.Scatter(x=xs + xs[::-1],
                                 y=[y0] + list(f.level_hi80) + ([y0] + list(f.level_lo80))[::-1],
                                 fill="toself", line=dict(width=0), fillcolor="rgba(99,110,250,0.2)",
                                 name="80% band", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=[y0] + list(f.level), name="Forecast", mode="lines",
                                 line=dict(dash="dash")))
    fig.update_layout(title=("Average rent (£ pcm)" if target == "rent" else "Average price (£)"),
                      margin=dict(l=0, r=0, t=40, b=0), height=320)
    return fig


def contrib_fig(contrib: pd.DataFrame) -> go.Figure:
    d = contrib.sort_values("contribution")
    fig = go.Figure(go.Bar(x=d.contribution, y=d.group, orientation="h"))
    fig.update_layout(title="What drives the 1-year forecast (pp)", margin=dict(l=0, r=0, t=40, b=0), height=300)
    return fig


def rvb_fig(rvb: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rvb.year, y=rvb.cum_rent, name="Cumulative rent", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=rvb.year, y=-rvb.net_own, name="Net cost of owning", mode="lines+markers"))
    fig.update_layout(title="Rent vs buy: cumulative cost (£)", xaxis_title="Year", yaxis_title="£",
                      margin=dict(l=0, r=0, t=40, b=0), height=380)
    return fig
