"""Loaders for pre-built data files. No streamlit here; app.py wraps these in st.cache_data."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.schema import CONTRIB_COLS, FORECAST_COLS, LONDON_COLS, PANEL_COLS

DATA = Path(__file__).resolve().parent.parent / "data"


def load_panel() -> pd.DataFrame:
    return pd.read_parquet(DATA / "panel.parquet")[PANEL_COLS]


def load_london() -> pd.DataFrame:
    return pd.read_parquet(DATA / "london.parquet")[LONDON_COLS]


def load_geojson() -> dict:
    with open(DATA / "london_boroughs.geojson", encoding="utf-8") as f:
        return json.load(f)


def load_forecast() -> pd.DataFrame:
    return pd.read_parquet(DATA / "forecast.parquet")[FORECAST_COLS]


def load_contrib() -> pd.DataFrame:
    return pd.read_parquet(DATA / "contrib.parquet")[CONTRIB_COLS]


def latest(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per borough: its most recent year with non-null rent_pcm and price."""
    p = panel.dropna(subset=["rent_pcm", "price"]).sort_values(["gss_code", "year"])
    return p.groupby("gss_code", as_index=False).tail(1).reset_index(drop=True)
