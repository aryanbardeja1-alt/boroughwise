"""Feature builder: every feature at year t uses information up to t-1 only."""
from __future__ import annotations

import numpy as np
import pandas as pd

GROWTH_COL = {"rent": "rent_growth", "price": "price_growth"}
LEVEL_COL = {"rent": "rent_pcm", "price": "price"}

_FEATS = ["y_rel_lag1", "y_rel_lag2", "other_growth_lag1",            # momentum
          "gap", "log_price_to_rent",                                  # mean reversion
          "dlog_population", "share_20_39", "net_migration_per_1k",    # demographics
          "log_crime_per_1k",                                          # safety
          "dlog_median_earnings",                                      # economy
          "completions_per_1k_3yr", "log_affordability_ratio",         # supply
          "oa_active", "elizabeth_line",                               # policy
          "covid"]
# 15 features (+ borough fixed effects in the model). jobs_density and d_log_crime were cut to respect the cap.
FEATURES = {"rent": list(_FEATS), "price": list(_FEATS)}

GROUPS = {
    "y_rel_lag1": "Momentum", "y_rel_lag2": "Momentum", "other_growth_lag1": "Momentum",
    "gap": "Mean reversion", "log_price_to_rent": "Mean reversion",
    "dlog_population": "Demographics", "share_20_39": "Demographics", "net_migration_per_1k": "Demographics",
    "log_crime_per_1k": "Safety",
    "dlog_median_earnings": "Economy", "covid": "Economy",
    "completions_per_1k_3yr": "Supply", "log_affordability_ratio": "Supply",
    "oa_active": "Policy", "elizabeth_line": "Policy",
}


def build_features(panel: pd.DataFrame, london: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows for every (borough, year) plus one extra year after the last observed one (y_rel NaN)
    that holds the features needed to forecast it."""
    other = "price" if target == "rent" else "rent"
    last = int(panel.year.max())
    codes = sorted(panel.gss_code.unique())
    grid = pd.MultiIndex.from_product([codes, range(int(panel.year.min()), last + 2)],
                                      names=["gss_code", "year"]).to_frame(index=False)
    d = grid.merge(panel.drop(columns=["borough"], errors="ignore"), on=["gss_code", "year"], how="left")
    d = d.sort_values(["gss_code", "year"]).reset_index(drop=True)
    lon = london.set_index("year")
    d["y_rel_raw"] = d[GROWTH_COL[target]] - d.year.map(lon[GROWTH_COL[target]])
    d["other_raw"] = d[GROWTH_COL[other]]
    lvl = d[LEVEL_COL[target]]
    d["gap_raw"] = np.log(lvl) - np.log(lvl.groupby(d.year).transform("mean"))
    d["p2r_raw"] = np.log(d.price / d.rent_pcm)
    d["dpop_raw"] = np.log(d.population)
    d["dearn_raw"] = np.log(d.median_earnings)
    d["crime_raw"] = np.log(d.crime_per_1k)
    d["afford_raw"] = np.log(d.affordability_ratio)

    g = d.groupby("gss_code")
    lag = lambda s, k=1: s.groupby(d.gss_code).shift(k)
    out = pd.DataFrame({"gss_code": d.gss_code, "year": d.year, "y_rel": d.y_rel_raw})
    out["y_rel_lag1"] = lag(d.y_rel_raw)
    out["y_rel_lag2"] = lag(d.y_rel_raw, 2)
    out["other_growth_lag1"] = lag(d.other_raw)
    out["gap"] = lag(d.gap_raw)
    out["log_price_to_rent"] = lag(d.p2r_raw)
    out["dlog_population"] = lag(g.dpop_raw.diff())
    out["share_20_39"] = lag(d.share_20_39)
    out["net_migration_per_1k"] = lag(d.net_migration_per_1k)
    out["log_crime_per_1k"] = lag(d.crime_raw)
    out["dlog_median_earnings"] = lag(g.dearn_raw.diff())
    comp3 = d.groupby("gss_code").completions_per_1k.transform(lambda s: s.rolling(3, min_periods=2).mean())
    out["completions_per_1k_3yr"] = lag(comp3)
    out["log_affordability_ratio"] = lag(d.afford_raw)
    out["oa_active"] = lag(d.oa_active)
    out["elizabeth_line"] = lag(d.elizabeth_line)
    out["covid"] = d.year.isin([2020, 2021]).astype(float)
    return out[["gss_code", "year", "y_rel"] + FEATURES[target]].reset_index(drop=True)
