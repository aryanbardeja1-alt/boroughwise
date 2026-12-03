"""Synthetic borough panel matching src/schema.py, for tests and for the UI before real data exists."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.schema import LONDON_COLS, PANEL_COLS

BOROUGH_NAMES = {
    "E09000001": "City of London", "E09000002": "Barking and Dagenham", "E09000003": "Barnet",
    "E09000004": "Bexley", "E09000005": "Brent", "E09000006": "Bromley", "E09000007": "Camden",
    "E09000008": "Croydon", "E09000009": "Ealing", "E09000010": "Enfield", "E09000011": "Greenwich",
    "E09000012": "Hackney", "E09000013": "Hammersmith and Fulham", "E09000014": "Haringey",
    "E09000015": "Harrow", "E09000016": "Havering", "E09000017": "Hillingdon", "E09000018": "Hounslow",
    "E09000019": "Islington", "E09000020": "Kensington and Chelsea", "E09000021": "Kingston upon Thames",
    "E09000022": "Lambeth", "E09000023": "Lewisham", "E09000024": "Merton", "E09000025": "Newham",
    "E09000026": "Redbridge", "E09000027": "Richmond upon Thames", "E09000028": "Southwark",
    "E09000029": "Sutton", "E09000030": "Tower Hamlets", "E09000031": "Waltham Forest",
    "E09000032": "Wandsworth", "E09000033": "Westminster",
}
YEARS = list(range(2015, 2026))


def make_synthetic_panel(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    # London AR(1) paths
    lr, lp = [3.0], [4.0]
    for _ in YEARS[1:]:
        lr.append(1.0 + 0.6 * lr[-1] + rng.normal(0, 1))
        lp.append(1.5 + 0.5 * lp[-1] + rng.normal(0, 1.5))
    bank = np.clip(np.linspace(0.5, 4.0, len(YEARS)) + rng.normal(0, 0.2, len(YEARS)), 0.1, None)
    london = pd.DataFrame({"year": YEARS, "rent_growth": lr, "price_growth": lp, "bank_rate": bank})[LONDON_COLS]

    rows = []
    for code in sorted(BOROUGH_NAMES)[1:]:              # exclude City of London
        rent0 = rng.uniform(1300, 3000)
        price0 = rng.uniform(300_000, 1_000_000)
        pop0 = rng.uniform(150_000, 400_000)
        yr_rel_r, yr_rel_p = rng.normal(0, 1), rng.normal(0, 1)
        rent, price, pop = rent0, price0, pop0
        for i, y in enumerate(YEARS):
            if i > 0:
                yr_rel_r = 0.5 * yr_rel_r + rng.normal(0, 1)
                yr_rel_p = 0.5 * yr_rel_p + rng.normal(0, 1)
            rg = lr[i] + yr_rel_r
            pg = lp[i] + yr_rel_p
            if i > 0:
                rent *= np.exp(rg / 100)
                price *= np.exp(pg / 100)
                pop *= np.exp(rng.normal(0.8, 0.5) / 100)
            rows.append({
                "gss_code": code, "borough": BOROUGH_NAMES[code], "year": y,
                "rent_pcm": rent, "rent_growth": rg if i > 0 else np.nan,
                "price": price, "price_growth": pg if i > 0 else np.nan,
                "population": pop, "share_20_39": rng.uniform(0.25, 0.45),
                "net_migration_per_1k": rng.normal(2, 4), "crime_per_1k": rng.uniform(50, 150),
                "median_earnings": 35_000 * (1.03 ** i) * rng.uniform(0.8, 1.3),
                "jobs_density": rng.uniform(0.4, 2.0), "business_per_1k": rng.uniform(30, 80),
                "completions_per_1k": rng.uniform(2, 15), "affordability_ratio": rng.uniform(9, 20),
                "oa_active": int(rng.random() < 0.4 and y >= 2017),
                "elizabeth_line": int(code in {"E09000033", "E09000025", "E09000009"} and y >= 2022),
                "covid": int(y in (2020, 2021)),
            })
    panel = pd.DataFrame(rows)[PANEL_COLS]
    panel["year"] = panel["year"].astype("int64")
    return panel, london


def flat_forecast(panel: pd.DataFrame, growth: float = 3.0, horizon: int = 5) -> pd.DataFrame:
    """Placeholder forecast in FORECAST_COLS: flat growth with +/-2*h pp band. Used by UI before the model lands."""
    from src.schema import FORECAST_COLS
    last = panel.sort_values("year").groupby("gss_code").tail(1)
    out = []
    for _, r in last.iterrows():
        for target, lvl in (("rent", r.rent_pcm), ("price", r.price)):
            for h in range(1, horizon + 1):
                lo, hi = growth - 2 * h, growth + 2 * h
                out.append({"gss_code": r.gss_code, "target": target, "year": int(r.year) + h, "h": h,
                            "growth": growth, "lo80": lo, "hi80": hi,
                            "level": lvl * (1 + growth / 100) ** h,
                            "level_lo80": lvl * (1 + lo / 100) ** h, "level_hi80": lvl * (1 + hi / 100) ** h})
    return pd.DataFrame(out)[FORECAST_COLS]
