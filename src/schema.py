"""FROZEN data contract shared by every module. Do not edit without telling every task owner."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PANEL_COLS = ["gss_code", "borough", "year", "rent_pcm", "rent_growth", "price", "price_growth",
              "population", "share_20_39", "net_migration_per_1k", "crime_per_1k", "median_earnings",
              "jobs_density", "business_per_1k", "completions_per_1k", "affordability_ratio",
              "oa_active", "elizabeth_line", "covid"]          # one row per (gss_code, year)
LONDON_COLS = ["year", "rent_growth", "price_growth", "bank_rate"]   # London aggregate
FORECAST_COLS = ["gss_code", "target", "year", "h", "growth", "lo80", "hi80",
                 "level", "level_lo80", "level_hi80"]
# target in {"rent","price"}; growth/lo80/hi80 in percentage points; level = £ rent_pcm or £ price
CONTRIB_COLS = ["gss_code", "target", "group", "contribution"]      # for h=1
SCORE_COLS = ["gss_code", "borough", "price", "rent_pcm", "max_price", "affordable", "deposit_gap",
              "rent_share_of_income", "gross_yield", "net_yield", "price_growth_5y", "rent_growth_5y",
              "lo80_5y", "hi80_5y", "fit_score"]

FOOTER = "Not financial advice. Forecasts are borough averages, not individual homes."


@dataclass(frozen=True)
class Profile:
    income: float
    savings: float
    outgoings_pcm: float
    ftb: bool
    owns_home: bool
    tax_band: Literal["basic", "higher", "additional"]
    goal: Literal["live", "let", "rent", "any"]
    horizon: int
    flatsharers: int = 1
