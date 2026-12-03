import json

import pandas as pd

from src.schema import FORECAST_COLS


def test_forecast_artifacts_complete():
    fc = pd.read_parquet("data/forecast.parquet")
    assert list(fc.columns) == FORECAST_COLS
    assert len(fc) == 2 * 32 * 5 and not fc.isna().any().any()
    bt = json.load(open("data/backtest.json"))
    assert {"rent", "price"} <= bt.keys()
