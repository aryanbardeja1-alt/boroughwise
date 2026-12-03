from src.schema import FORECAST_COLS, LONDON_COLS, PANEL_COLS
from tests.fixtures.synthetic import flat_forecast, make_synthetic_panel


def test_synthetic_panel_matches_contract():
    panel, london = make_synthetic_panel(0)
    assert list(panel.columns) == PANEL_COLS
    assert list(london.columns) == LONDON_COLS
    assert panel.gss_code.nunique() == 32
    assert not panel.duplicated(["gss_code", "year"]).any()
    assert set(panel.year) == set(range(2015, 2026))


def test_flat_forecast_matches_contract():
    panel, _ = make_synthetic_panel(0)
    fc = flat_forecast(panel)
    assert list(fc.columns) == FORECAST_COLS and len(fc) == 2 * 32 * 5
