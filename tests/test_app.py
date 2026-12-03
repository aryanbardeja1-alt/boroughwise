import os
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.schema import FOOTER, SCORE_COLS
APP = str(Path(__file__).resolve().parent.parent / "app.py")
from tests.fixtures.synthetic import make_synthetic_panel, flat_forecast


def _scored_fixture():
    panel, _ = make_synthetic_panel(0)
    codes = sorted(panel.gss_code.unique())
    df = pd.DataFrame({c: np.nan for c in SCORE_COLS}, index=range(len(codes)))
    df["gss_code"] = codes
    df["borough"] = codes
    df["fit_score"] = range(len(codes))
    return df[SCORE_COLS]


def _geo_fixture():
    from src.data import load_geojson
    if os.path.exists("data/london_boroughs.geojson"):
        return load_geojson()
    feats = []
    for i in range(1, 34):
        x = float(i)
        feats.append({"type": "Feature", "properties": {"LAD13CD": f"E09{i:06d}"},
                      "geometry": {"type": "Polygon", "coordinates": [[[x, 0], [x + 1, 0], [x + 1, 1], [x, 1], [x, 0]]]}})
    return {"type": "FeatureCollection", "features": feats}


def test_app_runs_without_exception():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any(FOOTER in m.value for m in at.caption) or any(FOOTER in m.value for m in at.markdown)


def test_unaffordable_profile_shows_keep_renting():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.number_input(key="income").set_value(28_000)
    at.number_input(key="savings").set_value(5_000)
    at.button[0].click().run()
    assert not at.exception and any("keep renting" in str(m.value).lower() for m in at.metric)


def test_map_fig_has_33_locations():
    from src.plots import map_fig
    fig = map_fig(_scored_fixture(), _geo_fixture(), "fit_score")
    assert len(fig.data[0].locations) >= 32
    assert "E09000001" in [loc for t in fig.data for loc in t.locations]


def test_dlr_scenario_raises_newham_growth():
    from src.plots import apply_scenarios
    panel, _ = make_synthetic_panel(0)
    fc = flat_forecast(panel)
    out = apply_scenarios(fc, dlr=True, bakerloo=False)
    pick = lambda d, code: d[(d.gss_code == code) & (d.target == "price") & (d.h == 5)].iloc[0]
    a, b = pick(fc, "E09000025"), pick(out, "E09000025")
    assert b.growth == a.growth + 1.0 and b.level > a.level and b.lo80 == a.lo80 + 1.0
    assert pick(out, "E09000007").growth == pick(fc, "E09000007").growth
    assert apply_scenarios(fc, False, False).equals(fc)


def test_no_inf_reaches_dataframe():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    for df in at.dataframe:
        assert not np.isinf(df.value.select_dtypes("number").to_numpy()).any()


def test_btl_tick_shows_landlord_section():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.number_input(key="income").set_value(120_000)
    at.number_input(key="savings").set_value(250_000)
    at.checkbox(key="btl").check()
    at.button[0].click().run()
    assert not at.exception
    assert any("Buy-to-let as a business" in m.value for m in at.markdown)
    assert len(at.dataframe) >= 2   # landlord table + ranking table


def test_back_button_returns_to_form_with_values_kept():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.number_input(key="income").set_value(55_000)
    at.button[0].click().run()
    at.button(key="back").click().run()
    assert not at.exception
    assert "saved" not in at.session_state
    assert at.number_input(key="income").value == 55_000


def test_goal_dropdown_has_no_buy_to_let():
    at = AppTest.from_file(APP, default_timeout=30).run()
    opts = at.selectbox(key="goal").options
    assert len(opts) == 3 and not any("rent out" in str(o).lower() for o in opts)


def test_presets_fill_details_but_not_goal_or_btl():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.selectbox(key="goal").set_value("rent")
    at.button[0].click().run()                              # submit with goal = keep renting
    at.button(key="back").click().run()                      # back to the details page
    at.button(key="preset_low").click().run()
    assert not at.exception
    assert at.number_input(key="income").value == 38_500
    assert at.number_input(key="savings").value == 10_000
    assert at.selectbox(key="goal").value == "rent"          # goal untouched by the preset
    assert at.checkbox(key="btl").value is False             # buy-to-let untouched
    assert "saved" not in at.session_state                   # preset does not submit
    at.button(key="preset_high").click().run()
    assert at.number_input(key="income").value == 57_000
    assert at.selectbox(key="tax_band").value == "higher"
    at.button(key="preset_ultra").click().run()
    assert at.number_input(key="income").value == 250_000
    assert at.number_input(key="savings").value == 1_000_000
    assert at.selectbox(key="tax_band").value == "additional"
