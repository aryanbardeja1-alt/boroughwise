import numpy as np
import pytest

from src.features import FEATURES, build_features
from src.model import (baseline_forecast, contributions, fit, forecast,
                       residual_quantiles, walk_forward)
from src.schema import CONTRIB_COLS, FORECAST_COLS
from tests.fixtures.synthetic import make_synthetic_panel

RQ = {h: (-2.0 * h, 2.0 * h) for h in range(1, 6)}


def test_features_are_lagged_no_leakage():
    panel, london = make_synthetic_panel(0)
    f = build_features(panel, london, "rent")
    row = f[(f.gss_code == "E09000002") & (f.year == 2020)].iloc[0]
    src = panel.set_index(["gss_code", "year"])
    lon = london.set_index("year")
    assert row.y_rel_lag1 == pytest.approx(src.loc[("E09000002", 2019), "rent_growth"] - lon.loc[2019, "rent_growth"])


def test_feature_count_at_most_15():
    for t in ("rent", "price"):
        assert len(FEATURES[t]) <= 15


def test_ridge_recovers_momentum():
    panel, london = make_synthetic_panel(0)
    m = fit(build_features(panel, london, "rent"), "rent")
    assert 0.3 < m.coef_unscaled["y_rel_lag1"] < 0.7     # true value 0.5


def test_walk_forward_train_years_le_origin():
    panel, london = make_synthetic_panel(0)
    r = walk_forward(panel, london, "rent", origins=[2021], horizons=[1])
    assert (r.origin == 2021).all() and r.attrs["max_train_year"][2021] <= 2021


def test_ridge_not_worse_than_baseline_on_synthetic():
    panel, london = make_synthetic_panel(0)
    mae = lambda r: r.resid.abs().mean()
    assert mae(walk_forward(panel, london, "rent")) <= 1.05 * mae(walk_forward(panel, london, "rent", model="baseline"))


@pytest.mark.parametrize("target", ["rent", "price"])
def test_path_clipped_and_intervals_widen(target):
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, target)
    fc = forecast(fit(feats, target), feats, panel, london, target, 5, RQ)
    assert list(fc.columns) == FORECAST_COLS and len(fc) == 32 * 5 and not fc.isna().any().any()
    assert (fc.target == target).all() and set(fc.year) == set(range(2026, 2031))
    assert fc.growth.between(-15, 15).all()
    w = fc.assign(w=fc.hi80 - fc.lo80).pivot(index="gss_code", columns="h", values="w")
    assert (w.diff(axis=1).iloc[:, 1:] >= -1e-9).all().all()


def test_contributions_sum_to_prediction():
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, "rent"); m = fit(feats, "rent")
    c = contributions(m, feats, "E09000002")
    assert list(c.columns) == CONTRIB_COLS
    assert c.contribution.sum() + m.intercept_ == pytest.approx(m.predict_rel_h1("E09000002"), abs=1e-6)


@pytest.mark.parametrize("target", ["rent", "price"])
def test_forecast_survives_all_nan_columns(target):
    panel, london = make_synthetic_panel(0)
    panel = panel.copy()
    panel[["jobs_density", "business_per_1k", "completions_per_1k"]] = np.nan
    panel.loc[panel.year < 2020, "crime_per_1k"] = np.nan          # scattered NaNs
    feats = build_features(panel, london, target)
    m = fit(feats, target)
    fc = forecast(m, feats, panel, london, target, 5, RQ)
    assert len(fc) == 32 * 5 and not fc.isna().any().any()
    c = contributions(m, feats, "E09000002")
    assert not c.contribution.isna().any()


def test_baseline_forecast_shape_and_resid_quantiles():
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, "price")
    fc = baseline_forecast(feats, panel, london, "price", 5, RQ)
    assert list(fc.columns) == FORECAST_COLS and len(fc) == 32 * 5 and not fc.isna().any().any()
    q = residual_quantiles(walk_forward(panel, london, "price", model="baseline"))
    assert set(q) == {1, 2, 3, 4, 5} and all(lo < hi for lo, hi in q.values())


@pytest.mark.parametrize("target", ["rent", "price"])
def test_band_contains_point_forecast_with_biased_residuals(target):
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, target)
    biased = {h: (1.0 + h, 6.0 + 2 * h) for h in range(1, 6)}   # q10 > 0, like the rent boom
    fc = baseline_forecast(feats, panel, london, target, 5, biased)
    assert (fc.lo80 <= fc.growth).all() and (fc.growth <= fc.hi80).all()
    assert (fc.level_lo80 <= fc.level).all() and (fc.level <= fc.level_hi80).all()
    w = fc.assign(w=fc.hi80 - fc.lo80).pivot(index="gss_code", columns="h", values="w")
    assert (w.diff(axis=1).iloc[:, 1:] >= -1e-9).all().all()
