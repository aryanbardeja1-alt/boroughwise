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


# ---- Phase 1a: conformal, per-borough bands (MATH_SPEC §5.4) ----
import pandas as pd  # noqa: E402

from src.model import band_backtest, borough_scale, conformal_quantiles  # noqa: E402


def _ridge_fc(target="rent", **kw):
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, target)
    return forecast(fit(feats, target), feats, panel, london, target, 5, RQ, **kw), panel, feats


def test_none_args_reproduce_legacy_bands():
    fc, _, _ = _ridge_fc(cum_q=None, scale=None)
    ref, _, _ = _ridge_fc()
    pd.testing.assert_frame_equal(fc, ref)
    # legacy rule with RQ=(-2h, 2h): annual offsets are exactly -/+2h, level offsets their running sum
    assert np.allclose(fc.lo80, fc.growth - 2.0 * fc.h) and np.allclose(fc.hi80, fc.growth + 2.0 * fc.h)
    cum = fc.groupby("gss_code").growth.cumsum()
    base = fc.level / np.exp(cum / 100)
    assert np.allclose(fc.level_lo80, base * np.exp((cum - fc.h * (fc.h + 1)) / 100))


def test_scale_multiplies_band_width():
    panel, london = make_synthetic_panel(0)
    a, b = sorted(panel.gss_code.unique())[:2]
    fc, _, _ = _ridge_fc(scale={a: 0.5, b: 2.0})
    w = fc[fc.h == 1].set_index("gss_code").eval("hi80 - lo80")
    assert w[b] / w[a] == pytest.approx(4.0)


def test_scaled_widths_non_decreasing_and_contain_point():
    panel, london = make_synthetic_panel(0)
    codes = sorted(panel.gss_code.unique())
    sc = {g: 0.5 + 1.5 * i / len(codes) for i, g in enumerate(codes)}
    cq = {h: (-1.0 - h, 3.0 * h) for h in range(1, 6)}
    fc, _, _ = _ridge_fc(cum_q=cq, scale=sc)
    w = fc.assign(w=fc.hi80 - fc.lo80).pivot(index="gss_code", columns="h", values="w")
    assert (w.diff(axis=1).iloc[:, 1:] >= -1e-9).all().all()
    assert (fc.lo80 <= fc.growth).all() and (fc.growth <= fc.hi80).all()
    assert (fc.level_lo80 <= fc.level).all() and (fc.level <= fc.level_hi80).all()
    assert not fc.isna().any().any() and list(fc.columns) == FORECAST_COLS


def test_conformal_quantiles_finite_sample_ranks():
    r = pd.DataFrame({"origin": np.arange(99), "gss_code": "E09000002", "h": 1,
                      "resid": np.arange(1, 100, dtype=float)})
    assert conformal_quantiles(r)[1] == (10.0, 90.0)


def test_borough_scale_uses_only_data_up_to_origin():
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, "rent")
    o = int(feats[feats.y_rel.notna()].year.max()) - 1
    before = borough_scale(feats, o)
    assert np.mean(list(before.values())) == pytest.approx(1.0)
    after = borough_scale(feats, o + 1)
    assert before != after
    trimmed = borough_scale(feats[feats.year <= o], o)
    assert trimmed == before


def test_band_backtest_reports_new_and_v0():
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, "rent")
    r = walk_forward(panel, london, "rent", model="baseline")
    bt = band_backtest(r, {o: borough_scale(feats, o) for o in r.origin.unique()})
    for k in ("new", "v0"):
        assert set(bt[k]["coverage80"]) >= {1, 2, 3}


# ---- Phase 2: contributions sum to the h=1 forecast (MATH_SPEC §4.6a, §5.3) ----
from src.model import baseline_contributions  # noqa: E402


@pytest.mark.parametrize("target", ["rent", "price"])
def test_ridge_contributions_sum_to_h1_growth(target):
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, target)
    m = fit(feats[feats.y_rel.notna()], target)
    fc = forecast(m, feats, panel, london, target, 5, RQ)
    h1 = fc[fc.h == 1].set_index("gss_code").growth
    for g in h1.index:
        c = contributions(m, feats, g, london=london)
        assert list(c.columns) == CONTRIB_COLS and c.contribution.notna().all()
        assert "London trend" in set(c.group)
        assert c.contribution.sum() == pytest.approx(h1[g], abs=1e-9)


def test_contributions_without_london_unchanged():
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, "rent")
    m = fit(feats[feats.y_rel.notna()], "rent")
    g = sorted(panel.gss_code.unique())[0]
    c = contributions(m, feats, g)
    assert "London trend" not in set(c.group)
    z = m._z(feats[feats.gss_code == g].sort_values("year").tail(1))[0] * m.coef_z
    fe = dict(zip(m.boroughs, m.fe))[g]
    assert c.contribution.sum() == pytest.approx(z.sum() + fe)


@pytest.mark.parametrize("target", ["rent", "price"])
def test_baseline_contributions_sum_to_h1_growth(target):
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, target)
    fc = baseline_forecast(feats, panel, london, target, 5, RQ)
    h1 = fc[fc.h == 1].set_index("gss_code").growth
    for g in h1.index:
        c = baseline_contributions(feats, london, target, g)
        assert list(c.columns) == CONTRIB_COLS and (c.target == target).all()
        assert {"Momentum", "London trend"} <= set(c.group)
        assert c.contribution.sum() == pytest.approx(h1[g], abs=1e-9)


def test_clip_row_appears_when_clip_binds():
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, "rent").copy()
    g = sorted(panel.gss_code.unique())[0]
    last = feats[feats.gss_code == g].year.max()
    feats.loc[(feats.gss_code == g) & (feats.year == last), "y_rel_lag1"] = 200.0   # forces >15 pp
    fc = baseline_forecast(feats, panel, london, "rent", 5, RQ)
    c = baseline_contributions(feats, london, "rent", g)
    assert "Clip" in set(c.group)
    assert c.contribution.sum() == pytest.approx(fc[(fc.gss_code == g) & (fc.h == 1)].growth.iloc[0], abs=1e-9)
