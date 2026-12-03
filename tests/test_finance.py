import numpy as np
import pandas as pd
import pytest

from src.finance import (btl_max_loan, breakeven_year, gross_yield, max_purchase_price, monthly_payment,
                         net_yield, recommend, rent_vs_buy, score, sdlt)
from src.schema import FORECAST_COLS, PANEL_COLS, SCORE_COLS, Profile


def _fixture(with_nan_row=False):
    rows = [("E09000001", "A", 350_000, 1_600), ("E09000002", "B", 550_000, 2_000),
            ("E09000003", "C", 900_000, 2_800)]
    if with_nan_row:
        rows.append(("E09000004", "D", np.nan, 1_900))
    panel = pd.DataFrame({c: np.nan for c in PANEL_COLS}, index=range(len(rows)))
    panel["gss_code"] = [r[0] for r in rows]
    panel["borough"] = [r[1] for r in rows]
    panel["year"] = 2025
    panel["price"] = [r[2] for r in rows]
    panel["rent_pcm"] = [r[3] for r in rows]
    fc = []
    for g, _, price, rent in rows:
        for target, level0 in (("rent", rent), ("price", price)):
            for h in range(1, 6):
                lvl = level0 * 1.03 ** h
                fc.append((g, target, 2025 + h, h, 3.0, 3.0 - 2 * h, 3.0 + 2 * h, lvl, lvl * 0.9, lvl * 1.1))
    return panel, pd.DataFrame(fc, columns=FORECAST_COLS)


def test_sdlt_standard():          assert sdlt(300_000, ftb=False, additional=False) == 5_000
def test_sdlt_ftb_zero_to_300k():  assert sdlt(300_000, ftb=True, additional=False) == 0
def test_sdlt_ftb_at_cap():        assert sdlt(500_000, ftb=True, additional=False) == 10_000
def test_sdlt_ftb_lost_above_cap():assert sdlt(500_001, ftb=True, additional=False) == pytest.approx(15_000.05)
def test_sdlt_additional():        assert sdlt(300_000, ftb=False, additional=True) == 20_000
def test_monthly_payment():        assert monthly_payment(300_000, 0.045, 25) == pytest.approx(1667.50, abs=0.01)
def test_btl_icr_basic():          assert btl_max_loan(24_000, "basic") == pytest.approx(349_090.91, abs=0.01)


def test_yields():
    assert gross_yield(24_000, 400_000) == pytest.approx(0.06)
    assert net_yield(24_000, 400_000) == pytest.approx(0.0374)


def test_max_price_respects_lti_and_deposit():
    p = Profile(50_000, 40_000, 1_000, True, False, "basic", "live", 5)
    mp = max_purchase_price(p)
    dep = 40_000 - sdlt(mp, True, False) - 3_000
    assert mp - dep <= 4.5 * 50_000 + 1 and dep >= 0.05 * mp - 1


def test_profile_rejects_zero_income():
    with pytest.raises(ValueError):
        max_purchase_price(Profile(0, 10_000, 0, True, False, "basic", "live", 5))


def test_flatshare_divides_rent():
    s1, s4 = (score(Profile(40_000, 5_000, 0, True, False, "basic", "rent", 5, k), *_fixture()) for k in (1, 4))
    assert s4.rent_share_of_income.iloc[0] == pytest.approx(
        s1.set_index("gss_code").loc[s4.gss_code.iloc[0]].rent_share_of_income / 4)


def test_score_drops_nan_boroughs():
    s = score(Profile(60_000, 80_000, 0, True, False, "basic", "live", 5), *_fixture(with_nan_row=True))
    assert list(s.columns) == SCORE_COLS and not s.fit_score.isna().any()
    assert len(s) == 3


def test_recommend_unaffordable_says_rent():
    p = Profile(28_000, 5_000, 1_200, True, False, "basic", "live", 5)
    rec, why = recommend(p, score(p, *_fixture()))
    assert rec == "keep renting" and "£" in why


def test_rent_vs_buy_shape_and_first_year_rent():
    p = Profile(70_000, 90_000, 0, True, False, "basic", "live", 5)
    panel_latest, fc = _fixture(); row = panel_latest.iloc[0]
    r = rent_vs_buy(p, row, fc)
    assert len(r) == 5 and r.cum_rent.iloc[0] == pytest.approx(
        12 * row.rent_pcm * (1 + fc.query("gss_code == @row.gss_code and target == 'rent' and h == 1").growth.iloc[0] / 100))


def test_single_feasible_borough_no_nan_and_recommend_buy():
    p = Profile(80_000, 120_000, 0, True, False, "basic", "live", 5)
    s = score(p, *_fixture())
    assert s.fit_score.notna().all() and np.isfinite(s.fit_score.iloc[0])
    assert recommend(p, s)[0] == "buy to live"


def test_goal_any_and_let_run():
    for goal in ("any", "let", "rent"):
        p = Profile(90_000, 150_000, 0, False, False, "higher", goal, 5)
        s = score(p, *_fixture())
        assert not s.fit_score.isna().any()
        assert recommend(p, s)[0] in ("buy to live", "buy to let", "keep renting")


def test_breakeven_year():
    rvb = pd.DataFrame({"year": [1, 2, 3], "cum_rent": [10, 20, 30], "net_own": [-50, -15, 5]})
    assert breakeven_year(rvb) == 2
    assert breakeven_year(rvb.assign(net_own=-100)) is None
