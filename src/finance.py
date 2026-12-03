"""Finance engine: SDLT, affordability, BTL ICR, yields, scoring, rent-vs-buy, recommendation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import constants as C
from src.schema import SCORE_COLS, Profile

_BUY_GOALS = ("live", "let")


def _band_tax(price: float, bands) -> float:
    tax, lower = 0.0, 0.0
    for upper, rate in bands:
        if price > lower:
            tax += (min(price, upper) - lower) * rate
        lower = upper
    return tax


def sdlt(price: float, ftb: bool, additional: bool, non_resident: bool = False) -> float:
    if ftb and not additional and price <= C.FTB_MAX_PRICE:
        tax = _band_tax(price, C.FTB_BANDS)
    else:
        tax = _band_tax(price, C.SDLT_BANDS)
    if additional:
        tax += price * C.ADDITIONAL_SURCHARGE
    if non_resident:
        tax += price * C.NON_RESIDENT_SURCHARGE
    return tax


def monthly_payment(loan: float, rate: float, years: int = 25) -> float:
    n, r = years * 12, rate / 12
    if loan <= 0:
        return 0.0
    if r == 0:
        return loan / n
    return loan * r / (1 - (1 + r) ** -n)


def btl_max_loan(annual_rent: float, tax_band: str) -> float:
    return annual_rent / C.ICR[tax_band] / C.BTL_STRESS_RATE


def gross_yield(annual_rent, price):
    return annual_rent / price


def net_yield(annual_rent, price):
    # agent fee applies to rent after voids
    collected = annual_rent * (1 - C.VOID_FRACTION)
    costs = collected * C.AGENT_FEE + C.MAINTENANCE * price + C.INSURANCE
    return (collected - costs) / price


def _check(p: Profile) -> None:
    if p.income <= 0:
        raise ValueError("income must be > 0")


def _mode(p: Profile, btl: bool):
    additional = bool(btl or p.owns_home)
    ftb = bool(p.ftb and not btl)
    ltv = C.MAX_LTV_BTL if btl else C.MAX_LTV_RESI
    return ftb, additional, ltv


def _required_savings(p: Profile, price: float, btl: bool, annual_rent: float = 0.0) -> float:
    """Savings needed to buy at `price` under LTI/LTV (BTL: ICR on `annual_rent`), incl. SDLT and fees."""
    ftb, additional, ltv = _mode(p, btl)
    max_loan = btl_max_loan(annual_rent, p.tax_band) if btl else C.LTI_CAP * p.income
    need_dep = max(price - max_loan, (1 - ltv) * price, 0.0)
    return need_dep + sdlt(price, ftb, additional) + C.BUY_FEES


def max_purchase_price(p: Profile, btl: bool = False, annual_rent: float = 0.0) -> float:
    _check(p)
    ok = lambda x: p.savings >= _required_savings(p, x, btl, annual_rent)
    lo, hi = 0.0, 5e6
    if not ok(lo):
        return 0.0
    if ok(hi):
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def _deposit_gap(p: Profile, price: float, btl: bool, annual_rent: float = 0.0) -> float:
    return float(max(0.0, _required_savings(p, price, btl, annual_rent) - p.savings))


def _cum_growth(g: np.ndarray) -> float:
    return float((np.prod(1 + g / 100) - 1) * 100)


def _growth_path(forecast: pd.DataFrame, gss: str, target: str, upto: int = 5) -> pd.DataFrame:
    f = forecast[(forecast.gss_code == gss) & (forecast.target == target) & (forecast.h <= upto)]
    return f.sort_values("h")


def _z(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / sd


def _fit(goal: str, d: pd.DataFrame) -> pd.Series:
    """fit_score for one goal; -inf where infeasible. d has helper columns feas_*."""
    out = pd.Series(-np.inf, index=d.index)
    feas = d[f"feas_{goal}"]
    if not feas.any():
        return out
    f = d[feas]
    width = f.hi80_5y - f.lo80_5y
    if goal == "live":
        # budget fit: best when the average price is near BUDGET_TARGET of your max price (not simply cheapest)
        s = _z(f.price_growth_5y) - _z((f.price / f.max_price_live - C.BUDGET_TARGET).abs()) - 0.5 * _z(width)
    elif goal == "let":
        s = _z(f.net_yield) + _z(f.price_growth_5y) - 0.5 * _z(width)
    else:
        s = -_z(f.rent_share_of_income) - _z(f.rent_growth_5y)
    out[feas] = s
    return out


def score(p: Profile, panel_latest: pd.DataFrame, forecast: pd.DataFrame, allow_let: bool = True) -> pd.DataFrame:
    """allow_let=False keeps buy-to-let out of goal "any" (the user has not opted in to being a landlord)."""
    _check(p)
    pl = panel_latest.dropna(subset=["price", "rent_pcm"]).drop_duplicates("gss_code")
    max_live = max_purchase_price(p)
    rows = []
    for _, r in pl.iterrows():
        pp = _growth_path(forecast, r.gss_code, "price")
        rp = _growth_path(forecast, r.gss_code, "rent")
        if pp.empty or rp.empty:
            continue
        gp, gr = pp.growth.to_numpy(float), rp.growth.to_numpy(float)
        # band: same basis as the fan chart (level_lo80/level_hi80 at the last horizon vs current price)
        lo = (pp.level_lo80.iloc[-1] / r.price - 1) * 100
        hi = (pp.level_hi80.iloc[-1] / r.price - 1) * 100
        annual = 12 * r.rent_pcm
        rows.append({
            "gss_code": r.gss_code, "borough": r.borough, "price": float(r.price), "rent_pcm": float(r.rent_pcm),
            "max_price_live": max_live, "max_price_let": max_purchase_price(p, True, annual),
            "rent_share_of_income": 12 * r.rent_pcm / p.flatsharers / p.income,
            "gross_yield": gross_yield(annual, r.price), "net_yield": net_yield(annual, r.price),
            "price_growth_5y": _cum_growth(gp), "rent_growth_5y": _cum_growth(gr),
            "lo80_5y": lo, "hi80_5y": hi,
            "gap_live": _deposit_gap(p, r.price, False), "gap_let": _deposit_gap(p, r.price, True, annual),
        })
    d = pd.DataFrame(rows, columns=["gss_code", "borough", "price", "rent_pcm", "max_price_live", "max_price_let",
                                    "rent_share_of_income", "gross_yield", "net_yield", "price_growth_5y",
                                    "rent_growth_5y", "lo80_5y", "hi80_5y", "gap_live", "gap_let"])
    d["feas_live"] = d.price <= d.max_price_live
    d["feas_let"] = d.price <= d.max_price_let
    d["feas_rent"] = d.rent_share_of_income <= C.RENT_SHARE_MAX
    fits = {g: _fit(g, d) for g in ("live", "let", "rent") if allow_let or g != "let"}

    if p.goal == "any":
        d["fit_score"] = pd.concat(fits.values(), axis=1).max(axis=1) if len(d) else pd.Series(dtype=float)
        if allow_let:
            d["affordable"] = d.feas_live | d.feas_let
            d["max_price"] = np.maximum(d.max_price_live, d.max_price_let)
            d["deposit_gap"] = np.minimum(d.gap_live, d.gap_let)
        else:
            d["affordable"] = d.feas_live
            d["max_price"] = d.max_price_live
            d["deposit_gap"] = d.gap_live
    elif p.goal == "let":
        d["fit_score"] = fits["let"]
        d["affordable"] = d.feas_let
        d["max_price"] = d.max_price_let
        d["deposit_gap"] = d.gap_let
    else:  # live / rent
        d["fit_score"] = fits["live"] if p.goal == "live" else fits["rent"]
        d["affordable"] = d.feas_live if p.goal == "live" else d.feas_rent
        d["max_price"] = d.max_price_live
        d["deposit_gap"] = d.gap_live
    d["fit_score"] = d.fit_score.fillna(-np.inf)

    out = (d.sort_values(["fit_score", "deposit_gap"], ascending=[False, True], kind="stable")
             .reset_index(drop=True))
    res = out[SCORE_COLS].copy()
    # per-goal tops, kept so recommend() can compare goals when goal == "any"
    res.attrs["goal_tops"] = {g: (float(fits[g].max()) if len(d) else -np.inf) for g in fits}
    res.attrs["buy_gap_min"] = float(d.deposit_gap.min()) if len(d) else 0.0  # same goal basis as the table
    res.attrs["best"] = {g: (d.loc[fits[g].idxmax()] if len(d) and np.isfinite(fits[g].max()) else None)
                         for g in fits}
    return res


def rent_vs_buy(p: Profile, row: pd.Series, forecast: pd.DataFrame) -> pd.DataFrame:
    _check(p)
    n = int(p.horizon)
    price0, rent0 = float(row.price), float(row.rent_pcm) / p.flatsharers

    def path(target, base):
        g = _growth_path(forecast, row.gss_code, target, n).growth.to_numpy(float)
        if len(g) < n:
            g = np.append(g, [g[-1] if len(g) else 0.0] * (n - len(g)))
        return base * np.cumprod(1 + g / 100)

    rents, prices = path("rent", rent0), path("price", price0)
    ftb, additional, _ = _mode(p, False)
    upfront = sdlt(price0, ftb, additional) + C.BUY_FEES
    deposit = float(np.clip(p.savings - upfront, 0.0, price0))
    loan = price0 - deposit
    r = C.MORTGAGE_RATE_RESI / 12
    pay = monthly_payment(loan, C.MORTGAGE_RATE_RESI, 25)
    bal, cum_cost, cum_rent = loan, upfront, 0.0
    out = []
    for t in range(n):
        interest = 0.0
        for _ in range(12):
            i = bal * r
            interest += i
            bal = max(bal - (pay - i), 0.0)
        cum_cost += interest + C.MAINTENANCE * prices[t] + C.INSURANCE + deposit * C.OPPORTUNITY_RATE
        cum_rent += 12 * rents[t]
        equity = prices[t] - bal
        out.append((t + 1, cum_rent, cum_cost, equity, prices[t] - price0 - cum_cost))
    return pd.DataFrame(out, columns=["year", "cum_rent", "cum_own_cost", "equity", "net_own"])


def breakeven_year(rvb: pd.DataFrame):
    hit = rvb[rvb.net_own > -rvb.cum_rent]
    return int(hit.year.iloc[0]) if len(hit) else None


def recommend(p: Profile, scored: pd.DataFrame) -> tuple[str, str]:
    tops = scored.attrs.get("goal_tops")
    if tops is None:  # scored frame without metadata: fall back on the goal's own score column
        tops = {p.goal: float(scored.fit_score.max()) if len(scored) else -np.inf}
    best = scored.attrs.get("best", {})
    goals = ["live", "let", "rent"] if p.goal == "any" else [p.goal]
    goals = [g for g in goals if np.isfinite(tops.get(g, -np.inf))]
    if p.goal in _BUY_GOALS or p.goal == "any":
        buy = [g for g in goals if g in _BUY_GOALS]
        if not buy:
            gap = scored.attrs.get("buy_gap_min", float(scored.deposit_gap.min()) if len(scored) else 0.0)
            return "keep renting", (f"No borough is affordable to buy; the smallest deposit gap is £{gap:,.0f}. "
                                    "Renting is the realistic option for now.")
    if not goals:
        return "keep renting", "No borough keeps rent within 35% of your income; consider flatsharing or a cheaper area."
    top = max(goals, key=lambda g: tops[g])
    b = best.get(top)
    where = f" in {b['borough']}" if b is not None else ""
    if top == "rent":
        return "keep renting", f"Renting{where} fits your income best (rent share {b['rent_share_of_income']:.0%})." \
            if b is not None else "Renting fits your income."
    if top == "let":
        y = f" (net yield {b['net_yield']:.1%})" if b is not None else ""
        return "buy to let", f"Best buy-to-let{where}{y}, forecast 5-year price growth {b['price_growth_5y']:.1f}%." \
            if b is not None else "Buy-to-let is feasible."
    g = f", forecast 5-year price growth {b['price_growth_5y']:.1f}%" if b is not None else ""
    return "buy to live", f"Best place to buy to live{where} within your max price £{b['max_price_live']:,.0f}{g}." \
        if b is not None else "Buying to live is feasible."
