"""Ridge + borough fixed effects on growth relative to London, with walk-forward backtest bands."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from src.features import FEATURES, GROUPS, GROWTH_COL, LEVEL_COL
from src.schema import CONTRIB_COLS, FORECAST_COLS

CLIP = 15.0
MAX_NAN = 0.30
BASELINE_DECAY = 0.5
FE_BOOST = 10.0


@dataclass
class RelModel:
    target: str
    features: list            # kept features (>30% NaN dropped)
    medians: dict
    mean: np.ndarray
    scale: np.ndarray
    boroughs: list
    coef_z: np.ndarray        # per kept feature, in z-space
    fe: np.ndarray            # per borough
    intercept_: float
    alpha_: float
    coef_unscaled: dict = field(default_factory=dict)
    h1_rows: pd.DataFrame = None

    def _z(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.features].astype(float).fillna(pd.Series(self.medians)).to_numpy()
        return (x - self.mean) / self.scale

    def predict_rows(self, df: pd.DataFrame) -> np.ndarray:
        fe = df.gss_code.map(dict(zip(self.boroughs, self.fe))).fillna(0.0).to_numpy()
        return self.intercept_ + self._z(df) @ self.coef_z + fe

    def predict_rel_h1(self, gss_code: str) -> float:
        return float(self.predict_rows(self.h1_rows[self.h1_rows.gss_code == gss_code])[0])


def fit(feats: pd.DataFrame, target: str) -> RelModel:
    train = feats[feats.y_rel.notna()]
    cols = [c for c in FEATURES[target] if train[c].isna().mean() <= MAX_NAN]
    med = train[cols].median().fillna(0.0)
    x = train[cols].astype(float).fillna(med).to_numpy()
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    z = (x - mean) / scale
    boroughs = sorted(train.gss_code.unique())
    dummies = (train.gss_code.to_numpy()[:, None] == np.array(boroughs)[None, :]).astype(float)
    y = train.y_rel.clip(*train.y_rel.quantile([0.01, 0.99])).to_numpy()
    # dummies are up-weighted so Ridge barely shrinks the borough effects (near-unpenalised FE)
    r = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(np.hstack([z, dummies * FE_BOOST]), y)
    k = len(cols)
    m = RelModel(target, cols, med.to_dict(), mean, scale, boroughs, r.coef_[:k], r.coef_[k:],
                 float(r.intercept_), float(r.alpha_))
    m.fe = m.fe * FE_BOOST
    m.coef_unscaled = dict(zip(cols, (m.coef_z / scale).tolist()))
    m.h1_rows = feats.sort_values("year").groupby("gss_code").tail(1)
    return m


def _london_path(london: pd.DataFrame, target: str, origin: int, horizon: int) -> np.ndarray:
    """g_L[t+1] = a + b g_L[t] + c d(bank)[t], OLS on years <= origin; Bank Rate then held flat."""
    ln = london[london.year <= origin].sort_values("year")
    g = ln[GROWTH_COL[target]].to_numpy(float)
    db = ln.bank_rate.diff().to_numpy(float)
    ok = ~np.isnan(g[:-1]) & ~np.isnan(g[1:]) & ~np.isnan(db[:-1])
    use_bank = ok.sum() >= 8
    cols = [np.ones(ok.sum()), g[:-1][ok]] + ([db[:-1][ok]] if use_bank else [])
    coef = np.linalg.lstsq(np.column_stack(cols), g[1:][ok], rcond=None)[0]
    b = float(np.clip(coef[1], 0.0, 0.98))
    cur = g[~np.isnan(g)][-1]
    path = []
    for _ in range(horizon):
        cur = float(np.clip(coef[0] + b * cur, -CLIP, CLIP))   # bank rate change is 0 in the future
        path.append(cur)
    return np.array(path)


def _roll(model, feats, london, target, origin, horizon, decay=BASELINE_DECAY) -> pd.DataFrame:
    """Annual growth path origin+1..origin+horizon per borough. model=None -> baseline."""
    s = feats[feats.year == origin + 1].reset_index(drop=True).copy()
    gl = _london_path(london, target, origin, horizon)
    out = []
    last_rel = s.y_rel_lag1.fillna(0.0).to_numpy()
    for h in range(1, horizon + 1):
        if model is None:
            rel = last_rel * decay ** h
        else:
            s["covid"] = 0.0
            rel = model.predict_rows(s)
        g = np.clip(gl[h - 1] + rel, -CLIP, CLIP)
        out.append(pd.DataFrame({"gss_code": s.gss_code, "h": h, "growth": g}))
        if model is not None:
            r = g - gl[h - 1]
            s["gap"] = s.gap.fillna(model.medians.get("gap", 0.0)) + r / 100
            s["y_rel_lag2"], s["y_rel_lag1"] = s.y_rel_lag1, r
    return pd.concat(out, ignore_index=True)


def _band_offsets(q, horizon: int, u: np.ndarray):
    """(n_boroughs, horizon) lo/hi offsets: q[h]*U_b, widths non-decreasing per borough, band holds 0."""
    lo = np.zeros(horizon); hi = np.zeros(horizon)
    if q:
        for h in range(1, horizon + 1):
            lo[h - 1], hi[h - 1] = q.get(h, q[max(q)])
    lo, hi = u[:, None] * lo[None, :], u[:, None] * hi[None, :]
    if q:
        wmax = np.maximum.accumulate(hi - lo, axis=1)
        extra = (wmax - (hi - lo)) / 2
        lo, hi = lo - extra, hi + extra
        # band must contain the point forecast; nested running extremes keep widths non-decreasing
        lo = np.minimum.accumulate(np.minimum(lo, 0.0), axis=1)
        hi = np.maximum.accumulate(np.maximum(hi, 0.0), axis=1)
    return lo, hi


def _assemble(paths: pd.DataFrame, panel: pd.DataFrame, target: str, resid_q,
              cum_q=None, scale=None) -> pd.DataFrame:
    horizon = int(paths.h.max())
    origin = int(panel.year.max())
    p = panel.dropna(subset=[LEVEL_COL[target]]).sort_values("year").groupby("gss_code").tail(1)
    base = p.set_index("gss_code")[LEVEL_COL[target]]
    d = paths[paths.gss_code.isin(base.index)].sort_values(["gss_code", "h"]).copy()
    codes = np.array(sorted(d.gss_code.unique()))
    u = np.ones(len(codes)) if scale is None else np.array([scale.get(g, 1.0) for g in codes], float)
    lo, hi = _band_offsets(resid_q, horizon, u)
    i, j = np.searchsorted(codes, d.gss_code.to_numpy()), d.h.to_numpy() - 1
    d["target"], d["year"] = target, origin + d.h
    d["lo80"], d["hi80"] = d.growth + lo[i, j], d.growth + hi[i, j]
    cum = d.groupby("gss_code").growth.cumsum()
    if cum_q:
        clo_a, chi_a = _band_offsets(cum_q, horizon, u)
        clo, chi = pd.Series(clo_a[i, j], index=d.index), pd.Series(chi_a[i, j], index=d.index)
    else:
        clo = d.assign(o=lo[i, j]).groupby("gss_code").o.cumsum()
        chi = d.assign(o=hi[i, j]).groupby("gss_code").o.cumsum()
    b = d.gss_code.map(base)
    d["level"] = b * np.exp(cum / 100)
    d["level_lo80"] = b * np.exp((cum + clo) / 100)
    d["level_hi80"] = b * np.exp((cum + chi) / 100)
    return d[FORECAST_COLS].reset_index(drop=True)


def forecast(model, feats, panel, london, target, horizon=5, resid_q=None, cum_q=None, scale=None) -> pd.DataFrame:
    origin = int(panel.year.max())
    return _assemble(_roll(model, feats, london, target, origin, horizon), panel, target, resid_q, cum_q, scale)


def baseline_forecast(feats, panel, london, target, horizon=5, resid_q=None, cum_q=None, scale=None) -> pd.DataFrame:
    origin = int(panel.year.max())
    return _assemble(_roll(None, feats, london, target, origin, horizon), panel, target, resid_q, cum_q, scale)


def walk_forward(panel, london, target, origins=range(2019, 2025), horizons=range(1, 6), model="ridge"):
    from src.features import build_features
    feats = build_features(panel, london, target)
    hmax = max(horizons)
    truth = panel[["gss_code", "year", GROWTH_COL[target]]].rename(columns={GROWTH_COL[target]: "y_true"})
    parts, max_train = [], {}
    for o in origins:
        train = feats[(feats.year <= o) & feats.y_rel.notna()]
        if train.empty:
            continue
        max_train[o] = int(train.year.max())
        m = fit(train, target) if model == "ridge" else None
        p = _roll(m, feats, london, target, o, hmax)
        p = p[p.h.isin(list(horizons))].assign(origin=o, year=lambda x: o + x.h)
        parts.append(p.rename(columns={"growth": "y_pred"}).merge(truth, on=["gss_code", "year"], how="left"))
    r = pd.concat(parts, ignore_index=True).dropna(subset=["y_true"])
    r["resid"] = r.y_true - r.y_pred
    r = r[["origin", "h", "gss_code", "y_true", "y_pred", "resid"]].reset_index(drop=True)
    r.attrs["max_train_year"] = max_train
    return r


def residual_quantiles(resid_df: pd.DataFrame) -> dict:
    return {int(h): (float(g.resid.quantile(0.10)), float(g.resid.quantile(0.90)))
            for h, g in resid_df.groupby("h")}


def borough_scale(feats: pd.DataFrame, origin: int, kappa: float = 5.0) -> dict:
    """Shrunk per-borough SD of y_rel over years <= origin, normalised to mean 1 (MATH_SPEC 4.5)."""
    rows = feats[(feats.year <= origin) & feats.y_rel.notna()]
    g = rows.groupby("gss_code").y_rel
    sd_bar = rows.y_rel.std()
    sd_b, n_b = g.std().fillna(sd_bar), g.size()
    w = n_b / (n_b + kappa)
    u = np.sqrt(w * sd_b ** 2 + (1 - w) * sd_bar ** 2)
    return (u / u.mean()).to_dict()


def _cumulate(resid_df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative h-year residuals, keeping only contiguous h = 1..k per (origin, borough)."""
    r = resid_df.sort_values(["origin", "gss_code", "h"]).copy()
    r = r[r.h == r.groupby(["origin", "gss_code"]).cumcount() + 1]
    r["resid"] = r.groupby(["origin", "gss_code"]).resid.cumsum()
    return r


def _scores(r: pd.DataFrame, scales) -> pd.Series:
    if scales is None:
        return r.resid
    u = [scales[o].get(g, 1.0) for o, g in zip(r.origin, r.gss_code)]
    return r.resid / np.array(u, float)


def conformal_quantiles(resid_df: pd.DataFrame, scales=None, alpha: float = 0.2, cumulative: bool = False) -> dict:
    """Split-conformal signed quantiles per h with the finite-sample rank, normalised by U_b."""
    r = _cumulate(resid_df) if cumulative else resid_df.sort_values(["origin", "gss_code", "h"])
    s = _scores(r, scales)
    out = {}
    for h in range(1, int(r.h.max()) + 1):
        v = np.sort(s[(r.h == h).to_numpy()].to_numpy(float))
        n = len(v)
        if n == 0:
            lo, hi = out[h - 1]
            f = np.sqrt(h / (h - 1))
            out[h] = (lo * f, hi * f)
            continue
        k_lo = max(1, int(np.floor((n + 1) * alpha / 2)))
        k_hi = min(n, int(np.ceil((n + 1) * (1 - alpha / 2))))
        out[h] = (float(v[k_lo - 1]), float(v[k_hi - 1]))
    return out


def band_backtest(resid_df: pd.DataFrame, scales, alpha: float = 0.2, gate_h=(1, 2, 3)) -> dict:
    """Hold out each origin with >= 2 earlier ones; calibrate on earlier origins, score on it.
    'new' = conformal with scales; 'v0' = today's residual_quantiles (annual) and their running sum
    (cumulative). Metrics are on the raw quantile band (before the contain-the-point adjustment)."""
    origins = sorted(resid_df.origin.unique())
    acc = {k: {kind: {h: [] for h in gate_h} for kind in ("annual", "cumulative")} for k in ("new", "v0")}
    for o in origins[2:]:
        cal, ev = resid_df[resid_df.origin < o], resid_df[resid_df.origin == o]
        v0a = residual_quantiles(cal)
        run = np.cumsum([v0a.get(h, v0a[max(v0a)]) for h in range(1, max(gate_h) + 1)], axis=0)
        v0c = {h: tuple(run[h - 1]) for h in gate_h}
        for kind, cum in (("annual", False), ("cumulative", True)):
            e = _cumulate(ev) if cum else ev
            u = np.array([scales[o].get(g, 1.0) for g in e.gss_code], float)
            for k, q, uu in (("new", conformal_quantiles(cal, scales, alpha, cum), u),
                             ("v0", v0c if cum else v0a, np.ones(len(e)))):
                for h in gate_h:
                    m = (e.h == h).to_numpy()
                    if not m.any() or h not in q:
                        continue
                    y, lo, hi = e.resid.to_numpy()[m], q[h][0] * uu[m], q[h][1] * uu[m]
                    acc[k][kind][h].append(np.column_stack([y, lo, hi]))
    out = {}
    for k in acc:
        out[k] = {}
        for kind in acc[k]:
            cov, isc, wid = {}, {}, {}
            for h, parts in acc[k][kind].items():
                if not parts:
                    cov[h] = isc[h] = wid[h] = "n/a"
                    continue
                y, lo, hi = np.vstack(parts).T
                cov[h] = float(((lo <= y) & (y <= hi)).mean())
                isc[h] = float(((hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi)).mean())
                wid[h] = float((hi - lo).mean())
            out[k][kind] = {"coverage80": cov, "interval_score": isc, "width": wid}
        out[k]["coverage80"] = out[k]["annual"]["coverage80"]
    return out


def _contrib_frame(gss_code: str, target: str, groups: dict) -> pd.DataFrame:
    return pd.DataFrame([{"gss_code": gss_code, "target": target, "group": k, "contribution": v}
                         for k, v in groups.items()])[CONTRIB_COLS]


def _add_london_and_clip(groups: dict, london: pd.DataFrame, target: str, origin: int) -> dict:
    """Add the London h=1 path and, if the +/-CLIP bound binds, a 'Clip' row, so the rows sum to
    the h=1 growth that forecast()/baseline_forecast() publish (MATH_SPEC 4.6a)."""
    gl = float(_london_path(london, target, origin, 1)[0])
    raw = gl + sum(groups.values())
    groups["London trend"] = gl
    clip = float(np.clip(raw, -CLIP, CLIP)) - raw
    if clip != 0.0:
        groups["Clip"] = clip
    return groups


def contributions(model: RelModel, feats: pd.DataFrame, gss_code: str, london=None) -> pd.DataFrame:
    """Exact linear SHAP (beta_z * z) grouped by GROUPS, plus the borough effect. With `london`,
    the intercept joins the borough effect and a London trend row is added, so the rows sum to
    the h=1 forecast; without it the output is the legacy relative-only breakdown."""
    row = feats[feats.gss_code == gss_code].sort_values("year").tail(1)
    if london is not None:
        row = row.assign(covid=0.0)                     # forecasts always set covid = 0 (as in _roll)
    z = model._z(row)[0] * model.coef_z
    groups: dict = {}
    for f, v in zip(model.features, z):
        groups[GROUPS[f]] = groups.get(GROUPS[f], 0.0) + float(v)
    groups["Borough effect"] = float(dict(zip(model.boroughs, model.fe)).get(gss_code, 0.0))
    if london is not None:
        groups["Borough effect"] += model.intercept_
        groups = _add_london_and_clip(groups, london, model.target, int(row.year.iloc[0]) - 1)
    return _contrib_frame(gss_code, model.target, groups)


def baseline_contributions(feats: pd.DataFrame, london: pd.DataFrame, target: str, gss_code: str,
                           decay: float = BASELINE_DECAY) -> pd.DataFrame:
    """h=1 breakdown of the baseline forecast: decayed momentum + London trend (+ Clip)."""
    row = feats[feats.gss_code == gss_code].sort_values("year").tail(1)
    rel = float(np.nan_to_num(row.y_rel_lag1.iloc[0])) * decay
    groups = _add_london_and_clip({"Momentum": rel}, london, target, int(row.year.iloc[0]) - 1)
    return _contrib_frame(gss_code, target, groups)
