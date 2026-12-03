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


def _assemble(paths: pd.DataFrame, panel: pd.DataFrame, target: str, resid_q) -> pd.DataFrame:
    horizon = int(paths.h.max())
    lo = np.zeros(horizon); hi = np.zeros(horizon)
    if resid_q:
        for h in range(1, horizon + 1):
            lo[h - 1], hi[h - 1] = resid_q.get(h, resid_q[max(resid_q)])
        wmax = np.maximum.accumulate(hi - lo)
        extra = (wmax - (hi - lo)) / 2
        lo, hi = lo - extra, hi + extra
        # band must contain the point forecast; nested running extremes keep widths non-decreasing
        lo, hi = np.minimum.accumulate(np.minimum(lo, 0.0)), np.maximum.accumulate(np.maximum(hi, 0.0))
    origin = int(panel.year.max())
    p = panel.dropna(subset=[LEVEL_COL[target]]).sort_values("year").groupby("gss_code").tail(1)
    base = p.set_index("gss_code")[LEVEL_COL[target]]
    d = paths[paths.gss_code.isin(base.index)].sort_values(["gss_code", "h"]).copy()
    d["target"], d["year"] = target, origin + d.h
    d["lo80"], d["hi80"] = d.growth + lo[d.h - 1], d.growth + hi[d.h - 1]
    cum = d.groupby("gss_code").growth.cumsum()
    clo = d.assign(o=lo[d.h - 1]).groupby("gss_code").o.cumsum()
    chi = d.assign(o=hi[d.h - 1]).groupby("gss_code").o.cumsum()
    b = d.gss_code.map(base)
    d["level"] = b * np.exp(cum / 100)
    d["level_lo80"] = b * np.exp((cum + clo) / 100)
    d["level_hi80"] = b * np.exp((cum + chi) / 100)
    return d[FORECAST_COLS].reset_index(drop=True)


def forecast(model, feats, panel, london, target, horizon=5, resid_q=None) -> pd.DataFrame:
    origin = int(panel.year.max())
    return _assemble(_roll(model, feats, london, target, origin, horizon), panel, target, resid_q)


def baseline_forecast(feats, panel, london, target, horizon=5, resid_q=None) -> pd.DataFrame:
    origin = int(panel.year.max())
    return _assemble(_roll(None, feats, london, target, origin, horizon), panel, target, resid_q)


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


def contributions(model: RelModel, feats: pd.DataFrame, gss_code: str) -> pd.DataFrame:
    row = feats[feats.gss_code == gss_code].sort_values("year").tail(1)
    z = model._z(row)[0] * model.coef_z
    groups: dict = {}
    for f, v in zip(model.features, z):
        groups[GROUPS[f]] = groups.get(GROUPS[f], 0.0) + float(v)
    groups["Borough effect"] = float(dict(zip(model.boroughs, model.fe)).get(gss_code, 0.0))
    return pd.DataFrame([{"gss_code": gss_code, "target": model.target, "group": k, "contribution": v}
                         for k, v in groups.items()])[CONTRIB_COLS]
