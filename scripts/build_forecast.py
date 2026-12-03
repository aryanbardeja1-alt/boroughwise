"""panel -> data/forecast.parquet, data/contrib.parquet, data/backtest.json (Task 5)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_london, load_panel  # noqa: E402
from src.features import build_features  # noqa: E402
from src.model import (band_backtest, baseline_contributions, baseline_forecast,  # noqa: E402
                       borough_scale, conformal_quantiles, contributions, fit, forecast,
                       residual_quantiles, walk_forward)
from src.schema import CONTRIB_COLS, FORECAST_COLS  # noqa: E402

DATA = ROOT / "data"


def build_target(panel, london, target):
    ridge = walk_forward(panel, london, target, model="ridge")
    base = walk_forward(panel, london, target, model="baseline")
    fold_mae = lambda r: r.groupby("origin").resid.apply(lambda s: s.abs().mean())
    rf, bf = fold_mae(ridge), fold_mae(base)
    folds_won = int((rf < bf.reindex(rf.index)).sum())
    folds = len(rf)
    ridge_mae, baseline_mae = float(ridge.resid.abs().mean()), float(base.resid.abs().mean())
    use_ridge = ridge_mae < baseline_mae and folds_won * 3 >= folds * 2

    feats = build_features(panel, london, target)
    train = feats[feats.y_rel.notna()]
    r = ridge if use_ridge else base
    scales = {o: borough_scale(feats, o) for o in sorted(r.origin.unique())}
    bands = band_backtest(r, scales)
    # bands gate (MATH_SPEC 5.4): conformal ships only if, at every gated h, held-out coverage is in
    # [0.70, 0.90] and its interval score is no worse than today's bands; otherwise today's bands ship
    ok = all(0.70 <= bands["new"][k]["coverage80"][h] <= 0.90
             and bands["new"][k]["interval_score"][h] <= bands["v0"][k]["interval_score"][h]
             for k in ("annual", "cumulative") for h in bands["new"][k]["coverage80"])
    if ok:
        q, cq = conformal_quantiles(r, scales), conformal_quantiles(r, scales, cumulative=True)
        sc = borough_scale(feats, int(panel.year.max()))
    else:
        q, cq, sc = residual_quantiles(r), None, None
    if use_ridge:
        model = fit(train, target)
        fc = forecast(model, feats, panel, london, target, 5, q, cum_q=cq, scale=sc)
        contrib = pd.concat([contributions(model, feats, g, london=london)
                             for g in sorted(panel.gss_code.unique())])
    else:
        fc = baseline_forecast(feats, panel, london, target, 5, q, cum_q=cq, scale=sc)
        contrib = pd.concat([baseline_contributions(feats, london, target, g)
                             for g in sorted(panel.gss_code.unique())])
    stats = {"ridge_mae": ridge_mae, "baseline_mae": baseline_mae, "folds_won": folds_won,
             "folds": folds, "model": "ridge" if use_ridge else "baseline",
             "bands": {"bands_method": "conformal" if ok else "v0", "gated_h": [1, 2, 3],
                       "new": {k: bands["new"][k] for k in ("annual", "cumulative")},
                       "v0": {k: bands["v0"][k] for k in ("annual", "cumulative")}}}
    return fc[FORECAST_COLS], contrib, stats


def main():
    panel, london = load_panel(), load_london()
    fcs, contribs, bt = [], [], {}
    for target in ("rent", "price"):
        fc, contrib, bt[target] = build_target(panel, london, target)
        fcs.append(fc)
        contribs.append(contrib)
    pd.concat(fcs, ignore_index=True).to_parquet(DATA / "forecast.parquet", index=False)
    pd.concat(contribs, ignore_index=True)[CONTRIB_COLS].to_parquet(DATA / "contrib.parquet", index=False)
    (DATA / "backtest.json").write_text(json.dumps(bt, indent=2))
    print(json.dumps(bt, indent=2))


if __name__ == "__main__":
    main()
