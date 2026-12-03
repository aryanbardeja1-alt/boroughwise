# Fix London: Borough Rent Forecaster & Housing Advisor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Tasks 1–4 are independent and are built to be **dispatched to four subagents in parallel** (superpowers:dispatching-parallel-agents). See the Subagent Dispatch Map.

**Goal:** A Streamlit app that forecasts rent and house-price growth 1–5 years ahead for every London borough. It turns the user's own finances into a ranked list of boroughs to **live in (buy)**, **let out (buy-to-let)** or **keep renting / flatshare in**.

**Architecture:** An offline pipeline builds a borough × year panel (`data/panel.parquet`) from official CSVs. A ridge regression with borough fixed effects forecasts each borough's growth *relative to London*, and a London-wide AR(1) path is added back on top. A pure-Python finance engine (SDLT, LTI, BTL stress test, yields, rent-vs-buy) scores the boroughs against a user `Profile`. Streamlit renders a map, a ranking, a borough drill-down and a rent-vs-buy view.

**Tech Stack:** Python 3.11, pandas, pyarrow, numpy, scikit-learn (RidgeCV), plotly ≥ 6.1 (`px.choropleth_map`), streamlit ≥ 1.60, pytest. Deploy on Streamlit Community Cloud.

**Spec:** The "Spec" section below. Event: UCL Entrepreneurs *Hack Sprint: Fix London*, Thu 3 Dec 2026, 6–8pm, track **Home: renting & flatshares**, teams of up to 4.

---

## Spec (condensed, decided)

1. **Coverage:** all 33 London boroughs (GSS `E09000001`–`E09000033`). ONS PIPR has **no City of London series**, so City is shown greyed on the map as "insufficient data" and excluded from forecasts and rankings.
2. **Targets:** annual growth `100·Δlog(annual mean)` of (a) private rent (ONS PIPR, 2015→) and (b) house price (HM Land Registry UK HPI). Horizons h = 1…5 years.
3. **Drivers (features):** momentum, mean reversion, demographic change, safety, industry/economy, supply and affordability, government plans (dated switches), plus London macro (Bank Rate) in the London-level model only. Full list in Task 2.
4. **Uncertainty:** an 80% interval for each horizon, taken from walk-forward backtest residual quantiles.
5. **Explainability:** per-borough feature contributions (β·z) grouped into Momentum / Demographics / Safety / Economy / Supply / Policy.
6. **User inputs:** gross income, savings, monthly outgoings, first-time buyer (y/n), already owns a home (y/n), tax band (basic/higher/additional), goal (`live` / `let` / `rent` / `any`), horizon (1–5 yrs), flatsharers (1–4).
7. **Outputs:** a map coloured by fit score or forecast growth; a ranked table (affordable?, max price, gross/net yield, 5-yr growth with 80% band, fit score); a borough drill-down (history + forecast fan + contributions); rent-vs-buy cumulative cost with break-even year; a one-line recommendation (`buy to live` / `buy to let` / `keep renting`) with its reason.
8. **Honesty:** the app shows "Not financial advice. Forecasts are borough averages, not individual homes." on every page.

## Global Constraints

- Python 3.11; `requirements.txt` = `streamlit>=1.60, plotly>=6.1, pandas, pyarrow, numpy, scikit-learn, pytest, openpyxl, odfpy`.
- Use `px.choropleth_map` with `map_style="carto-positron"`. Never use `choropleth_mapbox` (removed in plotly 7).
- No network calls at runtime. All data is pre-built into `data/*.parquet` and `data/london_boroughs.geojson`, total < 50 MB.
- Borough key everywhere: `gss_code: str` (e.g. `"E09000007"`). Year key: `year: int`. Growth is always in **percentage points** (`3.2` means +3.2%).
- All finance constants live in `src/constants.py` only (values in Task 3), each with its source URL in a comment.
- Model rows from 2020–2021 get `covid = 1`. Forecasts always set `covid = 0`.
- Feature count ≤ 15. Ridge alpha is chosen by `RidgeCV` inside each fold.
- Footer text exactly: `Not financial advice. Forecasts are borough averages, not individual homes.`

## Review Focus

1. **User can't afford any borough** (e.g. £28k income, £5k savings, goal `live`). Expected: no crash and no empty screen. The recommendation is `keep renting`, and the table shows each borough's **deposit gap £**. Test in Task 3 (`test_recommend_unaffordable_says_rent`).
2. **City of London / missing features.** Expected: excluded from ranking, greyed on map, no NaN in `fit_score`. Test in Task 3 (`test_score_drops_nan_boroughs`) and Task 1 (`test_panel_has_32_forecastable_boroughs`).
3. **Price exactly at a relief threshold** (£300k, £500k, £500,001 for FTB). Expected: FTB relief applies at ≤ £500k and is lost entirely above. Tests in Task 3 (`test_sdlt_*`).
4. **5-year compounding blows up** (momentum feeds back). Expected: each annual growth is clipped to [−15, +15] pp and interval width never shrinks with h. Test in Task 2 (`test_path_clipped_and_intervals_widen`).
5. **Zero or absurd inputs** (income 0, savings > £10m, flatsharers 4). Expected: widgets enforce `min_value`. Finance functions raise `ValueError` on income ≤ 0, and per-person rent = rent / flatsharers. Tests in Task 3 (`test_profile_rejects_zero_income`, `test_flatshare_divides_rent`).

---

## File Structure

```
app.py                         # Streamlit UI only (Task 4)
requirements.txt               # Task 0
src/schema.py                  # FROZEN contract: column lists + Profile dataclass (Task 0)
src/constants.py               # finance constants with source URLs (Task 3)
src/data.py                    # load_panel(), load_geojson(), load_forecast() (Task 1)
scripts/build_panel.py         # raw CSVs -> data/panel.parquet (Task 1)
src/features.py                # build_features(panel) (Task 2)
src/model.py                   # fit/forecast/walk_forward/contributions (Task 2)
scripts/build_forecast.py      # panel -> data/forecast.parquet + data/contrib.parquet (Task 5)
src/finance.py                 # sdlt, affordability, yields, score, rent_vs_buy, recommend (Task 3)
src/plots.py                   # map_fig, history_fig, contrib_fig, rvb_fig (Task 4)
data/raw/                      # hand-downloaded source files (git-ignored if > 20 MB)
data/panel.parquet, data/forecast.parquet, data/contrib.parquet, data/london_boroughs.geojson
tests/fixtures/synthetic.py    # make_synthetic_panel(seed) for Tasks 2-4 (Task 0)
tests/test_data.py, tests/test_model.py, tests/test_finance.py, tests/test_app.py
```

## Frozen data contract (`src/schema.py`, Task 0)

```python
PANEL_COLS = ["gss_code","borough","year","rent_pcm","rent_growth","price","price_growth",
  "population","share_20_39","net_migration_per_1k","crime_per_1k","median_earnings",
  "jobs_density","business_per_1k","completions_per_1k","affordability_ratio",
  "oa_active","elizabeth_line","covid"]            # one row per (gss_code, year)
LONDON_COLS = ["year","rent_growth","price_growth","bank_rate"]   # London aggregate
FORECAST_COLS = ["gss_code","target","year","h","growth","lo80","hi80","level","level_lo80","level_hi80"]
# target in {"rent","price"}; level = £ rent_pcm or £ price
CONTRIB_COLS = ["gss_code","target","group","contribution"]      # for h=1
SCORE_COLS = ["gss_code","borough","price","rent_pcm","max_price","affordable","deposit_gap",
  "rent_share_of_income","gross_yield","net_yield","price_growth_5y","rent_growth_5y",
  "lo80_5y","hi80_5y","fit_score"]

@dataclass(frozen=True)
class Profile:
    income: float; savings: float; outgoings_pcm: float
    ftb: bool; owns_home: bool; tax_band: Literal["basic","higher","additional"]
    goal: Literal["live","let","rent","any"]; horizon: int; flatsharers: int = 1
```

---

## Subagent Dispatch Map

| Wave | Clock | Who | Tasks | Depends on |
|---|---|---|---|---|
| 0 | 6:00–6:15 | Lead (you) | Task 0: scaffold, frozen schema, synthetic fixture, stub deploy | – |
| 1 | 6:15–6:55 | **4 subagents in parallel** | Task 1 Data · Task 2 Model · Task 3 Finance · Task 4 UI | Task 0 only |
| 2 | 6:55–7:25 | Lead + 1 reviewer subagent | Task 5: integrate real data → forecast parquet → UI | 1–4 |
| 3 | 7:25–7:40 | 1 subagent | Task 6 (stretch): rent-vs-buy tab + contribution chart polish | 5 |
| 4 | 7:40–7:50 | Lead | Task 7: verification, redeploy, pitch | all |

Wave-1 agents work only against `src/schema.py` and `tests/fixtures/synthetic.py`, so none of them waits for real data. Each one owns exactly the files in its task and touches nothing else, which means no merge conflicts.

**Dispatch prompt template (one per Wave-1 agent):**
> You are implementing Task N of `docs/superpowers/plans/2026-12-03-london-rent-forecaster.md`. Read the Spec, Global Constraints, Frozen data contract and your Task only. Work TDD through the checkbox steps. Modify only the files listed under your Task's **Files**. Import types from `src/schema.py` and never edit it. Use `tests/fixtures/synthetic.py` for test data. Finish with `pytest tests/test_<area>.py -v` green and a commit. Return: files changed, test output, any contract problem you hit (do not work around it, report it).

**Cut order if behind:** (1) map click (keep selectbox) → (2) contribution chart → (3) 80% intervals (point forecast only) → (4) rent-vs-buy tab → (5) ridge model (fall back to `baseline_forecast`). **MVP** = sidebar + map by fit score + ranked table + history/forecast chart.

---

### Task 0: Scaffold, frozen contract, synthetic fixture, stub deploy (Lead, 15 min)

**Files:**
- Create: `requirements.txt`, `src/__init__.py`, `src/schema.py`, `tests/fixtures/synthetic.py`, `app.py` (stub), `.gitignore`
- Test: `tests/test_schema.py`

**Interfaces:**
- Produces: `PANEL_COLS`, `LONDON_COLS`, `FORECAST_COLS`, `CONTRIB_COLS`, `SCORE_COLS`, `Profile` (as in the contract above); `make_synthetic_panel(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]` returning `(panel, london)` with 32 boroughs (`E09000002`…`E09000033`) × years 2015–2025, all `PANEL_COLS`/`LONDON_COLS` present, and `rent_growth` generated as `y_rel[t] = 0.5·y_rel[t-1] + N(0,1)` around a London AR(1) path.

- [ ] **Step 1: Write the failing test**

```python
def test_synthetic_panel_matches_contract():
    panel, london = make_synthetic_panel(0)
    assert list(panel.columns) == PANEL_COLS
    assert list(london.columns) == LONDON_COLS
    assert panel.gss_code.nunique() == 32
    assert not panel.duplicated(["gss_code","year"]).any()
    assert set(panel.year) == set(range(2015, 2026))
```

- [ ] **Step 2: Run** `pytest tests/test_schema.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** `src/schema.py` exactly as the contract, and `make_synthetic_panel` with `np.random.default_rng(seed)`. Write `app.py` as a 5-line stub (`st.title("Fix London: Where should I live?")` + the footer string).
- [ ] **Step 4: Run** `pytest tests/test_schema.py -v`. Expected: PASS.
- [ ] **Step 5: Push and deploy stub.** Create a public GitHub repo, then go to share.streamlit.io → New app → `app.py`, Python 3.11. Expected: the stub URL loads. Paste the URL into the team chat.
- [ ] **Step 6: Commit** `git add -A && git commit -m "chore: scaffold, frozen schema, synthetic fixture"`

---

### Task 1: Data pipeline (Subagent A, Wave 1)

**Files:**
- Create: `scripts/build_panel.py`, `src/data.py`, `data/london_boroughs.geojson`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `PANEL_COLS`, `LONDON_COLS` from `src/schema.py`
- Produces: `load_panel() -> pd.DataFrame` (PANEL_COLS), `load_london() -> pd.DataFrame` (LONDON_COLS), `load_geojson() -> dict` (33 features, `properties.LAD13CD`), `load_forecast() -> pd.DataFrame` (FORECAST_COLS; reads `data/forecast.parquet`), `load_contrib() -> pd.DataFrame`, `latest(panel) -> pd.DataFrame` (one row per borough: the most recent year with non-null `rent_pcm` and `price`; this is the `panel_latest` that `finance.score` consumes). All wrapped in `@st.cache_data` at call sites in `app.py`, not here.

**Sources:** see the Data Sources table at the end of this plan. Download into `data/raw/` by hand first (≈5 min). Then:

- [ ] **Step 1: Write failing tests**

```python
def test_panel_has_32_forecastable_boroughs():
    p = load_panel()
    assert p.gss_code.str.match(r"^E090000(0[2-9]|[12]\d|3[0-3])$").all()
    assert p.gss_code.nunique() == 32          # City of London (E09000001) excluded
def test_panel_unique_and_typed():
    p = load_panel()
    assert list(p.columns) == PANEL_COLS
    assert not p.duplicated(["gss_code","year"]).any()
    assert p.year.dtype.kind == "i"
def test_growth_plausible():
    p = load_panel().dropna(subset=["rent_growth"])
    assert p.rent_growth.between(-30, 30).all() and p.price_growth.dropna().between(-30, 40).all()
def test_covid_flag():
    p = load_panel(); assert set(p.loc[p.covid == 1, "year"]) == {2020, 2021}
def test_geojson_33_boroughs():
    g = load_geojson()
    assert len(g["features"]) == 33
    assert {f["properties"]["LAD13CD"] for f in g["features"]} == {f"E09{n:06d}" for n in range(1, 34)}
```

- [ ] **Step 2: Run** `pytest tests/test_data.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `scripts/build_panel.py`**, which writes `data/panel.parquet` and `data/london.parquet`. Decisions:
  - Annualise every monthly series as the calendar-year mean, then `growth = 100·Δlog`.
  - Rent from PIPR (£ level + index). **Never splice the old IPHRP series in.**
  - Price from UK HPI `AveragePrice`.
  - Per-capita features use that year's population. Forward-fill annual features to 2025 for at most 2 years, and leave anything older as NaN.
  - `oa_active[t] = 1 if t >= designation_year` from a hand-coded dict in the script (cite the London Plan Opportunity Areas page). `elizabeth_line[t] = 1 if t >= 2022 and borough in {E09000033 Westminster, E09000007 Camden, E09000019 Islington, E09000030 Tower Hamlets, E09000025 Newham, E09000016 Havering, E09000026 Redbridge, E09000009 Ealing, E09000017 Hillingdon, E09000011 Greenwich, E09000006 Bexley, E09000013 Hammersmith & Fulham, E09000001 City}`.
  - Drop `E09000001`.
- [ ] **Step 4: Build GeoJSON.** Download `https://raw.githubusercontent.com/martinjc/UK-GeoJSON/master/json/administrative/eng/lad.json`, keep features whose `LAD13CD` starts with `E09`, and write `data/london_boroughs.geojson` (≈259 KB).
- [ ] **Step 5: Run** `python scripts/build_panel.py && pytest tests/test_data.py -v`. Expected: PASS.
- [ ] **Step 6: Commit** `git add scripts/build_panel.py src/data.py data/*.parquet data/london_boroughs.geojson tests/test_data.py && git commit -m "feat(data): borough panel + geojson"`

---

### Task 2: Features + forecasting model (Subagent B, Wave 1)

**Files:**
- Create: `src/features.py`, `src/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `make_synthetic_panel` (tests), `PANEL_COLS`, `LONDON_COLS`, `FORECAST_COLS`, `CONTRIB_COLS`
- Produces:
  - `build_features(panel: pd.DataFrame, london: pd.DataFrame, target: str) -> pd.DataFrame` with columns `gss_code, year, y_rel` + `FEATURES[target]` (all lagged one year)
  - `baseline_forecast(feats, london, target, horizon=5) -> pd.DataFrame[FORECAST_COLS]`
  - `fit(feats, target) -> RelModel` (holds scaler, RidgeCV, borough FE, feature names)
  - `forecast(model, feats, panel, london, target, horizon=5, resid_q=None) -> pd.DataFrame[FORECAST_COLS]`
  - `walk_forward(panel, london, target, origins=range(2019, 2025), horizons=range(1, 6), model="ridge"|"baseline") -> pd.DataFrame[origin, h, gss_code, y_true, y_pred, resid]`
  - `residual_quantiles(resid_df) -> dict[int, tuple[float, float]]` (10th, 90th pct per h)
  - `contributions(model, feats, gss_code) -> pd.DataFrame[CONTRIB_COLS]`

**Model decisions:**
- `y_rel = growth_borough − growth_London`. The London path is `g_L[t+1] = a + b·g_L[t] + c·Δbank_rate[t]`, fitted by OLS on `london`. For the forecast, hold Bank Rate at its last value (4.00%). The final borough growth is `g_L + ŷ_rel`.
- **Features** (z-scored inside each fold):
  - momentum: `y_rel_lag1`, `y_rel_lag2`, `other_growth_lag1` (price for rent and vice versa)
  - mean reversion: `gap = log(level_b / level_London)`, `log_price_to_rent`
  - demographics: `dlog_population`, `share_20_39`, `net_migration_per_1k`
  - safety: `log_crime_per_1k`, `d_log_crime`
  - economy: `dlog_median_earnings`, `jobs_density`
  - supply: `completions_per_1k_3yr`, `log_affordability_ratio`
  - policy: `oa_active`, `elizabeth_line`
  - `covid`
  - plus borough one-hot fixed effects
- Ridge via `RidgeCV(alphas=np.logspace(-2, 3, 20))`, refit inside every fold. Winsorise the target at the 1st and 99th percentiles of the training fold.
- 5-year path: roll forward one year at a time, feeding predicted `y_rel` into the lags and gap, holding other features at their last value, and setting `covid = 0`. **Clip each annual borough growth to [−15, +15].** `level` compounds from the last observed £ value.
- 80% band: `growth + q10[h]`, `growth + q90[h]` from `residual_quantiles`. Then make the widths non-decreasing in h with `np.maximum.accumulate`.
- Contribution groups: Momentum, Mean reversion, Demographics, Safety, Economy, Supply, Policy, Borough effect. `sum(contributions) + intercept == ŷ_rel` for h = 1.

- [ ] **Step 1: Write failing tests**

```python
def test_features_are_lagged_no_leakage():
    panel, london = make_synthetic_panel(0)
    f = build_features(panel, london, "rent")
    row = f[(f.gss_code == "E09000002") & (f.year == 2020)].iloc[0]
    src = panel.set_index(["gss_code","year"])
    lon = london.set_index("year")
    assert row.y_rel_lag1 == pytest.approx(src.loc[("E09000002",2019),"rent_growth"] - lon.loc[2019,"rent_growth"])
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
def test_path_clipped_and_intervals_widen():
    panel, london = make_synthetic_panel(0)
    fc = forecast(fit(build_features(panel, london, "rent"), "rent"),
                  build_features(panel, london, "rent"), panel, london, "rent", 5, {h: (-2.0*h, 2.0*h) for h in range(1, 6)})
    assert list(fc.columns) == FORECAST_COLS and len(fc) == 32*5 and not fc.isna().any().any()
    assert fc.growth.between(-15, 15).all()
    w = fc.assign(w=fc.hi80 - fc.lo80).pivot(index="gss_code", columns="h", values="w")
    assert (w.diff(axis=1).iloc[:, 1:] >= -1e-9).all().all()
def test_contributions_sum_to_prediction():
    panel, london = make_synthetic_panel(0)
    feats = build_features(panel, london, "rent"); m = fit(feats, "rent")
    c = contributions(m, feats, "E09000002")
    assert c.contribution.sum() + m.intercept_ == pytest.approx(m.predict_rel_h1("E09000002"), abs=1e-6)
```

- [ ] **Step 2: Run** `pytest tests/test_model.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `src/features.py` (groupby `gss_code` + `shift`), then `src/model.py` with the signatures above. `RelModel` exposes `coef_unscaled: dict[str, float]`, `intercept_: float`, `predict_rel_h1(gss_code) -> float`. `walk_forward` stores `attrs["max_train_year"]: dict[int, int]`.
- [ ] **Step 4: Run** `pytest tests/test_model.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -am "feat(model): ridge-FE relative-growth forecaster with walk-forward bands"` (add the new files first).

---

### Task 3: Finance engine (Subagent C, Wave 1)

**Files:**
- Create: `src/constants.py`, `src/finance.py`
- Test: `tests/test_finance.py`

**Interfaces:**
- Consumes: `Profile`, `SCORE_COLS`, `FORECAST_COLS`, `PANEL_COLS`
- Produces:
  - `sdlt(price: float, ftb: bool, additional: bool, non_resident: bool = False) -> float`
  - `max_purchase_price(p: Profile, btl: bool = False) -> float`
  - `monthly_payment(loan: float, rate: float, years: int = 25) -> float`
  - `btl_max_loan(annual_rent: float, tax_band: str) -> float`
  - `gross_yield(annual_rent, price) -> float`, `net_yield(annual_rent, price) -> float`
  - `score(p: Profile, panel_latest: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame[SCORE_COLS]` sorted by `fit_score` desc, NaN-free in `fit_score`
  - `rent_vs_buy(p: Profile, row: pd.Series, forecast: pd.DataFrame) -> pd.DataFrame[year, cum_rent, cum_own_cost, equity, net_own]`
  - `breakeven_year(rvb: pd.DataFrame) -> int | None`
  - `recommend(p: Profile, scored: pd.DataFrame) -> tuple[str, str]` → (`"buy to live"|"buy to let"|"keep renting"`, reason)

**`src/constants.py` values (England, verified 3 Dec 2026; keep source URLs as comments):**
- `SDLT_BANDS = [(125_000, 0.00), (250_000, 0.02), (925_000, 0.05), (1_500_000, 0.10), (inf, 0.12)]`
- `FTB_BANDS = [(300_000, 0.00), (500_000, 0.05)]`, `FTB_MAX_PRICE = 500_000` (relief lost entirely above). Source: gov.uk/stamp-duty-land-tax/residential-property-rates
- `ADDITIONAL_SURCHARGE = 0.05`, `NON_RESIDENT_SURCHARGE = 0.02`
- `LTI_CAP = 4.5` (Bank of England; stretch 5.0 shown as a note only)
- `MAX_LTV_RESI = 0.95`, `MAX_LTV_BTL = 0.75`
- `BANK_RATE = 0.04` (raised 4 Nov 2026)
- `MORTGAGE_RATE_RESI = 0.06` (Moneyfacts 5-yr avg ≈ 6.00%, Nov 2026), `MORTGAGE_RATE_BTL = 0.06`
- `ICR = {"basic": 1.25, "higher": 1.45, "additional": 1.45}`, `BTL_STRESS_RATE = 0.055`
- `PROPERTY_INCOME_TAX = {"basic": 0.24, "higher": 0.44, "additional": 0.49}` (from 6 Apr 2027, Autumn Budget 2026; gov.uk "Income Tax: changes to tax rates for property and savings income"). `FINANCE_COST_CREDIT = 0.24` (unverified, flagged in UI tooltip)
- `AGENT_FEE = 0.12`, `VOID_FRACTION = 1/12`, `MAINTENANCE = 0.01` (of price/yr), `INSURANCE = 400`, `BUY_FEES = 3_000`
- `OPPORTUNITY_RATE = 0.04`, `RENT_SHARE_MAX = 0.35` (tenant rule of thumb), `LANDLORD_INCOME_MULTIPLE = 30` (income ≥ 30× monthly rent)

**Scoring decisions:**
- `deposit = savings − sdlt − BUY_FEES`. `max_purchase_price` is found by bisection on price over [0, 5e6], requiring both `price − deposit(price) ≤ LTI_CAP·income` and `deposit(price) ≥ (1−MAX_LTV)·price`. For BTL, `additional = True` and the loan is capped by `btl_max_loan` on the borough rent, so `max_purchase_price(p, btl=True)` uses `LTI` only as a sanity cap.
- Rent per person = `rent_pcm / flatsharers`; `rent_share_of_income = 12·rent_pp / income`.
- `fit_score` (z-scores across feasible boroughs; infeasible → still listed, `affordable=False`, `fit_score = -inf`, which is sorted last and displayed as "—"):
  - live: `z(price_growth_5y) − z(price/max_price) − 0.5·z(hi80_5y − lo80_5y)`; feasible iff `price ≤ max_price`
  - let: `z(net_yield) + z(price_growth_5y) − 0.5·z(band width)`; feasible iff `price ≤ max_purchase_price(p, btl=True)`
  - rent: `−z(rent_share_of_income) − z(rent_growth_5y)`; feasible iff `rent_share_of_income ≤ RENT_SHARE_MAX`
  - any: max of the three per borough
- `recommend`:
  - If no borough is feasible for `live`/`let`, return `keep renting` with a reason naming the smallest `deposit_gap`.
  - If `goal == any`, pick the goal whose top feasible score is highest.
  - If `owns_home`, `live` uses `additional = True`.
- `rent_vs_buy` (yearly, 1…horizon, on the borough's average price):
  - `cum_rent` grows by the rent forecast.
  - `cum_own_cost = upfront (sdlt + fees) + Σ(interest + maintenance + insurance + deposit·OPPORTUNITY_RATE)`
  - `equity = price_t − loan_balance_t`
  - `net_own = equity − deposit − cum_own_cost`
  - `breakeven_year` = first year `net_own > −cum_rent`, else `None`.

- [ ] **Step 1: Write failing tests**

```python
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
    with pytest.raises(ValueError): max_purchase_price(Profile(0, 10_000, 0, True, False, "basic", "live", 5))
def test_flatshare_divides_rent():
    s1, s4 = (score(Profile(40_000, 5_000, 0, True, False, "basic", "rent", 5, k), *_fixture()) for k in (1, 4))
    assert s4.rent_share_of_income.iloc[0] == pytest.approx(s1.set_index("gss_code").loc[s4.gss_code.iloc[0]].rent_share_of_income / 4)
def test_score_drops_nan_boroughs():
    s = score(Profile(60_000, 80_000, 0, True, False, "basic", "live", 5), *_fixture(with_nan_row=True))
    assert list(s.columns) == SCORE_COLS and not s.fit_score.isna().any()
def test_recommend_unaffordable_says_rent():
    p = Profile(28_000, 5_000, 1_200, True, False, "basic", "live", 5)
    rec, why = recommend(p, score(p, *_fixture()))
    assert rec == "keep renting" and "£" in why
def test_rent_vs_buy_shape_and_first_year_rent():
    p = Profile(70_000, 90_000, 0, True, False, "basic", "live", 5)
    panel_latest, fc = _fixture(); row = panel_latest.iloc[0]
    r = rent_vs_buy(p, row, fc)
    assert len(r) == 5 and r.cum_rent.iloc[0] == pytest.approx(12 * row.rent_pcm * (1 + fc.query("gss_code == @row.gss_code and target == 'rent' and h == 1").growth.iloc[0] / 100))
```
`_fixture(with_nan_row=False)` (in the test file) returns `(panel_latest, forecast)` for 3 boroughs with prices £350k / £550k / £900k, rents £1,600 / £2,000 / £2,800 pcm, and flat 3% growth with ±2·h bands. `with_nan_row` adds a 4th borough with `price = NaN`.

- [ ] **Step 2: Run** `pytest tests/test_finance.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `src/constants.py` then `src/finance.py` with the signatures and decisions above. `max_purchase_price` raises `ValueError("income must be > 0")` when `income <= 0`.
- [ ] **Step 4: Run** `pytest tests/test_finance.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `git add src/constants.py src/finance.py tests/test_finance.py && git commit -m "feat(finance): SDLT, affordability, BTL ICR, yields, scoring, rent-vs-buy"`

---

### Task 4: UI shell on synthetic data (Subagent D, Wave 1)

**Files:**
- Create: `src/plots.py`; Modify: `app.py`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `load_*` from `src/data.py`, `score`/`rent_vs_buy`/`breakeven_year`/`recommend` from `src/finance.py`, `Profile`. Until Wave 2 these come from stubs: `app.py` reads `USE_SYNTHETIC = not Path("data/forecast.parquet").exists()` and, when true, builds data from `make_synthetic_panel` plus a flat 3% forecast.
- Produces: `map_fig(scored: pd.DataFrame, geojson: dict, col: str) -> go.Figure`, `history_fig(panel, forecast, gss_code, target) -> go.Figure` (history line + forecast line + 80% fan), `contrib_fig(contrib: pd.DataFrame) -> go.Figure` (horizontal bar, sorted), `rvb_fig(rvb: pd.DataFrame) -> go.Figure`.

**Layout decisions:**
- **Sidebar:** `st.form("profile")` with `number_input` for income (min 1, step 1000), savings (min 0), outgoings, `checkbox` FTB / owns home, `selectbox` tax band and goal, `slider` horizon 1–5 and flatsharers 1–4. The submit button reads "Find my borough".
- **Top banner:** `st.metric` row showing the recommendation, reason, top borough and its 5-yr growth (lo–hi).
- **Tabs:** `["Map", "Ranking", "Borough", "Rent vs Buy"]`.
  - **Map:** `px.choropleth_map(geojson=..., featureidkey="properties.LAD13CD", locations="gss_code", color=col, map_style="carto-positron", center={"lat": 51.49, "lon": -0.11}, zoom=8.6, custom_data=["gss_code"])`. City of London is drawn in grey with hover "insufficient data". `on_select="rerun"` sets the borough selectbox default, and the selectbox stays authoritative.
  - **Ranking:** `st.dataframe` of `SCORE_COLS`, with £ and % column_config.
  - **Borough:** selectbox, `history_fig` for rent and price, `contrib_fig`.
  - **Rent vs Buy:** `rvb_fig` plus a break-even caption.
- **Caching:** `@st.cache_data` on loaders.
- **Footer:** the exact footer text.

- [ ] **Step 1: Write failing tests**

```python
from streamlit.testing.v1 import AppTest
def test_app_runs_without_exception():
    at = AppTest.from_file("app.py", default_timeout=30).run()
    assert not at.exception
    assert any("Not financial advice" in m.value for m in at.caption) or any("Not financial advice" in m.value for m in at.markdown)
def test_unaffordable_profile_shows_keep_renting():
    at = AppTest.from_file("app.py", default_timeout=30).run()
    at.number_input(key="income").set_value(28_000); at.number_input(key="savings").set_value(5_000)
    at.button[0].click().run()
    assert not at.exception and any("keep renting" in str(m.value).lower() for m in at.metric)
def test_map_fig_has_33_locations():
    from src.plots import map_fig
    # build via fixture with 32 scored + City grey layer
    assert len(map_fig(_scored_fixture(), _geo_fixture(), "fit_score").data[0].locations) >= 32
```

`_scored_fixture()` returns a `SCORE_COLS` frame for the 32 synthetic boroughs with `fit_score = range(32)`. `_geo_fixture()` returns `load_geojson()` if the file exists, else a minimal FeatureCollection of 33 dummy square polygons whose `LAD13CD` = `E09000001`…`E09000033`.

- [ ] **Step 2: Run** `pytest tests/test_app.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `src/plots.py` and `app.py`. Give widgets the keys `income`, `savings`, `outgoings`, `ftb`, `owns_home`, `tax_band`, `goal`, `horizon`, `flatsharers`, `borough`.
- [ ] **Step 4: Run** `pytest tests/test_app.py -v && streamlit run app.py`. Expected: tests PASS, and the app opens with a coloured map.
- [ ] **Step 5: Commit** `git add app.py src/plots.py tests/test_app.py && git commit -m "feat(ui): sidebar, map, ranking, drill-down, rent-vs-buy tabs"`

---

### Task 5: Integration on real data (Lead, Wave 2)

**Files:**
- Create: `scripts/build_forecast.py`; Modify: nothing else unless a contract bug is found (then fix in the owning file + its test)
- Test: `tests/test_integration.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `data/forecast.parquet` (FORECAST_COLS, both targets, 32 boroughs × 5 h), `data/contrib.parquet`, `data/backtest.json` (`{"rent": {"ridge_mae": float, "baseline_mae": float, "folds_won": int, "folds": int}, "price": {...}}`).

- [ ] **Step 1: Write failing test**

```python
def test_forecast_artifacts_complete():
    fc = pd.read_parquet("data/forecast.parquet")
    assert list(fc.columns) == FORECAST_COLS
    assert len(fc) == 2 * 32 * 5 and not fc.isna().any().any()
    bt = json.load(open("data/backtest.json"))
    assert {"rent", "price"} <= bt.keys()
```

- [ ] **Step 2: Run** `pytest tests/test_integration.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `scripts/build_forecast.py`. For each target:
  - Run `walk_forward` with ridge and with the baseline. Use ridge only if its MAE is lower **and** it wins ≥ 2/3 of folds; otherwise ship `baseline_forecast`.
  - Compute `residual_quantiles` from the chosen model and run `forecast`.
  - Write the parquet files and `backtest.json`.
- [ ] **Step 4: Run** `python scripts/build_forecast.py && pytest -v`. Expected: all PASS, and `backtest.json` printed.
- [ ] **Step 5: Smoke test the real app.** Run `streamlit run app.py` with the demo persona (£38k, £15k savings, FTB, goal live, 5 yrs). Expected: the banner says "keep renting" or names a borough, the map is coloured, and there are no tracebacks.
- [ ] **Step 6: Commit and redeploy** `git add scripts/build_forecast.py data/ tests/test_integration.py && git commit -m "feat: real-data forecasts wired into app" && git push`

---

### Task 6 (stretch): Explainability + rent-vs-buy polish (Subagent, Wave 3)

**Files:** Modify: `src/plots.py`, `app.py` (Borough + Rent vs Buy tabs only). Test: `tests/test_app.py`.

- [ ] **Step 1: Write failing test** `test_borough_tab_shows_backtest_mae`. After running the app, some `st.caption` contains `"Backtest MAE"`.
- [ ] **Step 2: Run** the test. Expected: FAIL.
- [ ] **Step 3: Implement.** In the Borough tab add a caption: `Backtest MAE {ridge_mae:.1f} pp vs baseline {baseline_mae:.1f} pp ({folds_won}/{folds} folds)`. Colour `contrib_fig` bars green/red by sign. Add a vertical line in `rvb_fig` at the break-even year.
- [ ] **Step 4: Run** `pytest tests/test_app.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -am "feat(ui): backtest honesty caption, signed contributions, break-even marker"`

---

### Task 7: Verify, deploy, pitch (Lead, 7:40–7:50)

- [ ] **Step 1:** `pytest -v`. Expected: all green. Paste the summary line into the team chat.
- [ ] **Step 2:** `git push`. Expected: the Streamlit Cloud URL shows the new build. Open it on a phone too.
- [ ] **Step 3:** Record a 60-second screen capture of the demo as a backup.
- [ ] **Step 4: Pitch (3 beats, ≤ 3 min).**
  1. **Problem.** Londoners pick where to rent or buy blind: rents keep rising, and the Renters' Rights Act changed the rules on 1 May 2026.
  2. **Live persona.** £38k, £15k saved, first-time buyer, 2 flatmates. The map recolours and the banner gives the verdict with the reason. Click the top borough to show its forecast fan, what drives it, and the backtest MAE vs baseline ("honest about uncertainty").
  3. **Switch goal to "let".** The ranking reorders by net yield after the 2027 property-income tax rates. Close: "One tool turns London's open data into a personal housing decision. It's live now."

---

## Data Sources (Task 1)

Sources were checked on 3 Dec 2026. Download them into `data/raw/` before Task 1 starts. PIPR (18 MB) and MYEB (48 MB) are the slow ones, so start those first.

| Feature group | Panel columns | Source | Format / range | Key | Gotcha |
|---|---|---|---|---|---|
| **Rent (target)** | `rent_pcm`, `rent_growth` | ONS Price Index of Private Rents (PIPR), monthly: [xlsx](https://www.ons.gov.uk/file?uri=/economy/inflationandpriceindices/datasets/priceindexofprivaterentsukmonthlypricestatistics/18november2026/priceindexofprivaterentsukmonthlypricestatistics10.xlsx) | XLSX, Jan 2015 to Oct 2026 | E09 | Has both the index and the £ level. **No City of London.** Replaced IPHRP in Mar 2024, so don't splice the two. Borough series are noisy, so use annual means. |
| **House price** | `price`, `price_growth` | HMLR UK HPI, GLA borough extract: [xlsx](https://data.london.gov.uk/download/2zwx6/70ac0766-8902-4eb5-aab5-01951aaed773/UK%20House%20price%20index.xlsx). Full CSV alternative: `publicdata.landregistry.gov.uk/market-trend-data/house-price-index-data/` | XLSX/CSV, 1995 to Sep 2026 | E09 / `Area_Code` | The CSV filename changes every month. |
| **Demographics** | `population`, `share_20_39`, `net_migration_per_1k` | ONS mid-year estimates MYEB 2011–2025: [xlsx](https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/populationandmigration/populationestimates/datasets/populationestimatesforukenglandandwalesscotlandandnorthernireland/mid2011tomid2025/myebtablesuk20112025.xlsx) | XLSX 48 MB, annual | `ladcode` | Filter to codes starting E09. GLA 2024-based projections (to 2051) are a stretch input for scenarios. |
| **Safety** | `crime_per_1k` | MPS Borough Level Crime on the London Datastore: [recent 24 months](https://data.london.gov.uk/download/exy3m/3xb/MPS%20Borough%20Level%20Crime%20(most%20recent%2024%20months).csv) plus the Historical file (Apr 2010 to Apr 2024) | CSV, wide by month | **Borough name** | Join on name through a name→GSS dict (watch "Kingston upon Thames", "Richmond upon Thames"). There is a recording-system break in Feb 2024, so add a `crime_break` note and use YoY change carefully. |
| **Government plans** | `oa_active`, `elizabeth_line` | Opportunity Areas [shapefile](https://data.london.gov.uk/download/epr7z/e2f069be-1ae6-491d-958a-d29d7155daa7/Opportunity_Areas.zip), hand-coded per borough with designation year. Elizabeth line opened May 2022. London Plan 2021 Table 4.1 housing targets (hand-code) | SHP / HTML | name | Scenario-only (not trained, shown as GUI toggles): DLR Beckton Riverside–Thamesmead (≈£1.7bn approved Nov 2025, powers application early 2027; Newham, Greenwich, Bexley) and the Bakerloo extension (unfunded; Southwark, Lewisham). The draft 2026 London Plan is not adopted. |
| **Industry / jobs** | `median_earnings`, `jobs_density`, `business_per_1k` | GLA earnings by residence (ASHE) [xlsx](https://data.london.gov.uk/download/2z0rk/1686ef1c-b169-442d-8877-e7e49788f668/earnings-residence-borough.xlsx) (2002–2025). ONS UK Business Counts via the Nomis web query tool (NM_141_1) | XLSX / CSV | E09 | The Nomis API blocks bots, so export by hand. Jobs density comes from Nomis too, same session. |
| **Supply** | `completions_per_1k` | MHCLG Live Table 122, net additional dwellings: [page](https://www.gov.uk/government/statistical-data-sets/live-tables-on-net-supply-of-housing) | ODS, 2001/02–2025/26 | E09 | Financial years, so map 2024/25 → 2025. Needs `odfpy`. |
| **Affordability** | `affordability_ratio` | ONS house price to residence-based earnings ratio: [xlsx](https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/housepriceexistingdwellingstoresidencebasedearningsratio/current/aff6ratioofhousepriceexistingtoresidencebasedearnings.xlsx) | XLSX, annual | E09 | Wide by year, so melt it. |
| Static extras (fixed-effect absorbed; GUI context only) | – | PTAL 2015 [csv](https://data.london.gov.uk/download/24rz6/8e520b81-dd06-4ce6-aaa0-972dccf84b57/Borough%20AvPTAI2015.csv), GCSE Attainment 8, green cover 2024 | CSV / XLSX | E09 | Show in the drill-down. Don't train on them. |
| **Boundaries** | – | [martinjc UK-GeoJSON LAD](https://raw.githubusercontent.com/martinjc/UK-GeoJSON/master/json/administrative/eng/lad.json), filtered to `LAD13CD` starting E09 (33 features, tested). Alternative: ONS LAD May 2025 ArcGIS query (`LAD25CD`) | GeoJSON | `LAD13CD` | If you switch to the ONS file, change `featureidkey` to `properties.LAD25CD` in Task 4 and the test in Task 1. |
| **London macro** | `bank_rate` (LONDON_COLS) | Bank of England Bank Rate history (4.00% since 4 Nov 2026). London rent/price growth = the PIPR/HPI "London" rows | CSV | – | Used only in the London AR(1) model. |

Build-time extra dependencies (not needed by the app): `openpyxl`, `odfpy`. Add them to `requirements.txt` anyway, since Streamlit Cloud ignores unused packages at runtime.

---

## Self-Review Notes

- **Spec coverage:**
  - Spec 1 → Tasks 1 and 4 (City greyed)
  - Spec 2–5 → Task 2
  - Spec 6–7 → Tasks 3 and 4
  - Spec 8 → Global Constraints + Task 4 test
  - Government plans → `oa_active` / `elizabeth_line` dated switches (Task 1) feeding the Policy group (Task 2)
  - Industry → `jobs_density`, `median_earnings`, `business_per_1k`
  - Safety → `crime_per_1k`
  - Demographics → population, age share, migration
- **Known limits to state at the demo:**
  - PIPR starts in 2015 (≈10 annual points per borough).
  - Policy effects are associations, not causal.
  - Static designations sit mostly in the borough fixed effect.
  - Model rates use Nov 2026 averages, not a live quote.
