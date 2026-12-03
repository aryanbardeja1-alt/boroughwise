# BoroughWise

**Live app: [boroughwise.streamlit.app](https://boroughwise.streamlit.app)**

**Where should I live in London?** BoroughWise forecasts rent and house-price growth 1–5 years ahead for every London borough. It uses your finances to recommend whether to **buy to live**, **keep renting** or (if you opt in) **buy to let**, and in which borough.

Built at the UCL Entrepreneurs *Hack Sprint: Fix London* (3 Dec 2026), Home track.

> Not financial advice. Forecasts are borough averages, not individual homes.

## What it does

- **Your details:** income, savings, outgoings, first-time buyer, existing home, tax band, goal, horizon (1–5 years) and flatmates.
- **Verdict:** buy to live, or keep renting, with the reason and the closest-to-affordable borough (or your deposit gap).
- **Map** of all 33 boroughs, coloured by fit score or forecast growth. City of London is greyed out because there is no official rent series for it.
- **Ranking** of boroughs: price, rent, your max price, deposit gap, rent as a share of income, yields, and 5-year growth with an 80% band.
- **Borough drill-down:** rent and price history with a forecast fan, plus what drives the forecast.
- **Rent vs buy:** cumulative cost of each over your horizon, and the break-even year.
- **Buy-to-let (tick box):** a separate landlord ranking using buy-to-let lending rules: 25% deposit, the lender's rental-cover test and the extra stamp duty on additional homes.
- **What-if scenarios:** DLR Thamesmead and Bakerloo line extensions (+1 pp/yr price growth in the affected boroughs, labelled as scenarios).

## How the forecast works

- **Model.** A London-wide AR(1) trend, plus a ridge regression with borough fixed effects on each borough's growth *relative to London*.
  - **Features:** momentum, mean reversion, demographics, earnings, affordability and policy switches (Opportunity Areas, Elizabeth line).
- **Model choice.** The model is picked per target by a walk-forward backtest. Ridge ships only if it beats a simple baseline on error *and* wins at least 2/3 of the backtest years. Today, price uses ridge and rent uses the baseline.
- **Uncertainty bands.** Taken from backtest residuals. In back-tests, the nominal 80% band caught the real outcome only about half to two-thirds of the time, and the app says so.
- **Explanations.** Additive: the driver bars sum to each borough's 1-year forecast.
- **Further reading.** [`docs/model_maths.pdf`](docs/model_maths.pdf) has the maths. [`MATH_SPEC.md`](MATH_SPEC.md) audits seven automated-valuation papers and sets out the roadmap.

## Run it

Requires Python 3.11+.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The repo ships with the built data (`data/*.parquet`), so the app runs offline straight away.

## Rebuild the data

```bash
python scripts/build_panel.py      # data/raw/* -> data/panel.parquet, data/london.parquet
python scripts/build_forecast.py   # -> data/forecast.parquet, data/contrib.parquet, data/backtest.json
```

## Tests

```bash
python -m pytest -q
```

## Project layout

```
app.py                  Streamlit app
src/schema.py           shared column contract and the Profile dataclass
src/data.py             loaders
src/features.py         lagged model features
src/model.py            forecaster, walk-forward backtest, bands, contributions
src/finance.py          SDLT, affordability, buy-to-let tests, yields, scoring, rent vs buy
src/constants.py        finance constants, each with its source
src/plots.py            map and charts
scripts/                data and forecast builds
data/raw/               source files
tests/                  pytest suite
docs/                   model maths note and build plan
```

## Data sources

| Source | Used for |
|---|---|
| ONS Price Index of Private Rents | rents |
| HM Land Registry UK House Price Index | prices |
| ONS mid-year population estimates | demographics |
| ONS house price to earnings ratio and earnings | affordability, earnings |
| Metropolitan Police borough crime (London Datastore) | crime |
| GLA Opportunity Areas (London Datastore) | policy switches |
| Bank of England Bank Rate | London trend |
| [martinjc/UK-GeoJSON](https://github.com/martinjc/UK-GeoJSON) | borough boundaries |

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

Not available, and left empty: jobs density, business counts, housing completions.

## Limitations

- **Short history.** Only about 10 annual points per borough (the rent index starts in 2015).
- **Associations, not causes.** Policy effects are correlations, not causal estimates.
- **Fixed rates.** Mortgage rates and tax rules are fixed at Nov 2026 values in `src/constants.py`, not live quotes.
