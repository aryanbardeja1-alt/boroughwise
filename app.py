import json
from pathlib import Path

import numpy as np
import streamlit as st

from src import data
from src.finance import breakeven_year, recommend, rent_vs_buy, score
from src.plots import SCENARIOS, apply_scenarios, contrib_fig, history_fig, map_fig, rvb_fig
from src.schema import FOOTER, SCORE_COLS, Profile

USE_SYNTHETIC = not Path("data/forecast.parquet").exists()

st.set_page_config(page_title="Fix London: Where should I live?", layout="wide")


@st.cache_data
def get_panel_london():
    if USE_SYNTHETIC:
        from tests.fixtures.synthetic import make_synthetic_panel
        return make_synthetic_panel(0)
    return data.load_panel(), data.load_london()


@st.cache_data
def get_forecast(panel):
    if USE_SYNTHETIC:
        from tests.fixtures.synthetic import flat_forecast
        return flat_forecast(panel, 3.0, 5)
    return data.load_forecast()


@st.cache_data
def get_geojson():
    return data.load_geojson()


@st.cache_data
def get_backtest():
    p = Path("data/backtest.json")
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data
def get_contrib():
    return data.load_contrib() if Path("data/contrib.parquet").exists() else None


panel, london = get_panel_london()
base_forecast = get_forecast(panel)
geojson = get_geojson()
contrib = get_contrib()
backtest = get_backtest()
names = panel.drop_duplicates("gss_code").set_index("gss_code")["borough"].to_dict()

st.title("Fix London: Where should I live?")
if USE_SYNTHETIC:
    st.warning("Demo mode: synthetic data and a flat 3% forecast. Real forecasts have not been built yet.")

with st.sidebar:
    st.header("Your profile")
    with st.form("profile"):
        income = st.number_input("Gross annual income (£)", min_value=1, value=38_000, step=1000, key="income")
        savings = st.number_input("Savings (£)", min_value=0, value=15_000, step=1000, key="savings")
        outgoings = st.number_input("Monthly outgoings (£)", min_value=0, value=1200, step=50, key="outgoings")
        ftb = st.checkbox("First-time buyer", value=True, key="ftb")
        owns_home = st.checkbox("I already own a home", value=False, key="owns_home")
        tax_band = st.selectbox("Tax band", ["basic", "higher", "additional"], key="tax_band")
        goal = st.selectbox("Goal", ["live", "let", "rent", "any"], key="goal")
        horizon = st.slider("Horizon (years)", 1, 5, 5, key="horizon")
        flatsharers = st.slider("Flatsharers", 1, 4, 1, key="flatsharers")
        st.form_submit_button("Find my borough")
    st.subheader("Policy scenarios")
    dlr = st.checkbox(SCENARIOS["dlr"][0], key="scn_dlr")
    bakerloo = st.checkbox(SCENARIOS["bakerloo"][0], key="scn_bakerloo")
    st.caption("Scenarios add +1.0 pp a year to price growth in affected boroughs. "
               "They are not part of the trained model.")

profile = Profile(float(income), float(savings), float(outgoings), bool(ftb), bool(owns_home),
                  tax_band, goal, int(horizon), int(flatsharers))
forecast = apply_scenarios(base_forecast, dlr, bakerloo)
scored = score(profile, data.latest(panel), forecast)
rec, why = recommend(profile, scored)
top = scored.iloc[0]

any_ok = bool(scored["affordable"].any())
pct = lambda v: f"{v:+.1f}%"
growth = f"{pct(top['price_growth_5y'])} price growth over 5 yrs (80% band {top['lo80_5y']:.1f}% to {top['hi80_5y']:.1f}%)"
label = "Top borough" if any_ok else "Closest to affordable"
banner = (f"### Verdict: {rec.upper()}\n\n{why}\n\n"
          f"**{label}: {top['borough']}**, {growth}.")
(st.success if rec != "keep renting" else st.warning)(banner)
c1, c2, c3 = st.columns(3)
c1.metric("Recommendation", rec)
c2.metric("Deposit gap" if not any_ok else "Max price", f"£{top['deposit_gap']:,.0f}" if not any_ok else f"£{top['max_price']:,.0f}")
c3.metric("5-yr price growth", pct(top["price_growth_5y"]))

tab_map, tab_rank, tab_bor, tab_rvb = st.tabs(["Map", "Ranking", "Borough", "Rent vs Buy"])

shown = scored.copy()
shown.attrs = {}  # score() attrs hold -inf; pyarrow puts attrs into Arrow metadata, which the browser can't JSON-parse
shown["fit_score"] = shown["fit_score"].replace([np.inf, -np.inf], np.nan)
shown = shown.assign(_k=shown["affordable"].astype(bool)).sort_values(
    ["_k", "fit_score", "deposit_gap"], ascending=[False, False, True]).drop(columns="_k")

with tab_map:
    col = st.radio("Colour by", ["fit_score", "price_growth_5y", "rent_growth_5y"], horizontal=True, key="map_col")
    event = st.plotly_chart(map_fig(shown, geojson, col), on_select="rerun", key="map", width="stretch")
    pts = (event.selection.points if event and event.selection else [])
    if pts:
        code = (pts[0].get("customdata") or [pts[0].get("location")])[0]
        if code in set(scored.gss_code) and st.session_state.get("_map_sel") != code:
            st.session_state["_map_sel"] = code
            st.session_state["borough"] = code
    st.caption("Grey: City of London, insufficient data. Pink: not affordable on your finances. Click a borough to open it.")

with tab_rank:
    st.caption("Affordable boroughs first. Deposit gap is the extra cash needed to buy." if any_ok else
               "No borough is affordable to buy: ranked by smallest deposit gap.")
    st.dataframe(
        shown[SCORE_COLS].replace([np.inf, -np.inf], np.nan), hide_index=True, width="stretch",
        column_config={
            "price": st.column_config.NumberColumn("Avg price", format="£%d"),
            "rent_pcm": st.column_config.NumberColumn("Rent pcm", format="£%d"),
            "max_price": st.column_config.NumberColumn("Max price", format="£%d"),
            "deposit_gap": st.column_config.NumberColumn("Deposit gap", format="£%d"),
            "rent_share_of_income": st.column_config.NumberColumn("Rent / income", format="%.0f%%"),
            "affordable": st.column_config.CheckboxColumn("Affordable"),
            "gross_yield": st.column_config.NumberColumn("Gross yield", format="%.1f%%"),
            "net_yield": st.column_config.NumberColumn("Net yield", format="%.1f%%"),
            "price_growth_5y": st.column_config.NumberColumn("Price growth 5y", format="%.1f%%"),
            "rent_growth_5y": st.column_config.NumberColumn("Rent growth 5y", format="%.1f%%"),
            "lo80_5y": st.column_config.NumberColumn("Low 80%", format="%.1f%%"),
            "hi80_5y": st.column_config.NumberColumn("High 80%", format="%.1f%%"),
            "fit_score": st.column_config.NumberColumn("Fit score", format="%.2f", help="Blank = not affordable"),
        })

codes = list(scored.gss_code)
with tab_bor:
    sel = st.selectbox("Borough", codes, format_func=lambda c: names.get(c, c), key="borough")
    a, b = st.columns(2)
    a.plotly_chart(history_fig(panel, forecast, sel, "rent"), width="stretch")
    b.plotly_chart(history_fig(panel, forecast, sel, "price"), width="stretch")
    t = st.radio("Driver breakdown for", ["price", "rent"], horizontal=True, key="contrib_target")
    cs = contrib[(contrib.gss_code == sel) & (contrib.target == t)] if contrib is not None else None
    if cs is not None and len(cs):
        st.plotly_chart(contrib_fig(cs), width="stretch")
    else:
        st.caption(f"No driver breakdown for {t}: the {t} forecast uses the baseline model (no contributions).")
    for tg in ("price", "rent"):
        bt = backtest.get(tg)
        if bt:
            st.caption(f"{tg.capitalize()} backtest MAE {bt['ridge_mae']:.1f} pp vs baseline {bt['baseline_mae']:.1f} pp "
                       f"({bt['folds_won']}/{bt['folds']} folds)")

with tab_rvb:
    row = scored[scored.gss_code == st.session_state.get("borough", codes[0])]
    row = (row if len(row) else scored).iloc[0]
    rvb = rent_vs_buy(profile, row, forecast)
    st.caption(f"Comparing renting vs buying in {row['borough']} (pick another in the Borough tab or on the map).")
    st.plotly_chart(rvb_fig(rvb), width="stretch")
    be = breakeven_year(rvb)
    st.caption(f"{row['borough']}: " + (f"buying breaks even in year {be}." if be is not None
               else "buying does not break even within the horizon."))

st.caption(FOOTER)
