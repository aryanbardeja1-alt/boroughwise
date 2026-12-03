import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import data
from src.finance import breakeven_year, recommend, rent_vs_buy, score
from src.plots import SCENARIOS, apply_scenarios, contrib_fig, history_fig, map_fig, rvb_fig
from src.schema import FOOTER, SCORE_COLS, Profile

USE_SYNTHETIC = not Path("data/forecast.parquet").exists()

st.set_page_config(page_title="BoroughWise: where should I live in London?", layout="wide", initial_sidebar_state="expanded")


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

st.markdown("""<style>
#MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg,#1e3a8a,#0ea5e9); color:#fff; padding: 2.2rem 2rem; border-radius: 16px; margin-bottom: 1rem;}
.hero h1 {color:#fff; margin:0; font-size:2.4rem;} .hero p {font-size:1.1rem; margin:.4rem 0 0; opacity:.95;}
.card {border:1px solid rgba(128,128,128,.3); border-radius:12px; padding:1rem 1.2rem; height:100%;}
.verdict {border-radius:16px; padding:1.4rem 1.6rem; color:#fff; margin-bottom:1rem;}
.verdict h2 {color:#fff; margin:0 0 .3rem; font-size:2rem;} .verdict p {margin:.2rem 0; font-size:1.05rem;}
.good {background: linear-gradient(120deg,#047857,#10b981);} .wait {background: linear-gradient(120deg,#b45309,#f59e0b);}
</style>""", unsafe_allow_html=True)

def maths_note():
    st.caption(FOOTER)
    pdf = Path("docs/model_maths.pdf")
    doc = pdf if pdf.exists() else Path("docs/model_maths.tex")
    if doc.exists():
        st.caption("Want the maths? This note explains the forecasting model and how your answer is worked out.")
        st.download_button("Read the model and decision maths (" + doc.suffix[1:].upper() + ")", doc.read_bytes(),
                           file_name=doc.name, mime="application/pdf" if doc.suffix == ".pdf" else "text/plain")


saved = st.session_state.get("saved") or st.session_state.get("prefill", {})
GOALS = {"live": "Buy a home to live in", "rent": "Keep renting", "any": "Not sure, show me everything"}


# Typical profiles. Income = ONS median full-time earnings 2025 by borough of residence (data/panel.parquet):
# lowest borough (Barking and Dagenham £38,467), middle borough (£45,874), highest (Richmond upon Thames £57,233).
# Savings and outgoings are illustrative. Goal and buy-to-let are deliberately left to the user.
PRESETS = {
    "preset_low": ("Lower income · £38.5k", dict(income=38_500, savings=10_000, outgoings=1_100, tax_band="basic")),
    "preset_mid": ("Middle income · £46k", dict(income=46_000, savings=25_000, outgoings=1_400, tax_band="basic")),
    "preset_high": ("Higher income · £57k", dict(income=57_000, savings=50_000, outgoings=1_800, tax_band="higher")),
}


def use_preset(key):
    st.session_state.update({**PRESETS[key][1], "ftb": True, "owns_home": False})


DEFAULTS = dict(income=38_000, savings=15_000, outgoings=1200, ftb=True, owns_home=False, tax_band="basic",
                goal="live", horizon=5, flatsharers=1, btl=False)


def profile_form():
    # Form values live in session state (no value= on the widgets), so presets can set them reliably.
    for k, d in DEFAULTS.items():
        if k not in st.session_state:
            v = saved.get(k, d)
            st.session_state[k] = v if k != "goal" or v in GOALS else d
    with st.form("profile"):
        income = st.number_input("Your yearly pay before tax (£)", min_value=1, step=1000, key="income")
        savings = st.number_input("Savings you could put down (£)", min_value=0, step=1000, key="savings")
        outgoings = st.number_input("Monthly spending on bills and living costs (£)", min_value=0, step=50, key="outgoings")
        ftb = st.checkbox("I'm a first-time buyer", key="ftb")
        owns_home = st.checkbox("I already own a home", key="owns_home")
        tax_band = st.selectbox("Tax band", ["basic", "higher", "additional"], key="tax_band", help="Basic is right for most people earning under about £50k.")
        goal = st.selectbox("What do you want to do?", list(GOALS), format_func=GOALS.get, key="goal")
        horizon = st.slider("Look ahead (years)", 1, 5, key="horizon")
        flatsharers = st.slider("People sharing the rent (incl. you)", 1, 4, key="flatsharers")
        btl = st.checkbox("I'd also consider buying a home to rent out as a business (buy-to-let)",
                          key="btl", help="Adds a separate landlord ranking using buy-to-let mortgage rules.")
        go = st.form_submit_button("Find my borough", type="primary")
    if go:
        st.session_state["saved"] = dict(income=income, savings=savings, outgoings=outgoings, ftb=ftb, owns_home=owns_home,
                                         tax_band=tax_band, goal=goal, horizon=horizon, flatsharers=flatsharers, btl=btl)
        st.rerun()


if "saved" not in st.session_state:
    st.markdown('<div class="hero"><h1>BoroughWise</h1><p>Tell us about your money. We\'ll show which London borough '
                'suits you, and why, using forecasts of rents and house prices.</p></div>', unsafe_allow_html=True)
    if USE_SYNTHETIC:
        st.warning("Demo mode: synthetic data and a flat 3% forecast.")
    left, right = st.columns([3, 2])
    with left:
        profile_form()
    with right:
        st.markdown("**Try a typical profile**")
        for key, (label, _) in PRESETS.items():
            st.button(label, key=key, on_click=use_preset, args=(key,), width="stretch")
        st.caption("Incomes are 2025 ONS median full-time earnings by borough of residence: the lowest-earning "
                   "London borough, the middle one and the highest. Savings and monthly costs are illustrative. "
                   "Presets fill in your details only: pick a preset first, then your goal, then Find my borough.")
        st.markdown('<div class="card"><b>How it works</b><ol><li>You enter your income, savings and goal.</li>'
                    '<li>We work out what you can afford in each of London\'s 33 boroughs.</li>'
                    '<li>We forecast rent and price growth for the next 1 to 5 years.</li>'
                    '<li>You get a plain-English recommendation and a map.</li></ol></div>', unsafe_allow_html=True)
    maths_note()
    st.stop()

with st.sidebar:
    st.header("Your details")
    profile_form()
    st.subheader("What if...?")
    dlr = st.checkbox(SCENARIOS["dlr"][0], key="scn_dlr")
    bakerloo = st.checkbox(SCENARIOS["bakerloo"][0], key="scn_bakerloo")
    st.caption("Scenarios add +1.0 pp a year to price growth in affected boroughs. "
               "They are not part of the trained model.")

st.markdown("## BoroughWise")
if st.button("← Edit my details", key="back"):
    st.session_state["prefill"] = st.session_state.pop("saved")
    st.rerun()
if USE_SYNTHETIC:
    st.warning("Demo mode: synthetic data and a flat 3% forecast. Real forecasts have not been built yet.")

p = st.session_state["saved"]
profile = Profile(float(p["income"]), float(p["savings"]), float(p["outgoings"]), bool(p["ftb"]), bool(p["owns_home"]),
                  p["tax_band"], p["goal"], int(p["horizon"]), int(p["flatsharers"]))
forecast = apply_scenarios(base_forecast, dlr, bakerloo)
scored = score(profile, data.latest(panel), forecast, allow_let=bool(p.get("btl")))
rec, why = recommend(profile, scored)
top = scored.iloc[0]

any_ok = bool(scored["affordable"].any())
pct = lambda v: f"{v:+.1f}%"
label = "Best match" if any_ok else "Closest to affordable"
VERB = {"buy to live": "Buy a home to live in", "buy to let": "Buy to rent out", "keep renting": "Keep renting for now"}
growth = (f"Prices there are forecast to move {pct(top['price_growth_5y'])} over 5 years "
          f"(most likely between {top['lo80_5y']:.0f}% and {top['hi80_5y']:.0f}%).")
st.markdown(f'<div class="verdict {"good" if rec != "keep renting" else "wait"}"><h2>{VERB.get(rec, rec)}</h2>'
            f'<p>{why}</p><p><b>{label}: {top["borough"]}.</b> {growth}</p></div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
c1.metric("Recommendation", rec)
c2.metric("Deposit gap" if not any_ok else "Max price", f"£{top['deposit_gap']:,.0f}" if not any_ok else f"£{top['max_price']:,.0f}")
c3.metric("5-yr price growth", pct(top["price_growth_5y"]))

with st.expander("Why?", expanded=True):
    pts_ = [f"**What you can buy:** with your income and savings, a lender would let you spend up to about "
            f"**£{top['max_price']:,.0f}**. The average home in {top['borough']} costs **£{top['price']:,.0f}**."
            if pd.notna(top["max_price"]) else ""]
    pts_.append(f"**Renting there:** about **£{top['rent_pcm']:,.0f} a month**, roughly "
                f"**{top['rent_share_of_income']:.0%}** of your income. Under about 35% is usually comfortable.")
    if not any_ok:
        pts_.append(f"**The gap:** the closest borough is still **£{top['deposit_gap']:,.0f}** short of the deposit you'd need, "
                    "so renting while you save is the safer choice.")
    if rec == "buy to let":
        pts_.append(f"**Landlord view:** rent covers about **{top['net_yield']:.1%}** of the price each year after costs.")
    pts_.append("**How sure are we?** Forecasts are averages from past trends, not promises. "
                "The range shown is an 80% band, but in back-tests the real outcome landed inside it only "
                "about half to two-thirds of the time, so treat it as a rough guide.")
    st.markdown("\n\n".join(p for p in pts_ if p))

if p.get("btl"):
    st.markdown("### Buy-to-let as a business")
    let_profile = replace(profile, goal="let")
    let_scored = score(let_profile, data.latest(panel), forecast)
    let_rec, let_why = recommend(let_profile, let_scored)
    let_ok = bool(let_scored["affordable"].any())
    (st.success if let_ok else st.warning)(
        ("Buy-to-let works on your numbers. " if let_ok else "Not yet: ") + let_why)
    best = let_scored[let_scored.affordable] if let_ok else let_scored.sort_values("deposit_gap")
    best = best.head(5)[["borough", "price", "rent_pcm", "gross_yield", "net_yield", "price_growth_5y", "max_price",
                         "deposit_gap"]].copy()
    best.attrs = {}
    best[["gross_yield", "net_yield"]] *= 100
    st.dataframe(best, hide_index=True, width="stretch", column_config={
        "borough": "Borough",
        "price": st.column_config.NumberColumn("Avg price", format="£%d"),
        "rent_pcm": st.column_config.NumberColumn("Rent pcm", format="£%d"),
        "gross_yield": st.column_config.NumberColumn("Gross yield", format="%.1f%%"),
        "net_yield": st.column_config.NumberColumn("Net yield", format="%.1f%%"),
        "price_growth_5y": st.column_config.NumberColumn("Price growth 5y", format="%.1f%%"),
        "max_price": st.column_config.NumberColumn("Max BTL price", format="£%d"),
        "deposit_gap": st.column_config.NumberColumn("Deposit gap", format="£%d"),
    })
    st.caption(("Top boroughs to buy and let, ranked by net yield and 5-yr price growth. " if let_ok else
                "Closest boroughs for buy-to-let, by smallest deposit gap. ") +
               "Buy-to-let rules: 25% minimum deposit, lender rental-cover test (rent must cover 125-145% of interest "
               "at 5.5%, by tax band), and the 5% extra stamp duty on additional homes. Net yield is after agent fees, "
               "empty months, maintenance and insurance, before income tax.")

tab_map, tab_rank, tab_bor, tab_rvb = st.tabs(["Map", "Ranking", "Borough", "Rent vs Buy"])

shown = scored.copy()
shown.attrs = {}  # score() attrs hold -inf; pyarrow puts attrs into Arrow metadata, which the browser can't JSON-parse
shown[["rent_share_of_income", "gross_yield", "net_yield"]] *= 100  # stored as fractions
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

maths_note()
