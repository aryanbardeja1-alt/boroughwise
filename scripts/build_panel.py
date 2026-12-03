"""Build data/panel.parquet (PANEL_COLS) and data/london.parquet (LONDON_COLS) from data/raw/.

Run from the repo root:  python scripts/build_panel.py
No network. Deterministic. xlsx files are streamed with the stdlib (openpyxl is far too slow on
the 93 MB PIPR and 42 MB MYEB sheets).
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path
from xml.etree.ElementTree import iterparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.schema import LONDON_COLS, PANEL_COLS  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"
YEARS = range(2015, 2026)
LONDON = "E12000007"

# 32 forecastable boroughs (City of London E09000001 excluded: no PIPR series). Names match MPS BOCU names.
BOROUGHS = {
    "E09000002": "Barking and Dagenham", "E09000003": "Barnet", "E09000004": "Bexley",
    "E09000005": "Brent", "E09000006": "Bromley", "E09000007": "Camden", "E09000008": "Croydon",
    "E09000009": "Ealing", "E09000010": "Enfield", "E09000011": "Greenwich", "E09000012": "Hackney",
    "E09000013": "Hammersmith and Fulham", "E09000014": "Haringey", "E09000015": "Harrow",
    "E09000016": "Havering", "E09000017": "Hillingdon", "E09000018": "Hounslow",
    "E09000019": "Islington", "E09000020": "Kensington and Chelsea",
    "E09000021": "Kingston upon Thames", "E09000022": "Lambeth", "E09000023": "Lewisham",
    "E09000024": "Merton", "E09000025": "Newham", "E09000026": "Redbridge",
    "E09000027": "Richmond upon Thames", "E09000028": "Southwark", "E09000029": "Sutton",
    "E09000030": "Tower Hamlets", "E09000031": "Waltham Forest", "E09000032": "Wandsworth",
    "E09000033": "Westminster",
}
NAME_TO_GSS = {v: k for k, v in BOROUGHS.items()}

# Earliest London Plan designation year of any adopted Opportunity Area touching the borough.
# Source: data/raw/opportunity_areas.zip (GLA "adopted_opportunity_areas", field
# "London Plan designation year"); see https://www.london.gov.uk/programmes-strategies/planning/
# implementing-london-plan/opportunity-areas. Boroughs with no adopted OA are absent (oa_active = 0).
OA_YEAR = {
    "E09000002": 2004, "E09000003": 2004, "E09000004": 2008, "E09000005": 2004, "E09000007": 2004,
    "E09000008": 2004, "E09000009": 2004, "E09000010": 2004, "E09000011": 2004, "E09000012": 2004,
    "E09000013": 2004, "E09000014": 2004, "E09000015": 2016, "E09000016": 2004, "E09000019": 2004,
    "E09000020": 2011, "E09000022": 2004, "E09000023": 2004, "E09000024": 2021, "E09000025": 2004,
    "E09000026": 2004, "E09000028": 2004, "E09000030": 2004, "E09000031": 2004, "E09000032": 2004,
    "E09000033": 2004,
}
# Elizabeth line opened May 2022 (City E09000001 also served, but dropped from the panel).
ELIZABETH = {"E09000033", "E09000007", "E09000019", "E09000030", "E09000025", "E09000016",
             "E09000026", "E09000009", "E09000017", "E09000011", "E09000006", "E09000013"}
BANK_RATE_FALLBACK = 4.00

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _col_idx(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path, sheet: str, header_row: int, keep=None) -> pd.DataFrame:
    """Stream one sheet into a DataFrame. header_row is 1-based. keep(row_values) filters data rows."""
    z = zipfile.ZipFile(path)
    rels = {}
    for _, el in iterparse(z.open("xl/_rels/workbook.xml.rels")):
        if el.tag.endswith("Relationship"):
            rels[el.get("Id")] = el.get("Target").lstrip("/").removeprefix("xl/")
    target = None
    for _, el in iterparse(z.open("xl/workbook.xml")):
        if el.tag == NS + "sheet" and el.get("name") == sheet:
            target = "xl/" + rels[el.get(RNS + "id")]
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for _, el in iterparse(z.open("xl/sharedStrings.xml")):
            if el.tag == NS + "si":
                shared.append("".join(t.text or "" for t in el.iter(NS + "t")))
                el.clear()
    header, rows = None, []
    for _, el in iterparse(z.open(target)):
        if el.tag != NS + "row":
            continue
        r = int(el.get("r"))
        vals = {}
        for c in el.findall(NS + "c"):
            v, t = c.find(NS + "v"), c.get("t")
            if t == "s" and v is not None:
                val = shared[int(v.text)]
            elif t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(NS + "t"))
            else:
                val = v.text if v is not None else None
            vals[_col_idx(c.get("r"))] = val
        el.clear()
        if r == header_row:
            header = [vals.get(i) for i in range(max(vals) + 1)]
        elif r > header_row and header is not None:
            row = [vals.get(i) for i in range(len(header))]
            if keep is None or keep(row):
                rows.append(row)
    return pd.DataFrame(rows, columns=[str(h).strip() if h is not None else f"_{i}"
                                       for i, h in enumerate(header)])


def growth(df: pd.DataFrame, key: str, col: str) -> pd.Series:
    """100 * Δlog(col) within key, requiring consecutive years."""
    df = df.sort_values([key, "year"])
    prev = df.groupby(key)[col].shift(1)
    prev_year = df.groupby(key)["year"].shift(1)
    g = 100 * np.log(df[col] / prev)
    return g.where(prev_year == df["year"] - 1)


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


# ---------------------------------------------------------------------------- sources
def rents() -> pd.DataFrame:
    """ONS PIPR Table 1: annual mean of monthly index and £ rental price, boroughs + London."""
    keep = lambda r: r[1] is not None and (r[1] in BOROUGHS or r[1] == LONDON)  # noqa: E731
    d = read_xlsx(RAW / "pipr_private_rents.xlsx", "Table 1", 3, keep)
    d = pd.DataFrame({
        "code": d["Area code"],
        "year": (pd.Timestamp("1899-12-30") + pd.to_timedelta(num(d["Time period"]), "D")).dt.year,
        "index": num(d["Index"]), "rent_pcm": num(d["Rental price"]),
    })
    a = d.groupby(["code", "year"], as_index=False)[["index", "rent_pcm"]].mean()
    a["rent_growth"] = growth(a, "code", "index")   # growth from the mix-adjusted index
    return a


def prices() -> pd.DataFrame:
    """UK HPI average price: annual mean of monthly Average_Price, boroughs + London."""
    d = pd.read_csv(RAW / "uk_hpi_average_prices_2026-09.csv", usecols=["Date", "Area_Code", "Average_Price"])
    d = d[d.Area_Code.isin(list(BOROUGHS) + [LONDON])]
    d = d.assign(year=pd.to_datetime(d.Date).dt.year).rename(columns={"Area_Code": "code"})
    a = d.groupby(["code", "year"], as_index=False).Average_Price.mean().rename(columns={"Average_Price": "price"})
    a["price_growth"] = growth(a, "code", "price")
    return a


def population() -> pd.DataFrame:
    """ONS MYEB1 (single year of age x sex): total population and share aged 20-39."""
    d = read_xlsx(RAW / "ons_myeb_population_2011_2025.xlsx", "MYEB1", 2, lambda r: r[0] in BOROUGHS)
    pop_cols = [c for c in d.columns if c.startswith("population_")]
    age = num(d["age"].astype(str).str.extract(r"(\d+)")[0])
    vals = d[pop_cols].apply(num)
    tot = vals.groupby(d["ladcode23"]).sum()
    young = vals[age.between(20, 39).values].groupby(d.loc[age.between(20, 39).values, "ladcode23"]).sum()
    out = pd.DataFrame({
        "population": tot.stack(), "share_20_39": (young / tot).stack(),
    }).reset_index()
    out.columns = ["gss_code", "col", "population", "share_20_39"]
    out["year"] = out.col.str[-4:].astype(int)
    return out.drop(columns="col")


def migration() -> pd.DataFrame:
    """ONS MYEB3 components of change: internal_net + international_net (persons)."""
    d = read_xlsx(RAW / "ons_myeb_population_2011_2025.xlsx", "MYEB3", 2, lambda r: r[0] in BOROUGHS)
    rows = []
    for c in d.columns:
        m = re.fullmatch(r"(internal|international)_net_(\d{4})", c)
        if m:
            rows.append(pd.DataFrame({"gss_code": d["ladcode23"], "year": int(m.group(2)), "net": num(d[c])}))
    return pd.concat(rows).groupby(["gss_code", "year"], as_index=False).net.sum(min_count=1)


def crime() -> pd.DataFrame:
    """MPS recorded crime (Oct 2020 onwards): annual total = mean monthly total x 12 (years with >= 6 months)."""
    parts = []
    for f in ["mps_crime_historical.csv", "mps_crime_recent_24m.csv"]:
        d = pd.read_csv(RAW / f)
        d = d[d.BOCU.isin(NAME_TO_GSS)]
        m = d.melt(id_vars=["Group", "SubGroup", "BOCU"], var_name="ym", value_name="n")
        parts.append(m)
    m = pd.concat(parts)
    m["n"] = num(m.n)
    monthly = m.groupby(["BOCU", "ym"], as_index=False).n.sum()
    monthly["year"] = monthly.ym.str[:4].astype(int)
    a = monthly.groupby(["BOCU", "year"]).n.agg(["mean", "count"]).reset_index()
    a = a[a["count"] >= 6]
    return pd.DataFrame({"gss_code": a.BOCU.map(NAME_TO_GSS), "year": a.year, "crimes": a["mean"] * 12})


def ons_affordability_table(sheet: str, name: str) -> pd.DataFrame:
    """ONS house price to residence-based earnings, Table 5b (earnings) / 5c (ratio); wide by year -> long."""
    d = read_xlsx(RAW / "ons_affordability_ratio.xlsx", sheet, 2, lambda r: r[2] in BOROUGHS)
    ycols = [c for c in d.columns if re.fullmatch(r"\d{4}", c)]
    long = d.melt(id_vars=["Local authority code"], value_vars=ycols, var_name="year", value_name=name)
    return pd.DataFrame({"gss_code": long["Local authority code"], "year": long.year.astype(int),
                         name: num(long[name])})


def bank_rate() -> pd.DataFrame:
    d = pd.read_csv(RAW / "boe_bank_rate.csv")
    d["year"] = pd.to_datetime(d.DATE, format="%d %b %Y").dt.year
    a = d.groupby("year", as_index=False).IUDBEDR.mean().rename(columns={"IUDBEDR": "bank_rate"})
    out = pd.DataFrame({"year": list(YEARS)}).merge(a, on="year", how="left")
    out["bank_rate"] = out.bank_rate.fillna(BANK_RATE_FALLBACK)
    return out


# ---------------------------------------------------------------------------- assemble
def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    r, p = rents(), prices()
    grid = pd.DataFrame([(g, y) for g in BOROUGHS for y in YEARS], columns=["gss_code", "year"])
    grid["borough"] = grid.gss_code.map(BOROUGHS)
    panel = (grid
             .merge(r.rename(columns={"code": "gss_code"})[["gss_code", "year", "rent_pcm", "rent_growth"]],
                    on=["gss_code", "year"], how="left")
             .merge(p.rename(columns={"code": "gss_code"}), on=["gss_code", "year"], how="left"))

    # Annual drivers: merge, then forward-fill each borough's series by at most 2 years.
    annual = [population(), migration(), crime(),
              ons_affordability_table("5b", "median_earnings"),
              ons_affordability_table("5c", "affordability_ratio")]
    for a in annual:
        panel = panel.merge(a, on=["gss_code", "year"], how="left")
    panel = panel.sort_values(["gss_code", "year"]).reset_index(drop=True)
    ff = ["population", "share_20_39", "net", "crimes", "median_earnings", "affordability_ratio"]
    panel[ff] = panel.groupby("gss_code")[ff].ffill(limit=2)

    panel["net_migration_per_1k"] = 1000 * panel.net / panel.population
    panel["crime_per_1k"] = 1000 * panel.crimes / panel.population
    for c in ["jobs_density", "business_per_1k", "completions_per_1k"]:   # no source in data/raw
        panel[c] = np.nan
    panel["oa_active"] = [int(y >= OA_YEAR.get(g, 9999)) for g, y in zip(panel.gss_code, panel.year)]
    panel["elizabeth_line"] = ((panel.year >= 2022) & panel.gss_code.isin(ELIZABETH)).astype(int)
    panel["covid"] = panel.year.isin([2020, 2021]).astype(int)
    panel["year"] = panel.year.astype("int64")
    panel = panel[PANEL_COLS]
    float_cols = [c for c in PANEL_COLS if c not in ("gss_code", "borough", "year",
                                                     "oa_active", "elizabeth_line", "covid")]
    panel[float_cols] = panel[float_cols].astype("float64")

    lr = r[r.code == LONDON][["year", "rent_growth"]]
    lp = p[p.code == LONDON][["year", "price_growth"]]
    london = (pd.DataFrame({"year": list(YEARS)}).merge(lr, on="year", how="left")
              .merge(lp, on="year", how="left").merge(bank_rate(), on="year", how="left"))
    london["year"] = london.year.astype("int64")
    return panel, london[LONDON_COLS]


if __name__ == "__main__":
    panel, london = build()
    panel.to_parquet(OUT / "panel.parquet", index=False)
    london.to_parquet(OUT / "london.parquet", index=False)
    print(f"panel {panel.shape}, boroughs {panel.gss_code.nunique()}, london {london.shape}")
    print("non-null %:\n" + (100 * panel.notna().mean()).round(1).to_string())
    print(london.to_string(index=False))
