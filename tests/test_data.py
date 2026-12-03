from src.data import latest, load_geojson, load_london, load_panel
from src.schema import LONDON_COLS, PANEL_COLS


def test_panel_has_32_forecastable_boroughs():
    p = load_panel()
    assert p.gss_code.str.match(r"^E090000(0[2-9]|[12]\d|3[0-3])$").all()
    assert p.gss_code.nunique() == 32          # City of London (E09000001) excluded


def test_panel_unique_and_typed():
    p = load_panel()
    assert list(p.columns) == PANEL_COLS
    assert not p.duplicated(["gss_code", "year"]).any()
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


def test_london_cols():
    lon = load_london()
    assert list(lon.columns) == LONDON_COLS and lon.year.dtype.kind == "i"


def test_latest_one_row_per_borough():
    lt = latest(load_panel())
    assert lt.gss_code.is_unique and len(lt) == 32
    assert lt[["rent_pcm", "price"]].notna().all().all()
