"""Download every raw dataset for the Fix London rent forecaster into data/raw/.

Run from the repo root on your own laptop:   python scripts/fetch_raw.py
Standard library only. Prints an OK / FAILED / MANUAL summary at the end.
URLs checked 3 Dec 2026. Some (crime, HPI) change filename each monthly release.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

RAW = Path("data/raw")
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
UA = {"User-Agent": BROWSER_UA, "Accept": "*/*"}
LOG = RAW / "_fetch_log.txt"
USER_DOWNLOADS = Path.home() / "Downloads"

# (filename, url, what it feeds)
DOWNLOADS = [
    ("pipr_private_rents.xlsx",
     "https://www.ons.gov.uk/file?uri=/economy/inflationandpriceindices/datasets/"
     "priceindexofprivaterentsukmonthlypricestatistics/18november2026/"
     "priceindexofprivaterentsukmonthlypricestatistics10.xlsx",
     "rent target (18 MB, no City of London)"),
    ("uk_hpi_london_boroughs.xlsx",
     "https://data.london.gov.uk/download/2zwx6/70ac0766-8902-4eb5-aab5-01951aaed773/"
     "UK%20House%20price%20index.xlsx",
     "house prices"),
    ("uk_hpi_average_prices_2026-09.csv",
     "https://publicdata.landregistry.gov.uk/market-trend-data/house-price-index-data/"
     "Average-prices-2026-09.csv",
     "house prices (backup for the GLA file)"),
    ("ons_myeb_population_2011_2025.xlsx",
     "https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/populationandmigration/"
     "populationestimates/datasets/populationestimatesforukenglandandwalesscotlandandnorthernireland/"
     "mid2011tomid2025/myebtablesuk20112025.xlsx",
     "population, age mix, migration (48 MB)"),
    ("gla_population_projections_2024.xlsx",
     "https://data.london.gov.uk/download/2zp76/q43/gla_2024_housing_led_central_msoa_la_level.xlsx",
     "demographic projections (scenario, optional)"),
    ("mps_crime_recent_24m.csv",
     "https://data.london.gov.uk/download/exy3m/3xb/"
     "MPS%20Borough%20Level%20Crime%20(most%20recent%2024%20months).csv",
     "safety, Nov 2024 onwards"),
    ("mps_crime_historical.csv",
     "https://data.london.gov.uk/download/exy3m/pg2/MPS%20Borough%20Level%20Crime%20(Historical).csv",
     "safety, Oct 2020 to Sep 2024"),
    ("opportunity_areas.zip",
     "https://data.london.gov.uk/download/epr7z/e2f069be-1ae6-491d-958a-d29d7155daa7/Opportunity_Areas.zip",
     "government plans"),
    ("gla_earnings_by_residence.xlsx",
     "https://data.london.gov.uk/download/2z0rk/1686ef1c-b169-442d-8877-e7e49788f668/"
     "earnings-residence-borough.xlsx",
     "median earnings"),
    ("ons_affordability_ratio.xlsx",
     "https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/"
     "housepriceexistingdwellingstoresidencebasedearningsratio/current/"
     "aff6ratioofhousepriceexistingtoresidencebasedearnings.xlsx",
     "affordability ratio"),
    ("ptal_by_borough_2015.csv",
     "https://data.london.gov.uk/download/24rz6/8e520b81-dd06-4ce6-aaa0-972dccf84b57/"
     "Borough%20AvPTAI2015.csv",
     "transport access (static)"),
    ("gcse_attainment.xlsx",
     "https://data.london.gov.uk/download/20pd9/a8a71d73-cc48-4b30-9eb5-c5f605bc845c/"
     "GCSE%20results%20by%20sex.xlsx",
     "schools (static context)"),
    ("green_cover_2024.xlsx",
     "https://data.london.gov.uk/download/e56n0/2a993c9b-20c5-43c6-871b-ce5e5aa5376a/"
     "2024_%20green_cover_borough_ward_stats.xlsx",
     "green space (static context)"),
    ("boe_bank_rate.csv",
     "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes"
     "&Datefrom=01/Jan/2010&Dateto=now&SeriesCodes=IUDBEDR&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N",
     "Bank Rate (fallback: hard-code 4.00%)"),
    ("lad_boundaries_2025_london.geojson",
     "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/LAD_MAY_2025_UK_BGC_V2/"
     "FeatureServer/0/query?where=LAD25CD%20LIKE%20%27E09%25%27&outFields=LAD25CD,LAD25NM"
     "&outSR=4326&f=geojson",
     "boundaries backup (data/london_boroughs.geojson already provided)"),
]

# Things no script can fetch reliably: do these by hand.
MANUAL = [
    ("MHCLG Live Table 122 (net additional dwellings, ODS)",
     "https://www.gov.uk/government/statistical-data-sets/live-tables-on-net-supply-of-housing",
     "Click 'Live Table 122' and save as data/raw/live_table_122.ods"),
    ("ONS UK Business Counts + jobs density (Nomis)",
     "https://www.nomisweb.co.uk/query/select/getdatasetbytheme.asp",
     "Query NM_141_1 (local units) and jobs density for London boroughs; download CSV to data/raw/"),
    ("London Plan 2021 Table 4.1 housing targets",
     "https://www.london.gov.uk/programmes-strategies/planning/london-plan/the-london-plan-2021-online/chapter-4-housing",
     "Copy the 33-row table into data/raw/london_plan_targets.csv (borough,target_10yr)"),
]


def _looks_ok(dest: Path) -> str | None:
    if not dest.exists():
        return "no file written"
    size = dest.stat().st_size
    head = dest.read_bytes()[:300].lower()
    if size < 500 or b"<html" in head or b"<!doctype" in head:
        dest.unlink(missing_ok=True)
        return "server returned an HTML page instead of data"
    return None


def _via_urllib(url: str, dest: Path) -> str | None:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r, open(dest, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except Exception as e:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        return f"urllib {type(e).__name__}: {e}"
    return _looks_ok(dest)


def _via_curl(url: str, dest: Path) -> str | None:
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        return "curl not found"
    r = subprocess.run([curl, "-L", "-f", "-sS", "--max-time", "240", "-A", BROWSER_UA,
                        "-H", "Accept: */*", "-o", str(dest), url], capture_output=True, text=True)
    if r.returncode != 0:
        dest.unlink(missing_ok=True)
        return f"curl exit {r.returncode}: {r.stderr.strip()[:200]}"
    return _looks_ok(dest)


def fetch(name: str, url: str) -> tuple[str, str]:
    dest = RAW / name
    if dest.exists() and dest.stat().st_size > 0:
        return "OK", f"{dest.stat().st_size / 1e6:.1f} MB (already present)"
    t0 = time.time()
    errors = []
    for method in (_via_urllib, _via_curl):
        err = method(url, dest)
        if err is None:
            return "OK", f"{dest.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s ({method.__name__[5:]})"
        errors.append(err)
    return "FAILED", " | ".join(errors)


def _browser_name(url: str) -> str:
    return urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit("/", 1)[-1])


def browser_fallback(failed: list[tuple[str, str]], wait_s: int = 120) -> dict[str, str]:
    """Open each failed URL in the default browser, then move the file from ~/Downloads into data/raw."""
    if not failed:
        return {}
    print(f"\nOpening {len(failed)} file(s) in your browser. If the browser asks, click Save/Keep.")
    for _, url in failed:
        webbrowser.open(url)
        time.sleep(1.5)
    pending = {name: _browser_name(url) for name, url in failed}
    got: dict[str, str] = {}
    deadline = time.time() + wait_s
    while pending and time.time() < deadline:
        for name, bname in list(pending.items()):
            stem, dot, ext = bname.rpartition(".")
            candidates = sorted(USER_DOWNLOADS.glob(f"{stem}*.{ext}" if dot else f"{bname}*"),
                                key=lambda p: p.stat().st_mtime, reverse=True)
            for c in candidates:
                if c.with_name(c.name + ".crdownload").exists() or c.with_name(c.name + ".part").exists():
                    continue
                s1 = c.stat().st_size; time.sleep(1); s2 = c.stat().st_size
                if s1 == s2 and s1 > 500:
                    shutil.copy2(c, RAW / name)
                    got[name] = f"via browser from {c.name}"
                    pending.pop(name)
                    break
        time.sleep(2)
    return got


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    results = []
    for name, url, use in DOWNLOADS:
        print(f"-> {name} ...", flush=True)
        status, detail = fetch(name, url)
        results.append([status, name, use, detail, url])
    rescued = browser_fallback([(r[1], r[4]) for r in results if r[0] == "FAILED"])
    for r in results:
        if r[1] in rescued:
            r[0], r[3] = "OK", rescued[r[1]]
    lines = ["=== SUMMARY ==="]
    for status, name, use, detail, url in results:
        lines.append(f"[{status:6}] {name:40} {use}\n          {detail}")
        if status == "FAILED":
            lines.append(f"          open by hand and save into data/raw as {name}: {url}")
    for what, url, how in MANUAL:
        lines.append(f"[MANUAL] {what}\n          {how}\n          {url}")
    failed = sum(r[0] == "FAILED" for r in results)
    lines.append(f"\n{len(results) - failed}/{len(results)} downloaded, {failed} failed, {len(MANUAL)} manual.")
    report = "\n".join(lines)
    print("\n" + report)
    LOG.write_text(report, encoding="utf-8")
    print(f"\nLog saved to {LOG}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
