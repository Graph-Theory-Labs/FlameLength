"""More data for the next round of fitting, cached under fire-engine/sources/ in the data root, each source's licence read before anything comes down.

    python -m flamelength.sources <source> [lanes]    gridmet, history, mtbs, frap, lines, nirops, moisture, fems, sites, warnings,
                                                      tiger, reports, hrrr, rtma, imagery, structures
    python -m flamelength.sources status              files, sizes and licences, counts only

Every file goes in manifest.csv with its address, checksum and licence. Only sources that allow reuse and changes are fetched: nothing
under a non-commercial or no-derivatives licence comes down, which rules out Rao et al.'s live moisture maps (CC BY-NC-ND 4.0). A
source that names no licence and isn't a US federal work waits in sources/unconfirmed/, and no fit reads it until its owner says yes.

National archives hold the sealed fires too. Their rows are dropped on the way in (drop_sealed, which errs towards dropping), and an archive that
can't be split stays under fire-engine/sealed/sources/, to be read only through that filter. Weather and imagery come for unsealed fires only,
and imagery stops before ignition. Reports written during a fire can train or score the model but can't be inputs to it. Nothing here is an input
yet: each one earns its place on the left-out score.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ENGINE, S, module
from .fetch import LOGS
from .inputs import everything, point_at
from .register import get, km

OUT = ENGINE / "sources"
UNCONFIRMED = OUT / "unconfirmed"
HOLDS_SEALED = ENGINE / "sealed" / "sources"
MANIFEST = OUT / "manifest.csv"
LOCK = threading.Lock()

WEST = (-125.0, 31.0, -102.0, 49.5)
YEARS = range(2016, 2026)  # the fit set starts in 2017, and its fuel and moisture state starts the year before
NIFC = S.NIFC
NEAR_KM = 60.0
BEFORE, AFTER = pd.Timedelta(days=3), pd.Timedelta(days=180)
MARSHALL = {"name": "MARSHALL", "t": pd.Timestamp("2021-12-30 18:00"), "lat": 39.955, "lon": -105.231}  # sealed, and outside California's register

FEDERAL = "US federal work: no copyright, and no licence named"
LICENCES = {
    "gridmet": ("CC0 1.0", "https://www.climatologylab.org/gridmet.html"),
    "history": (FEDERAL + "; holds state agencies' records too", NIFC + "InterAgencyFirePerimeterHistory_All_Years_View/FeatureServer"),
    "mtbs": ("USGS and USFS: public domain", "https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map"),
    "frap": ("UNCONFIRMED: disclaimer only, terms by asking CAL FIRE's GIS office", "https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/ArcGIS/rest/services/California_Historic_Fire_Perimeters/FeatureServer"),
    "lines": (FEDERAL + "; provided as is, to be field-verified", NIFC + "ICSDozerPublicView/FeatureServer/info/metadata"),
    "nirops": ("CC BY 4.0: credit the authors, doi:10.17632/95rj5d379g.2", "https://data.mendeley.com/datasets/95rj5d379g"),
    "moisture": ("CC0 1.0, and public domain for the US samples by its own table: credit doi:10.1038/s41597-024-03159-6", "https://doi.org/10.6084/m9.figshare.c.6980418"),
    "fems": (FEDERAL + "; the National Fuel Moisture Database it replaced states public domain", "https://www.wildfire.gov/application/fems"),
    "warnings": ("Public domain, by the Iowa Environmental Mesonet's own statement; credit appreciated", "https://mesonet.agron.iastate.edu/disclaimer.php"),
    "osm": ("ODbL 1.0: use with credit '© OpenStreetMap contributors'; a database made from it is shared alike. Roads for holding's "
            "distance, by the study's Overpass query", "https://www.openstreetmap.org/copyright"),
    "tiger": ("US Census Bureau: public domain", "https://www.census.gov/programs-surveys/geography/technical-documentation/complete-technical-documentation/tiger-geo-line.html"),
    "reports": (FEDERAL, "https://www.nifc.gov/nicc/incident-information/imsr"),
    "gacc": (FEDERAL + "; NIFC open data from the Data Management Program and NWCG, provided as is", "https://www.arcgis.com/sharing/rest/content/items/614ad98bdf834c92bf92c4f0fe197903/info/metadata/metadata.xml"),
    "hrrr": ("NOAA open data: public domain", "https://registry.opendata.aws/noaa-hrrr-pds"),
    "rtma": ("NOAA open data: public domain", "https://registry.opendata.aws/noaa-rtma"),
    "structures": ("CC BY 4.0 on FEMA's own item page, and a US government work on data.gov: credit ORNL and FEMA", "https://www.arcgis.com/home/item.html?id=0ec8512ad21e4bb987d7e848d14e7e24"),
    "landsat": ("USGS: public domain", "https://www.usgs.gov/core-science-systems/hdds/data-policy"),
    "sentinel2": ("Copernicus: free, full and open; credit 'Contains modified Copernicus Sentinel data'", "https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice"),
    "sentinel1": ("CC BY 4.0 (Catalyst's processing) and Copernicus: credit both", "https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc"),
    "annaburroo": ("CC BY 4.0: credit Gould, Cruz and Sullivan (2023), 1986 Annaburroo Experimental Grassland Fire Data, v3, CSIRO, doi:10.25919/ycd3-w209",
                   "https://data.csiro.au/dap/ws/v2/licences/1121"),
    # read at the source on 13 November 2026: a 2018 California tile's own FGDC metadata, through Planetary Computer's NAIP catalogue
    "naip": ("USDA: 'Use_Constraints: None. The USDA-FPAC-BC Aerial Photography Field office asks to be credited in derived products.'",
             "https://planetarycomputer.microsoft.com/dataset/naip"),
    # read at the source on 13 November 2026
    "3dep": ("USGS: 'free and in the public domain. There are no restrictions'; credit requested: 'Data available from U.S. Geological Survey, "
             "National Geospatial Program.'", "https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map"),
    # read at the source on 13 November 2026: Use_Constraints and the catalogue page, Access_Constraints "None", Fees "None"
    "fpafod": ("US Forest Service, federally funded: 'can be used without additional permissions or fees'; no licence named; a citation requested: "
               "Short (2026), FPA_FOD_20260615, doi:10.2737/RDS-2013-0009.7", "https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.7"),
}


def record(source: str, path: Path, url: str, **extra) -> None:
    """A file's line in the manifest: where it came from, under what terms, and a checksum for anything that's one file."""
    sha = ""
    if path.is_file():
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
        sha = h.hexdigest()
    row = {"source": source, "path": str(path.relative_to(ENGINE)), "url": url, "bytes": path.stat().st_size if path.is_file() else "", "sha256": sha,
           "fetched": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "licence": LICENCES[source][0], "terms": LICENCES[source][1], "note": json.dumps(extra) if extra else ""}
    with LOCK:
        OUT.mkdir(parents=True, exist_ok=True)
        new = not MANIFEST.exists()
        with open(MANIFEST, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


def download(source: str, url: str, path: Path) -> Path:
    """One file, whole or not at all."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    subprocess.run(["curl", "-sSLf", "--retry", "5", "--retry-all-errors", "--retry-delay", "20", "--max-time", "7200", "-A", S.USER_AGENT, "-o", str(tmp), url], check=True)
    tmp.rename(path)
    record(source, path, url)
    return path


def many(source: str, jobs: list[tuple[str, Path]], lanes: int) -> None:
    """Many files, carrying on past any that fail, and saying how many of each."""
    def one(job: tuple[str, Path]) -> str | None:
        try:
            download(source, *job)
        except subprocess.CalledProcessError:
            return job[0]
        return None

    with ThreadPoolExecutor(lanes) as ex:
        failed = [u for u in ex.map(one, jobs) if u]
    print(source, len(jobs) - len(failed), "of", len(jobs), "files", flush=True)
    for u in failed:
        print("  failed:", u, flush=True)


# --- keeping the sealed fires out ------------------------------------------------------------------------------------


def sealed_rows() -> pd.DataFrame:
    """Each sealed fire's name, start and place, for filtering only."""
    names = set(json.loads((ENGINE / "sealed.json").read_text())["fires"])
    reg = pd.read_parquet(ENGINE / "register.parquet")  # the fit set's, wherever this runs: only it knows the sealed fires
    r = reg[reg.fire.isin(names)][["fire", "name", "t", "lat", "lon"]]
    missing = names - set(r.fire)
    assert len(missing) == 1, "a sealed fire has no place in the register, so its rows wouldn't be dropped"
    return pd.concat([r, pd.DataFrame([{"fire": next(iter(missing)), **MARSHALL}])], ignore_index=True)


def is_sealed(lat, lon, when: pd.Series, name: pd.Series, year: pd.Series | None = None, sealed: pd.DataFrame | None = None) -> np.ndarray:
    """Which rows may be a sealed fire's: its name in its year, or anywhere near its start from just before it until six months after.
    A row with no date counts as all of its year, and a row with neither counts as possibly any of them."""
    sealed = sealed_rows() if sealed is None else sealed
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    when = pd.to_datetime(when.reset_index(drop=True), errors="coerce")
    y = when.dt.year.astype(float).to_numpy()
    if year is not None:
        y = np.where(np.isnan(y), pd.to_numeric(year.reset_index(drop=True), errors="coerce").to_numpy(float), y)
    clean = name.reset_index(drop=True).astype("string").fillna("").str.upper().str.replace(r"\s+(FIRE|WILDFIRE)$", "", regex=True).str.strip().to_numpy(str)
    hit = np.zeros(len(lat), bool)
    for s in sealed.itertuples():
        same_year = np.isnan(y) | (y == s.t.year)
        close = km(s.lat, s.lon, lat, lon) < NEAR_KM
        dated = when.notna().to_numpy()
        inside = ((when >= s.t - BEFORE) & (when <= s.t + AFTER)).to_numpy()
        hit |= ((clean == s.name) & same_year) | (close & np.where(dated, inside, same_year))
    return hit


def when_of(d: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
    """The first date among these columns, whatever their case: milliseconds from a service, or text."""
    lower = {c.lower(): c for c in d.columns}
    out = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    for c in cols:
        if c.lower() in lower:
            v = d[lower[c.lower()]]
            t = pd.to_datetime(v, unit="ms", errors="coerce") if pd.api.types.is_numeric_dtype(v) else pd.to_datetime(v, errors="coerce", format="mixed")
            t = t.where(t.dt.year.between(1800, 2100))  # some records say the year 207
            out = out.fillna(t.astype("datetime64[ns]"))
    return out


def column(d: pd.DataFrame, *cols: str) -> pd.Series:
    """The first of these columns that exists, whatever its case, or blanks."""
    lower = {c.lower(): c for c in d.columns}
    for c in cols:
        if c.lower() in lower:
            return d[lower[c.lower()]]
    return pd.Series([None] * len(d), index=d.index, dtype=object)


# --- service layers --------------------------------------------------------------------------------------------------

NAME_COLS = ("IncidentName", "INCIDENT", "FIRE_NAME", "Incid_Name")
WHEN_COLS = ("LineDateTime", "PolygonDateTime", "PointDateTime", "ALARM_DATE", "DATE_CUR", "DateCurrent", "CreateDate", "GDB_FROM_DATE", "Ig_Date")
YEAR_COLS = ("Year", "FIRE_YEAR_INT", "YEAR_")


def tidy(d: pd.DataFrame) -> pd.DataFrame:
    """Columns parquet can hold whatever a page happens to contain."""
    for c in d.columns:
        if d[c].dtype == object and c != "wkb":
            d[c] = d[c].astype("string")
    return d


def layer(source: str, url: str, dest: Path, size: int = 1000, bbox: tuple = WEST, year: int | None = None, holds_fires: bool = True) -> None:
    """A service layer as parquet parts, without the sealed fires, resuming after the last whole page. Each part's name holds how many features it was cut from."""
    import shapely

    if (dest / "DONE").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    parts = sorted(dest.glob("part-*.parquet"))
    off = sum(int(p.stem.split("-")[2]) for p in parts)
    kept = sum(pd.read_parquet(p, columns=["lat"]).shape[0] for p in parts)
    sealed, dropped = sealed_rows(), 0
    while True:
        r = get(url + "/query", {"where": "1=1", "geometry": ",".join(map(str, bbox)), "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
                                 "outFields": "*", "outSR": 4326, "f": "geojson", "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": size})
        if "error" in r:
            raise RuntimeError(f"{url}: {r['error']}")
        feats = r.get("features", [])
        if not feats:
            break
        have = [f for f in feats if f.get("geometry")]
        if have:
            g = shapely.from_geojson([json.dumps(f["geometry"]) for f in have])
            c = shapely.centroid(g)
            d = pd.DataFrame([f["properties"] for f in have])
            d["lat"], d["lon"], d["wkb"] = shapely.get_y(c), shapely.get_x(c), shapely.to_wkb(g)
            yr = column(d, *YEAR_COLS) if year is None else pd.Series(year, index=d.index)
            hit = is_sealed(d.lat, d.lon, when_of(d, WHEN_COLS), column(d, *NAME_COLS), yr, sealed) if holds_fires else np.zeros(len(d), bool)
            dropped += int(hit.sum())
            d = d[~hit]
            kept += len(d)
        else:
            d = pd.DataFrame({"lat": []})
        tmp = dest / f"tmp-{off}.parquet"
        tidy(d).to_parquet(tmp)
        tmp.rename(dest / f"part-{off:09d}-{len(feats)}.parquet")
        off += len(feats)
        print(dest.name, off, flush=True)
    (dest / "DONE").write_text(f"{off} features, {kept} kept\n")
    record(source, dest, url, features=off, kept=kept, dropped_this_run=dropped)
    print(dest.name, "done:", off, "features,", kept, "kept", flush=True)


def history(lanes: int = 1) -> None:
    """Every recorded perimeter in the West, for burn scars: the last LANDFIRE edition is up to six years behind a fire."""
    layer("history", NIFC + "InterAgencyFirePerimeterHistory_All_Years_View/FeatureServer/0", OUT / "history" / "nifc", size=500)


def frap(lanes: int = 1) -> None:
    """CAL FIRE's own perimeters, the fullest for California. Its terms aren't confirmed, so it waits apart."""
    layer("frap", "https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/ArcGIS/rest/services/California_Historic_Fire_Perimeters/FeatureServer/0", UNCONFIRMED / "frap", size=500)


def shapefile(z: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """The one shapefile in a zip: its attributes, and its shapes in latitude and longitude."""
    import zipfile

    import pyogrio
    import shapely
    from pyproj import Transformer

    with zipfile.ZipFile(z) as f:
        shp = [a for a in f.namelist() if a.lower().endswith(".shp") and "__MACOSX" not in a]
    assert len(shp) == 1, f"{len(shp)} shapefiles in the zip, expected one"
    meta, _, wkb, cols = pyogrio.raw.read(f"/vsizip/{z}/{shp[0]}")
    to = Transformer.from_crs(meta["crs"], 4326, always_xy=True)
    g = shapely.transform(shapely.from_wkb(wkb), lambda xy: np.column_stack(to.transform(xy[:, 0], xy[:, 1])))
    return pd.DataFrame(dict(zip(meta["fields"], cols))), g


def clean(source: str, z: Path, dest: Path, url: str, name_cols: tuple[str, ...], when_cols: tuple[str, ...]) -> None:
    """What may be read from a zip that holds sealed fires: the West's shapes, without them."""
    import shapely

    if dest.exists():
        return
    d, g = shapefile(z)
    print(source, "columns", list(d.columns), flush=True)
    c = shapely.point_on_surface(g)
    d["lat"], d["lon"], d["wkb"] = shapely.get_y(c), shapely.get_x(c), shapely.to_wkb(g)
    d = d[d.lon.between(WEST[0], WEST[2]) & d.lat.between(WEST[1], WEST[3])].reset_index(drop=True)
    name = column(d, *name_cols)
    when = when_of(d, when_cols)
    assert name.notna().any() and when.notna().any(), "no name or date column found, so the sealed filter can't work"
    hit = is_sealed(d.lat, d.lon, when, name)
    out = d[~hit].copy()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tidy(out.astype({k: "string" for k in out.columns if str(out[k].dtype).startswith("datetime")})).to_parquet(dest)
    record(source, dest, url, rows=len(out), dropped=int(hit.sum()))
    print(source, len(out), "kept,", int(hit.sum()), "dropped", flush=True)


def mtbs(lanes: int = 1) -> None:
    """MTBS's boundaries since 1984, from a national zip that holds the sealed fires."""
    url = "https://edcintl.cr.usgs.gov/downloads/sciweb1/shared/MTBS_Fire/data/composite_data/burned_area_extent_shapefile/mtbs_perimeter_data.zip"
    clean("mtbs", download("mtbs", url, HOLDS_SEALED / "mtbs" / "mtbs_perimeter_data.zip"), OUT / "history" / "mtbs.parquet", url, ("Incid_Name",), ("Ig_Date",))


def lines(lanes: int = 4) -> None:
    """Where crews built line, to teach containment, and the archive's points and polygons with it. Built during fires, so never an input."""
    jobs = [("lines", NIFC + "ICSDozerPublicView/FeatureServer/0", OUT / "lines" / "dozer", 1000, WEST, None)]
    for yr in (2022, 2023, 2024, 2025):
        ids = {"point": 3, "line": 5, "polygon": 7} if yr <= 2023 else {"point": 2, "line": 4, "polygon": 6}
        jobs += [("lines", NIFC + f"Operational_Data_Archive_{yr}/FeatureServer/{i}", OUT / "lines" / f"{kind}-{yr}", 500 if kind == "polygon" else 1000, WEST, yr) for kind, i in ids.items()]
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(lambda j: layer(*j), jobs))


# --- files -----------------------------------------------------------------------------------------------------------


def gridmet(lanes: int = 3) -> None:
    """Whole years of the country's daily fire danger, moisture, rain and sun. It has no fire in it, so it needs no filter."""
    names = ("erc", "bi", "fm100", "fm1000", "vpd", "pr", "rmin", "rmax", "tmmx", "tmmn", "vs", "th", "srad", "sph", "pet")
    many("gridmet", [(f"https://www.northwestknowledge.net/metdata/data/{v}_{y}.nc", OUT / "gridmet" / f"{v}_{y}.nc") for v in names for y in YEARS], lanes)


NIROPS_NAME = ("Inc Name",)
NIROPS_WHEN = ("DateUTC", "UTC")


def nirops(lanes: int = 2) -> None:
    """Infrared perimeters, night by night, 2020-2024. The zips hold the sealed fires, so what's read comes through the filter. The authors warn that the
    raw NIROPS folders may since have gone behind a login, so this is taken as they published it, and those folders aren't crawled for other years."""
    r = urllib.request.Request("https://data.mendeley.com/public-api/datasets/95rj5d379g/files?folder_id=root&version=2", headers={"User-Agent": S.USER_AGENT})
    files = {f["filename"]: f["content_details"]["download_url"] for f in json.load(urllib.request.urlopen(r, timeout=120))}
    keep = ("NIROPS_2020_2024_R1_R6.zip", "Area_Progression_TimeSeries.zip", "NIROPS_Code.zip", "Disclaimer.txt")
    many("nirops", [(files[k], HOLDS_SEALED / "nirops" / k) for k in keep], lanes)
    clean("nirops", HOLDS_SEALED / "nirops" / keep[0], OUT / "nirops" / "perimeters.parquet", files[keep[0]], NIROPS_NAME, NIROPS_WHEN)


def moisture(lanes: int = 2) -> None:
    """Globe-LFMC 2.0: field samples of live moisture to 2023, for fitting moisture maps from imagery, and the table of what each source allows."""
    many("moisture", [("https://ndownloader.figshare.com/files/45049786", OUT / "moisture" / "Globe-LFMC-2.0.xlsx"),
                      ("https://ndownloader.figshare.com/files/43631865", OUT / "moisture" / "Globe-LFMC-2.0-references.xlsx")], lanes)


def annaburroo(lanes: int = 2) -> None:
    """CSIRO's 1986 grass fire experiments at Annaburroo, Northern Territory: fuel, plot-corner winds and mapped fire progression, for testing
    how the flanks of real fires respond to wind. Australian, so it holds no sealed fire."""
    base = "https://data.csiro.au/dap/ws/v2/collections/60062/data/"
    many("annaburroo", [(base + "70770839", OUT / "annaburroo" / "1986 Annaburroo grassland fire dataset Aug 2023.zip"),
                        (base + "70770838", OUT / "annaburroo" / "Annaburroo data file structure.docx")], lanes)


FEMS = "https://fems.fs2c.usda.gov/fuelmodel/apis/graphql"
FEMS_FIELDS = ("fuel_sample_id site_id fuel_id sub_category method_type status sample_average_value subSampleCount sample "
               "site{siteName latitude longitude stateId elevation} fuel{fuel_type category scientific_name}")


def fems(lanes: int = 1, per_page: int = 2000) -> None:
    """Every field sample in the Forest Service's FEMS, the National Fuel Moisture Database's new home, which carries on where Globe-LFMC 2.0 stops in 2023."""
    dest = OUT / "moisture" / "samples-fems.parquet"
    if dest.exists():
        return
    rows, page, pages = [], 1, 1
    while page <= pages:
        body = json.dumps({"query": "{getFuelSamples(returnAll:true,page:%d,perPage:%d){pageInfo{page_count total_count} fuelSamples{%s}}}" % (page, per_page, FEMS_FIELDS)}).encode()
        for k in range(5):
            try:
                req = urllib.request.Request(FEMS, body, {"Content-Type": "application/json", "User-Agent": S.USER_AGENT})
                with urllib.request.urlopen(req, timeout=300) as r:
                    got = json.load(r)["data"]["getFuelSamples"]
                break
            except Exception:  # noqa: BLE001 - retry anything transient
                if k == 4:
                    raise
                time.sleep(20 * (k + 1))
        pages = got["pageInfo"]["page_count"]
        rows += [{**{k: v for k, v in f.items() if k not in ("site", "fuel")}, **(f.get("site") or {}), **(f.get("fuel") or {})} for f in got["fuelSamples"]]
        print("fems page", page, "of", pages, flush=True)
        page += 1
    d = pd.DataFrame(rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tidy(d).to_parquet(dest)
    record("fems", dest, FEMS, rows=len(d))
    print("fems", len(d), "samples", flush=True)


def warnings(lanes: int = 2) -> None:
    """Red Flag Warnings and Fire Weather Watches across the West."""
    states = "CA,NV,OR,WA,AZ,UT,ID,MT,WY,CO,NM"
    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py?accept=shapefile&sts={y}-01-01T00:00Z&ets={n}-01-01T00:00Z&location_group=states&states={s}&limitps=1&phenomena=FW,FW&significance=W,A"
    many("warnings", [(url.format(y=y, n=y + 1, s=states), OUT / "warnings" / f"fire-weather-{y}.zip") for y in YEARS], lanes)


def tiger(lanes: int = 4) -> None:
    """California's roads as the Census Bureau mapped them each year: public domain and of their time, where OpenStreetMap's are neither."""
    counties = [f"06{c:03d}" for c in range(1, 116, 2)]
    many("tiger", [(f"https://www2.census.gov/geo/tiger/TIGER{y}/ROADS/tl_{y}_{c}_roads.zip", OUT / "tiger" / str(y) / f"tl_{y}_{c}_roads.zip") for y in YEARS for c in counties], lanes)


def reports(lanes: int = 3) -> None:
    """NICC's situation reports: the preparedness level, competing fires, and containment past where ICS-209-PLUS ends. They name sealed fires, so they stay with them."""
    jobs = []
    for p in range(0, 60):
        html = subprocess.run(["curl", "-sSL", "--max-time", "120", "-A", S.USER_AGENT, f"https://www.nifc.gov/nicc/incident-information/imsr?page={p}"], capture_output=True, text=True).stdout
        found = re.findall(r'href="([^"]*/IMSR/(\d{4})/[^"]*\.pdf)"', html)
        if not found:
            break
        jobs += [(urllib.parse.urljoin("https://www.nifc.gov/", u), HOLDS_SEALED / "reports" / y / urllib.parse.unquote(u.rsplit("/", 1)[1])) for u, y in found if int(y) >= YEARS[0]]
        time.sleep(1)
    jobs = list({str(path): (url, path) for url, path in jobs}.values())  # a report can be linked twice
    print("reports", len(jobs), "listed", flush=True)
    many("reports", jobs, lanes)


# --- one fire's weather and imagery, each in its own process ---------------------------------------------------------

HRRR_F01 = S.HRRR.replace("wrfsfcf00", "wrfsfcf01")
RTMA = "https://noaa-rtma-pds.s3.amazonaws.com/rtma2p5.{ymd}/rtma2p5.t{hh:02d}z.2dvaranl_ndfd.grb2_wexp"
# APCP is an accumulation, so the hour ending at t comes from the run an hour before.
HRRR_EXTRA = {"apcp": (HRRR_F01, -1, ":APCP:surface:0-1 hour acc fcst:"), "dswrf": (S.HRRR, 0, ":DSWRF:surface:anl:"), "hpbl": (S.HRRR, 0, ":HPBL:surface:anl:"),
              "u80": (S.HRRR, 0, ":UGRD:80 m above ground:anl:"), "v80": (S.HRRR, 0, ":VGRD:80 m above ground:anl:"), "tcdc": (S.HRRR, 0, ":TCDC:entire atmosphere:anl:")}
# Holding's day (day.py) reads the gust at the start. It's a speed, so it isn't turned.
HRRR_GUST = {"gust": (S.HRRR, 0, ":GUST:surface:anl:")}
RTMA_FIELDS = {"u": (RTMA, 0, ":UGRD:10 m above ground:anl:"), "v": (RTMA, 0, ":VGRD:10 m above ground:anl:"), "gust": (RTMA, 0, ":GUST:10 m above ground:anl:"),
               "t2": (RTMA, 0, ":TMP:2 m above ground:anl:"), "dpt": (RTMA, 0, ":DPT:2 m above ground:anl:")}


def grib_hours(fire: str, source: str, dest: Path, fields: dict, turn: tuple[str, str] | None) -> None:
    """Hourly fields over a fire's box, on the hours of its HRRR file, a message at a time. An hour with a field missing is left out, and `times` says which came."""
    import eccodes
    from pyproj import Transformer

    if dest.exists():
        return
    x0, y0, x1, y1 = S.domain(fire)
    lon_b, lat_b = Transformer.from_crs(S.UTM, "EPSG:4326", always_xy=True).transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    crop, kept, lat_c, lon_c, lov, latin, grid_rel = None, [], None, None, None, None, False
    out = {k: [] for k in fields}
    for t in pd.date_range(S.start_utc(fire).floor("h") - pd.Timedelta(hours=1), periods=S.HRRR_HOURS + 2, freq="h"):
        idx, hour = {}, {}
        try:
            for k, (template, shift, tag) in fields.items():
                run = t + pd.Timedelta(hours=shift)
                url = template.format(ymd=run.strftime("%Y%m%d"), hh=run.hour)
                lines = idx.setdefault(url, S.fetch(url + ".idx").decode().strip().splitlines())
                i = next(n for n, line in enumerate(lines) if tag in line)
                end = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
                h = eccodes.codes_new_from_message(S.fetch(url, f"{lines[i].split(':')[1]}-{end}"))
                try:
                    nj, ni = eccodes.codes_get(h, "Ny"), eccodes.codes_get(h, "Nx")
                    vals = eccodes.codes_get_values(h).reshape(nj, ni)
                    if crop is None:
                        lat = eccodes.codes_get_array(h, "latitudes").reshape(nj, ni)
                        lon = eccodes.codes_get_array(h, "longitudes").reshape(nj, ni)
                        lon = np.where(lon > 180, lon - 360, lon)
                        jj, ii = np.nonzero((lat >= min(lat_b) - 0.06) & (lat <= max(lat_b) + 0.06) & (lon >= min(lon_b) - 0.06) & (lon <= max(lon_b) + 0.06))
                        crop = (slice(jj.min(), jj.max() + 1), slice(ii.min(), ii.max() + 1))
                        lat_c, lon_c = lat[crop], lon[crop]
                        lov, latin = eccodes.codes_get(h, "LoVInDegrees"), eccodes.codes_get(h, "Latin1InDegrees")
                        grid_rel = bool(eccodes.codes_get(h, "uvRelativeToGrid"))
                finally:
                    eccodes.codes_release(h)
                hour[k] = vals[crop].astype(np.float32)
        except (RuntimeError, StopIteration) as e:
            print(fire, source, t, "left out:", type(e).__name__, flush=True)
            continue
        kept.append(t)
        for k, v in hour.items():
            out[k].append(v)
    a = {k: np.array(v) for k, v in out.items()}
    if grid_rel and turn:  # the same turn as the study's hrrr()
        ang = np.deg2rad(np.sin(np.deg2rad(latin)) * (((lon_c - lov) + 180) % 360 - 180))
        u, v = a[turn[0]], a[turn[1]]
        a[turn[0]], a[turn[1]] = np.cos(ang) * u + np.sin(ang) * v, -np.sin(ang) * u + np.cos(ang) * v
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.stem + ".tmp.npz")
    np.savez_compressed(tmp, times=np.array(kept, "datetime64[s]").astype(np.int64), lat=lat_c, lon=lon_c, **{k: v.astype(np.float32) for k, v in a.items()})
    tmp.rename(dest)
    record(source, dest, fields[next(iter(fields))][0], hours=len(kept))


IMAGERY_DAYS = 90
SCENES = {"landsat": 10, "sentinel2": 10, "sentinel1": 6}
CLOUD = 40
STAC = {
    "landsat": ("https://planetarycomputer.microsoft.com/api/stac/v1/search", "landsat-c2-l2", {"platform": {"in": ["landsat-8", "landsat-9"]}, "eo:cloud_cover": {"lt": CLOUD}},
                ("blue", "green", "red", "nir08", "swir16", "swir22", "qa_pixel"), True),
    "sentinel2": ("https://earth-search.aws.element84.com/v1/search", "sentinel-2-l2a", {"eo:cloud_cover": {"lt": CLOUD}},
                  ("blue", "green", "red", "nir", "nir08", "swir16", "swir22", "scl"), False),
    "sentinel1": ("https://planetarycomputer.microsoft.com/api/stac/v1/search", "sentinel-1-rtc", {}, ("vv", "vh"), True),
}
NEAREST = ("qa_pixel", "scl")


def before_fire(items: list[dict], start: pd.Timestamp, keep: int) -> list[dict]:
    """The latest scenes taken before ignition, whatever a catalogue's search let through."""
    taken = [(pd.Timestamp(i["properties"]["datetime"]).tz_convert("UTC").tz_localize(None), i) for i in items]
    return [i for t, i in sorted((x for x in taken if x[0] < start), key=lambda x: x[0], reverse=True)[:keep]]


def search(url: str, collection: str, query: dict, bbox: list[float], t0: pd.Timestamp, t1: pd.Timestamp) -> list[dict]:
    body = {"collections": [collection], "bbox": bbox, "limit": 200, "datetime": f"{t0.isoformat()}Z/{t1.isoformat()}Z"}
    if query:
        body["query"] = query
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "User-Agent": S.USER_AGENT})
    for k in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["features"]
        except Exception:  # noqa: BLE001 - retry anything transient
            if k == 4:
                raise
            time.sleep(10 * (k + 1))
    return []


def sas(collection: str) -> str:
    """A read token for a Planetary Computer collection, waiting out its rate limit."""
    for k in range(8):
        try:
            return get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}", tries=1)["token"]
        except Exception:  # noqa: BLE001 - usually a 429
            if k == 7:
                raise
            time.sleep(30 * (k + 1))
    return ""


def imagery(fire: str) -> None:
    """The latest scenes before ignition on the fire's own 30 m grid, for fuel state and live moisture. One file per scene."""
    import rasterio
    from pyproj import Transformer
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    start = S.start_utc(fire)
    fuel, tr = S.grid(fire)
    ny, nx = fuel.shape
    west, north = tr.c, tr.f
    lon, lat = Transformer.from_crs(S.UTM, "EPSG:4326", always_xy=True).transform([west, west + nx * S.CELL] * 2, [north, north, north - ny * S.CELL, north - ny * S.CELL])
    bbox = [min(lon), min(lat), max(lon), max(lat)]
    for sensor, (url, collection, query, bands, signed) in STAC.items():
        folder = OUT / "imagery" / fire / sensor
        if (folder / "DONE").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        items = before_fire(search(url, collection, query, bbox, start - pd.Timedelta(days=IMAGERY_DAYS), start), start, SCENES[sensor])
        token, got = sas(collection) if signed else "", time.time()
        taken = 0
        for item in items:
            dest = folder / f"{item['id']}.npz"
            if dest.exists():
                taken += 1
                continue
            if any(item["assets"][b]["href"].startswith("s3://") for b in bands):  # older Sentinel-2 scenes sit in a requester-pays bucket
                print(fire, sensor, item["id"], "left out: requester pays", flush=True)
                continue
            if signed and time.time() - got > 1800:
                token, got = sas(collection), time.time()
            arrays = {}
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="10"):
                for b in bands:
                    href = item["assets"][b]["href"] + (f"?{token}" if signed else "")
                    with rasterio.open(href) as src, WarpedVRT(src, crs=S.UTM, transform=tr, width=nx, height=ny, resampling=Resampling.nearest if b in NEAREST else Resampling.bilinear) as v:
                        arrays[b] = v.read(1)
            if not any(np.count_nonzero(a) for a in arrays.values()):
                continue
            tmp = dest.with_name(dest.stem + ".tmp.npz")
            np.savez_compressed(tmp, taken=str(item["properties"]["datetime"]), cloud=float(item["properties"].get("eo:cloud_cover", np.nan)), **arrays)
            tmp.rename(dest)
            taken += 1
        (folder / "DONE").write_text(f"{taken} scenes\n")
        record(sensor, folder, url, scenes=taken)
        print(fire, sensor, taken, "scenes", flush=True)


STRUCTURES = "https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/USA_Structures_View/FeatureServer/0"


def structures(fire: str) -> None:
    """FEMA and ORNL's building outlines over a town fire, with their use (height is nearly empty). They're CC BY, so the town could move to them.
    Like Microsoft's, some of the imagery postdates the fire, which PROD_DATE and IMAGE_NAME help to check before any use."""
    from pyproj import Transformer

    x0, y0, x1, y1 = S.domain(fire)
    lon, lat = Transformer.from_crs(S.UTM, "EPSG:4326", always_xy=True).transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    layer("structures", STRUCTURES, OUT / "structures" / fire, size=2000, bbox=(min(lon), min(lat), max(lon), max(lat)), holds_fires=False)


CALIFORNIA = (-124.5, 32.4, -114.0, 42.1)
SITE_DAYS = 16
SITE_SENSORS = ("landsat", "sentinel1")


def samples() -> pd.DataFrame:
    """California's live moisture samples since 2016 in one table: Globe-LFMC 2.0, then FEMS for the dates after it. Reading the first needs openpyxl."""
    dest = OUT / "moisture" / "samples.parquet"
    if dest.exists():
        return pd.read_parquet(dest)
    g = pd.read_excel(OUT / "moisture" / "Globe-LFMC-2.0.xlsx", sheet_name="LFMC data")
    g = pd.DataFrame({"lat": g["Latitude (WGS84, EPSG:4326)"], "lon": g["Longitude (WGS84, EPSG:4326)"], "when": pd.to_datetime(g["Sampling date (YYYYMMDD)"], errors="coerce"),
                      "lfmc": g["LFMC value (%)"], "site": g["Site name"], "species": g["Species collected"], "kind": g["Species functional type"], "source": "globe"})
    f = pd.read_parquet(OUT / "moisture" / "samples-fems.parquet")
    f = f[f.sub_category.fillna("").str.lower().ne("dead") & ~f.category.fillna("").str.contains("dead", case=False)]
    f = pd.DataFrame({"lat": f.latitude, "lon": f.longitude, "when": pd.to_datetime(f["sample"], errors="coerce", utc=True).dt.tz_localize(None), "lfmc": f.sample_average_value,
                      "site": f.siteName, "species": f.scientific_name.fillna(f.fuel_type), "kind": f.category, "source": "fems"})
    f = f[f.when > g.when.max()]
    d = pd.concat([g, f], ignore_index=True)
    d = d[(d.when >= pd.Timestamp(YEARS[0], 1, 1)) & d.lon.between(CALIFORNIA[0], CALIFORNIA[2]) & d.lat.between(CALIFORNIA[1], CALIFORNIA[3]) & d.lfmc.notna()]
    d = tidy(d.astype({"site": "string", "species": "string", "kind": "string", "source": "string"})).reset_index(drop=True)
    d.to_parquet(dest)
    print("samples", len(d), "at", d.groupby([d.lat.round(3), d.lon.round(3)]).ngroups, "sites", d.groupby("source").size().to_dict(), flush=True)
    return d


def site_scenes(lat: float, lon: float, dates: pd.Series, sensor: str) -> None:
    """Each scene near a sample's date at one sampling site: the pixel and the median of the 3 x 3 around it, for fitting live moisture."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window

    dest = OUT / "moisture" / "sites" / sensor / f"{lat:.3f}_{lon:.3f}.parquet"
    if dest.exists():
        return
    url, collection, query, bands, signed = STAC[sensor]
    query = {**query, "eo:cloud_cover": {"lt": 70}} if "eo:cloud_cover" in query else query  # a clear pixel can sit under a cloudy scene, and the QA band says which
    near = pd.to_datetime(dates).dt.normalize().drop_duplicates().to_numpy()
    box = [lon - 0.001, lat - 0.001, lon + 0.001, lat + 0.001]
    rows, token, got = [], sas(collection) if signed else "", time.time()
    for year in sorted({pd.Timestamp(t).year for t in near}):
        for item in search(url, collection, query, box, pd.Timestamp(year, 1, 1) - pd.Timedelta(days=SITE_DAYS), pd.Timestamp(year + 1, 1, 1)):
            t = pd.Timestamp(item["properties"]["datetime"]).tz_convert("UTC").tz_localize(None)
            if np.abs((near - np.datetime64(t)) / np.timedelta64(1, "D")).min() > SITE_DAYS:
                continue
            if signed and time.time() - got > 1800:
                token, got = sas(collection), time.time()
            row = {"id": item["id"], "taken": t, "cloud": item["properties"].get("eo:cloud_cover", np.nan)}
            try:
                with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="10"):
                    for b in bands:
                        if b not in item["assets"]:  # some Sentinel-1 scenes carry VV alone, and VV is still a reading
                            row[b] = row[b + "_3x3"] = np.nan
                            continue
                        with rasterio.open(item["assets"][b]["href"] + (f"?{token}" if signed else "")) as src:
                            x, y = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True).transform(lon, lat)
                            r, c = src.index(x, y)
                            v = src.read(1, window=Window(c - 1, r - 1, 3, 3), boundless=True, fill_value=0)
                            row[b] = float(v[1, 1])
                            row[b + "_3x3"] = float(np.median(v))
            except rasterio.errors.RasterioIOError as e:
                print("site", sensor, f"{lat:.3f},{lon:.3f}", item["id"], "left out:", repr(e)[:120], flush=True)
                continue
            rows.append(row)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.stem + ".tmp.parquet")
    pd.DataFrame(rows).to_parquet(tmp)
    tmp.rename(dest)


def sites(lanes: int = 8) -> None:
    """Satellite readings at California's sampling sites near each sample's date. Landsat runs back past every fit fire and Sentinel-1 sees through cloud; Sentinel-2's archive starts too late here."""
    d = samples()
    groups = list(d.groupby([d.lat.round(3), d.lon.round(3)]))
    jobs = [(la, lo, g.when, sensor) for (la, lo), g in groups for sensor in SITE_SENSORS]
    print(len(groups), "sites,", len(jobs), "jobs", flush=True)

    def one(job) -> None:
        try:
            site_scenes(*job)
        except Exception as e:  # noqa: BLE001 - one site's failure is a line, not a stop, and a rerun picks it up
            print("site failed", job[3], job[0], job[1], repr(e)[:200], flush=True)

    with ThreadPoolExecutor(lanes) as ex:
        for k, _ in enumerate(ex.map(one, jobs), 1):
            if k % 50 == 0:
                print("sites", k, "of", len(jobs), flush=True)
    for sensor in SITE_SENSORS:
        folder = OUT / "moisture" / "sites" / sensor
        record(sensor, folder, STAC[sensor][0], sites=len(list(folder.glob("*.parquet"))))


STEPS = {"hrrr": lambda f: grib_hours(f, "hrrr", OUT / "hrrr" / f"{f}.npz", HRRR_EXTRA, ("u80", "v80")),
         "rtma": lambda f: grib_hours(f, "rtma", OUT / "rtma" / f"{f}.npz", RTMA_FIELDS, ("u", "v")),
         "gust": lambda f: grib_hours(f, "hrrr", OUT / "hrrr-gust" / f"{f}.npz", HRRR_GUST, None),
         "imagery": imagery, "structures": structures}


def spawn(step: str, fire: str) -> tuple[str, int]:
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / f"sources-{step}-{fire}.log", "a") as log:
        return fire, subprocess.run([*module("sources"), "one", step, fire], stdout=log, stderr=subprocess.STDOUT).returncode


def per_fire(step: str, lanes: int) -> None:
    """A step for every fire that isn't sealed, one process each, since each points the study's functions at its own fire."""
    from .graph import town_fires

    fires = town_fires() if step == "structures" else everything()
    with ThreadPoolExecutor(lanes) as ex:
        for k, (fire, code) in enumerate(ex.map(lambda f: spawn(step, f), fires), 1):
            print(f"{step} {k}/{len(fires)} {fire}{'' if code == 0 else f' FAILED (exit {code})'}", flush=True)


def status() -> None:
    if not MANIFEST.exists():
        print("nothing yet")
        return
    m = pd.read_csv(MANIFEST)
    for source, g in m.groupby("source"):
        print(f"{source:10s} {len(g):6d} entries  {g.bytes.fillna(0).sum() / 1e9:8.2f} GB  {g.licence.iat[0]}")
    for root in (OUT, HOLDS_SEALED):
        if root.exists():
            print(root.relative_to(ENGINE), subprocess.run(["du", "-sh", str(root)], capture_output=True, text=True).stdout.split()[0])


JOBS = {"gridmet": gridmet, "history": history, "mtbs": mtbs, "frap": frap, "lines": lines, "nirops": nirops, "moisture": moisture, "fems": fems, "sites": sites, "warnings": warnings, "tiger": tiger, "reports": reports, "annaburroo": annaburroo}

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "status":
        status()
    elif a[0] == "one":
        point_at(a[2])
        STEPS[a[1]](a[2])
    elif a[0] in STEPS:
        per_fire(a[0], int(a[1]) if len(a) > 1 else 3)
    else:
        JOBS[a[0]](*(int(x) for x in a[1:2]))
