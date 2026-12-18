"""The fire register: every California wildfire the engine could fit on or be tested on, and why each is in or out.

    python -m flamelength.register universe maps wind build

    universe   California wildfires of 300 acres or more from WFIGS, 2017 on, with Southern California's records from
               socal.py's table that WFIGS lacks. A fire needs a point of origin and a discovery time.
    maps       every perimeter record's time, size and rough place (no shapes) from GeoMAC 2017-2019, FEDS 2018-2021
               and NIFC's archive 2022-2025. The API has no FEDS for California in 2017 or from 2022, and NIFC's archive
               starts in 2022.
    wind       HRRR's 90th-percentile 10 m wind in a 13-cell box around each origin, every 3 h over the first 12 h.
    build      the register: each fire's maps, windstorm and status, with the study's 23 fires as they stand.

Nothing here reads a perimeter's shape or scores anything, so it can run before fires are sealed. Status is one of study,
exam, complex, duplicate, thin (fewer than 2 maps in 48 h), calm (under the wind rule), or candidate.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .common import DATA, HOME, REGISTER, S

CACHE = HOME / "register-cache"
NIFC = S.NIFC
WFIGS = NIFC + "WFIGS_Incident_Locations/FeatureServer/0"
GEOMAC = {2017: "Historic_Geomac_Perimeters_2017", 2018: "Historic_Geomac_Perimeters_2018",
          2019: "Historic_GeoMAC_Perimeters_2019"}
ODA_YEARS = (2022, 2023, 2024, 2025)
FEDS = "https://openveda.cloud/api/features/collections/public.eis_fire_lf_perimeter_archive/items"
MIN_ACRES = 300
MIN_MAPS = 2
WIND_RULE = 8.0  # m/s; the lowest of the study's 23 fires is Maria, at 8.4 on hourly data
WINDOW_H = 48
STORM_GAP = pd.Timedelta(days=3)
COMPLEX = "COMPLEX|LIGHTNING| CMPLX|LTNG"
HRRR = S.HRRR
DINS_INCIDENTS = CACHE / "dins-incidents.parquet"


def get(url: str, params: dict | None = None, tries: int = 5) -> dict:
    u = url + ("?" + urllib.parse.urlencode(params) if params else "")
    for k in range(tries):
        try:
            req = urllib.request.Request(u, headers={"User-Agent": S.USER_AGENT})
            with urllib.request.urlopen(req, timeout=150) as r:
                return json.load(r)
        except Exception:  # noqa: BLE001 - retry anything transient
            if k == tries - 1:
                raise
            time.sleep(4 * (k + 1))


def page(url: str, params: dict) -> list[dict]:
    rows, off = [], 0
    while True:
        d = get(url, {**params, "resultOffset": off, "resultRecordCount": 2000, "f": "json"})
        if "error" in d:
            raise RuntimeError(d["error"])
        feats = d.get("features", [])
        rows += feats
        off += len(feats)
        if not feats or not d.get("exceededTransferLimit"):
            return rows


def km(lat0, lon0, lat, lon):
    """Distance in km, near enough for matching a fire to its maps."""
    return 111.0 * np.hypot(lat - lat0, (lon - lon0) * np.cos(np.radians(lat0)))


def region(lat, lon) -> np.ndarray:
    """Southern California by socal.py's box, then the rest of the state split at 37.5 N: a windstorm is local to one."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    return np.where((lat <= 35) & (lon >= -120.6), "socal", np.where(lat < 37.5, "central", "north"))


def storms(t: pd.Series, reg) -> pd.Series:
    """Windstorm labels: fires in one region with under STORM_GAP between each and the next, named by region and first day."""
    d = pd.DataFrame({"t": pd.to_datetime(t), "reg": reg}, index=t.index).sort_values("t")
    out = pd.Series(index=t.index, dtype=object)
    for r, g in d.groupby("reg"):
        group = (g.t.diff() >= STORM_GAP).cumsum()
        first = g.groupby(group).t.transform("min")
        out[g.index] = [f"{r}-{x:%Y-%m-%d}" for x in first]
    return out


def universe() -> pd.DataFrame:
    rows = page(WFIGS + "/query", {
        "where": f"POOState='US-CA' AND IncidentTypeCategory='WF' AND (FinalAcres>={MIN_ACRES} OR IncidentSize>={MIN_ACRES}) "
                 "AND FireDiscoveryDateTime>=DATE '2017-01-01' AND FireDiscoveryDateTime<DATE '2026-01-01'",
        "outFields": "IrwinID,IncidentName,FireDiscoveryDateTime,FinalAcres,IncidentSize,InitialLatitude,InitialLongitude",
        "returnGeometry": "true", "outSR": 4326})
    u = pd.DataFrame([{**f["attributes"], "x": f.get("geometry", {}).get("x"), "y": f.get("geometry", {}).get("y")} for f in rows])
    u["key"] = u.IrwinID.fillna("").str.strip("{}").str.upper()
    u["name"] = u.IncidentName.fillna("").str.upper().str.strip()
    u["t"] = pd.to_datetime(u.FireDiscoveryDateTime, unit="ms")
    u["acres"] = u[["FinalAcres", "IncidentSize"]].max(axis=1)
    u["lon"], u["lat"] = u.x.fillna(u.InitialLongitude), u.y.fillna(u.InitialLatitude)
    u["source"] = "wfigs"
    u = u.dropna(subset=["lat", "lon", "t"]).drop_duplicates("key")[["key", "name", "t", "lat", "lon", "acres", "source"]]
    # socal.py's table holds Southern California's fires from the fire-occurrence database, some of them missing from WFIGS.
    f = pd.read_parquet(DATA / "la-fire-risk" / "fires.parquet")
    f = f[(f.year >= 2017) & (f.year <= 2025) & (f.acres >= MIN_ACRES) & f.hour.notna() & (f.source == "fpa")].copy()
    local = pd.to_datetime(f.date).dt.tz_localize(None) + pd.to_timedelta(f.hour, unit="h")
    f["t"] = local.dt.tz_localize(S.PACIFIC, ambiguous=True, nonexistent="shift_forward").dt.tz_convert("UTC").dt.tz_localize(None)
    extra = []
    for r in f.itertuples():
        near = km(r.lat, r.lon, u.lat.values, u.lon.values) < 8
        close = np.abs((u.t - r.t) / pd.Timedelta(days=1)) < 2
        if not (near & close).any():
            extra.append({"key": str(r.id), "name": str(r.name).upper().strip(), "t": r.t, "lat": r.lat, "lon": r.lon,
                          "acres": r.acres, "source": "fod"})
    u = pd.concat([u, pd.DataFrame(extra)], ignore_index=True)
    u.to_parquet(CACHE / "universe.parquet")
    print("universe", len(u), u.source.value_counts().to_dict(), u.groupby(u.t.dt.year).size().to_dict())
    return u


def maps(geomac_where: str = "state='CA'", feds_bbox: str = "-124.5,32.5,-114,42.1") -> None:
    dest = CACHE / "maps.parquet"
    if not dest.exists():
        rows = []
        for yr, lay in GEOMAC.items():
            for f in page(NIFC + lay + "/FeatureServer/0/query", {
                    "where": geomac_where, "outFields": "incidentname,irwinid,perimeterdatetime,datecurrent,gisacres,mapmethod,uniquefireidentifier",
                    "returnGeometry": "false", "returnCentroid": "true", "outSR": 4326}):
                a, c = f["attributes"], f.get("centroid") or {}
                rows.append({"src": "geomac", "year": yr, "name": a.get("incidentname"), "irwin": (a.get("irwinid") or "").strip("{}").upper(),
                             "t": a.get("perimeterdatetime") or a.get("datecurrent"), "acres": a.get("gisacres"), "method": a.get("mapmethod"),
                             "lon": c.get("x"), "lat": c.get("y"), "key": a.get("uniquefireidentifier")})
        for yr in ODA_YEARS:
            lay = f"Operational_Data_Archive_{yr}/FeatureServer/{7 if yr <= 2023 else 6}/query"
            for f in page(NIFC + lay, {"where": "FeatureCategory='Wildfire Daily Fire Perimeter'",
                                       "outFields": "IncidentName,IRWINID,DateCurrent,PolygonDateTime,GISAcres,MapMethod",
                                       "returnGeometry": "false", "returnCentroid": "true", "outSR": 4326}):
                a, c = f["attributes"], f.get("centroid") or {}
                rows.append({"src": "nifc", "year": yr, "name": a.get("IncidentName"), "irwin": (a.get("IRWINID") or "").strip("{}").upper(),
                             "t": a.get("DateCurrent") or a.get("PolygonDateTime"), "acres": a.get("GISAcres"), "method": a.get("MapMethod"),
                             "lon": c.get("x"), "lat": c.get("y"), "key": None})
        m = pd.DataFrame(rows)
        m["t"] = pd.to_datetime(m.t, unit="ms", errors="coerce")
        m.to_parquet(dest)
    dest = CACHE / "feds.parquet"
    if not dest.exists():
        rows = []
        for yr in (2018, 2019, 2020, 2021):
            url, params = FEDS, {"bbox": feds_bbox, "datetime": f"{yr}-01-01T00:00:00Z/{yr}-12-31T23:59:59Z",
                                 "limit": 1000, "properties": "fireid,farea,t", "bbox-only": "true"}
            while url:
                d = get(url, params) if params else get(url)
                for ft in d["features"]:
                    cs = np.array((ft.get("geometry") or {}).get("coordinates", [[]])[0], dtype=float).reshape(-1, 2)
                    p = ft["properties"]
                    rows.append({"fireid": f"{yr}-{p['fireid']}", "year": yr, "t": p["t"], "farea": p["farea"],
                                 "lon": cs[:, 0].mean() if len(cs) else None, "lat": cs[:, 1].mean() if len(cs) else None})
                url, params = next((lk["href"] for lk in d.get("links", []) if lk.get("rel") == "next"), None), None
        f = pd.DataFrame(rows)
        f["t"] = pd.to_datetime(f.t)
        f.to_parquet(dest)


def match(u: pd.DataFrame) -> pd.DataFrame:
    """Each fire's perimeter records in its first 48 hours, by IRWIN id, else by name and place, else by place for an unnamed fire."""
    m = pd.read_parquet(CACHE / "maps.parquet")
    m = m[m.t.notna() & ~m.method.fillna("").str.startswith("Auto") & (m.acres.fillna(0) > 0)].copy()
    m.loc[m.src == "geomac", "t"] += pd.Timedelta(hours=8)  # GeoMAC stores Pacific wall-clock time as UTC
    m["iname"] = m.name.fillna("").str.upper().str.strip()
    m["hour"] = m.t.dt.floor("h")
    by_irwin = dict(tuple(m[m.irwin != ""].groupby("irwin")))
    by_year = dict(tuple(m.groupby(m.t.dt.year)))
    f = pd.read_parquet(CACHE / "feds.parquet")
    f["when"] = f.t.dt.normalize() + pd.to_timedelta(np.where(f.t.dt.hour < 12, 9.5, 21.5), unit="h")  # the passes, in UTC
    events = f.groupby("fireid").agg(t0=("when", "min"), lat=("lat", "first"), lon=("lon", "first"), area=("farea", "max")).reset_index()
    steps = dict(tuple(f.groupby("fireid")))
    rows = []
    for r in u.itertuples():
        t0, t1 = r.t - pd.Timedelta(hours=2), r.t + pd.Timedelta(hours=WINDOW_H)
        pool = [by_irwin[r.key]] if r.key in by_irwin else []
        ys = by_year.get(r.t.year)
        if ys is not None:
            c = ys[ys.iname == r.name] if r.name else ys[np.abs((ys.t - r.t) / pd.Timedelta(days=1)) < 3]
            if len(c):
                c = c[km(r.lat, r.lon, c.lat.values, c.lon.values) < (40 if r.name else 10)]
                if len(c):
                    pool.append(c)
        row = {"key": r.key, "geomac_uid": None, "oda_name": None, "geomac_maps": 0, "oda_maps": 0, "feds_steps": 0}
        if pool:
            a = pd.concat(pool).drop_duplicates()
            for src, col in (("geomac", "geomac_maps"), ("nifc", "oda_maps")):
                b = a[a.src == src]
                if len(b):
                    if src == "geomac":
                        row["geomac_uid"] = b.key.mode().iat[0] if b.key.notna().any() else None
                    else:
                        row["oda_name"] = b.iname.mode().iat[0]
                    row[col] = b[(b.t >= t0) & (b.t <= t1)].hour.nunique()
        c = events[np.abs((events.t0 - r.t) / pd.Timedelta(hours=1)) <= 36]
        if len(c):
            c = c[km(r.lat, r.lon, c.lat.values, c.lon.values) < 25]
            if len(c):
                st = steps[c.iloc[int(np.argmax(c.area.values))].fireid]
                row["feds_steps"] = st[(st.when >= t0) & (st.when <= t1)].when.nunique()
        rows.append(row)
    return pd.DataFrame(rows)


def wind() -> None:
    """HRRR's strongest 90th-percentile wind in a 13-cell box around each origin, read every 3 h over the first 12 h."""
    import eccodes

    u = pd.read_parquet(CACHE / "universe.parquet")
    study = pd.DataFrame([{"key": k, "t": S.start_utc(k), "lat": v["lat"], "lon": v["lon"]} for k, v in S.ALL_FIRES.items()])
    todo = pd.concat([u[["key", "t", "lat", "lon"]], study], ignore_index=True)
    done = pd.read_parquet(CACHE / "wind.parquet") if (CACHE / "wind.parquet").exists() else pd.DataFrame(columns=["key", "p90_peak", "hours"])
    if (CACHE / "wind-seed.parquet").exists() and not len(done):
        done = pd.read_parquet(CACHE / "wind-seed.parquet").rename(columns={"irwin": "key"})
    todo = todo[~todo.key.isin(done[done.p90_peak.notna()].key)]
    print("wind to read:", len(todo), flush=True)
    grid, lock = {}, threading.Lock()

    def fetch(url, rng=None):
        for k in range(4):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={rng}"} if rng else {})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                time.sleep(2 * (k + 1))
            except Exception:  # noqa: BLE001
                time.sleep(2 * (k + 1))
        return None

    def field(url, tag, lines):
        for i, line in enumerate(lines):
            if tag in line:
                a, b = int(line.split(":")[1]), int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
                buf = fetch(url, f"{a}-{b}")
                if buf is None:
                    return None
                h = eccodes.codes_new_from_message(buf)
                nj, ni = eccodes.codes_get(h, "Ny"), eccodes.codes_get(h, "Nx")
                with lock:
                    if "lon" not in grid:
                        lat = eccodes.codes_get_array(h, "latitudes").reshape(nj, ni)
                        lon = eccodes.codes_get_array(h, "longitudes").reshape(nj, ni)
                        grid.update(lat=lat, lon=np.where(lon > 180, lon - 360, lon))
                v = eccodes.codes_get_values(h).reshape(nj, ni)
                eccodes.codes_release(h)
                return v
        return None

    def one(r):
        peak = []
        for dh in (0, 3, 6, 9, 12):
            t = (r.t + pd.Timedelta(hours=dh)).floor("h")
            url = HRRR.format(ymd=t.strftime("%Y%m%d"), hh=t.hour)
            idx = fetch(url + ".idx")
            if idx is None:
                continue
            lines = idx.decode().strip().split("\n")
            a, b = field(url, ":UGRD:10 m above ground:", lines), field(url, ":VGRD:10 m above ground:", lines)
            if a is None or b is None:
                continue
            d = (grid["lat"] - r.lat) ** 2 + ((grid["lon"] - r.lon) * np.cos(np.radians(r.lat))) ** 2
            j, i = np.unravel_index(np.argmin(d), d.shape)
            peak.append(float(np.percentile(np.hypot(a, b)[max(j - 6, 0):j + 7, max(i - 6, 0):i + 7], 90)))
        return r.key, (max(peak) if peak else np.nan), len(peak)

    out = []
    with ThreadPoolExecutor(12) as ex:
        for res in ex.map(one, list(todo.itertuples())):
            out.append(res)
    new = pd.DataFrame(out, columns=["key", "p90_peak", "hours"])
    pd.concat([done[["key", "p90_peak", "hours"]], new], ignore_index=True).drop_duplicates("key", keep="last").to_parquet(CACHE / "wind.parquet")
    print("wind read", new.p90_peak.notna().sum(), "of", len(new))


def dins_incidents() -> pd.DataFrame:
    """CAL FIRE's inspected fires: name, start date, and structures destroyed."""
    if DINS_INCIDENTS.exists():
        return pd.read_parquet(DINS_INCIDENTS)
    stats = [{"statisticType": "count", "onStatisticField": "OBJECTID", "outStatisticFieldName": "n"}]
    d = get(S.DINS, {"where": "DAMAGE LIKE 'Destroyed%'", "groupByFieldsForStatistics": "INCIDENTNAME,INCIDENTSTARTDATE",
                     "outStatistics": json.dumps(stats), "f": "json", "resultRecordCount": 2000})
    t = pd.DataFrame([f["attributes"] for f in d["features"]])
    t["day"] = pd.to_datetime(t.INCIDENTSTARTDATE, unit="ms", errors="coerce").dt.strftime("%Y-%m-%d")
    t = t.rename(columns={"INCIDENTNAME": "dins_name", "n": "destroyed"})[["dins_name", "day", "destroyed"]].dropna()
    t.to_parquet(DINS_INCIDENTS)
    return t


def attach_dins(r: pd.DataFrame) -> pd.DataFrame:
    """Each fire's inspections, by name and a start within 3 days."""
    t = dins_incidents()
    t = t.assign(key_name=t.dins_name.str.upper().str.replace(r"\s*FIRE$", "", regex=True).str.strip(), when=pd.to_datetime(t.day))
    out = {"dins_name": [], "dins_day": [], "destroyed": []}
    for x in r.itertuples():
        c = t[(np.abs((t.when - x.t) / pd.Timedelta(days=1)) <= 3)]
        c = c[np.array([bool(x.name) and (x.name == k or x.name.startswith(k + " ")) for k in c.key_name], dtype=bool)]
        c = c.sort_values("destroyed", ascending=False)
        out["dins_name"].append(c.dins_name.iat[0] if len(c) else None)
        out["dins_day"].append(c.day.iat[0] if len(c) else None)
        out["destroyed"].append(int(c.destroyed.iat[0]) if len(c) else 0)
    return r.assign(**out)


def duplicates(u: pd.DataFrame) -> pd.Series:
    """Records of one fire: within 8 km and 2 days of a larger record. The larger stands."""
    order = u.sort_values("acres", ascending=False)
    dup = pd.Series(False, index=u.index)
    kept: list = []
    for r in order.itertuples():
        for k in kept:
            if abs((r.t - k.t) / pd.Timedelta(days=1)) < 2 and km(r.lat, r.lon, k.lat, k.lon) < 8:
                dup[r.Index] = True
                break
        else:
            kept.append(r)
    return dup


def slug(name: str, year: int) -> str:
    s = "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-")
    while "--" in s:
        s = s.replace("--", "-")
    return f"{s or 'unnamed'}-{year}"


def build() -> pd.DataFrame:
    u = pd.read_parquet(CACHE / "universe.parquet").reset_index(drop=True)
    # The study's 23 fires stand as the study has them; records of them here are dropped.
    study = []
    for fire, spec in S.ALL_FIRES.items():
        t = S.start_utc(fire)
        near = (km(spec["lat"], spec["lon"], u.lat.values, u.lon.values) < 15) & (np.abs((u.t - t) / pd.Timedelta(days=1)) < 2.5)
        same = u.name.str.replace(" ", "") == spec["name"].replace(" ", "")
        # WFIGS also lists Lilac as LILAC 5, at the same minute and place
        renamed = (km(spec["lat"], spec["lon"], u.lat.values, u.lon.values) < 15) & (np.abs((u.t - t) / pd.Timedelta(hours=1)) < 6)
        renamed &= u.name.str.startswith(spec["name"])
        hit = u[near & (same | (u.name == "")) | renamed]
        u = u.drop(index=hit.index)
        study.append({"key": fire, "fire": fire, "name": spec["name"], "t": t, "lat": spec["lat"], "lon": spec["lon"],
                      "acres": hit.acres.max() if len(hit) else np.nan, "source": "study",
                      "status": "exam" if fire in S.EXAM else "study"})
    u = u.reset_index(drop=True)
    u = u.merge(match(u), on="key", how="left")
    u["maps"] = u[["geomac_maps", "oda_maps", "feds_steps"]].max(axis=1)
    u["dup"] = duplicates(u)
    w = pd.read_parquet(CACHE / "wind.parquet")
    u = u.merge(w[["key", "p90_peak"]], on="key", how="left")
    u["status"] = "candidate"
    u.loc[u.p90_peak.fillna(0) < WIND_RULE, "status"] = "calm"
    u.loc[u.maps < MIN_MAPS, "status"] = "thin"
    u.loc[u.dup, "status"] = "duplicate"
    u.loc[u.name.str.contains(COMPLEX), "status"] = "complex"
    u["fire"] = [slug(n, y) for n, y in zip(u.name, u.t.dt.year, strict=True)]
    # An id is unique, and the study's own ids stay its fires': a repeat of either takes a number.
    repeats = u.groupby("fire").cumcount() + u.fire.isin(S.ALL_FIRES)
    u["fire"] = [f if k == 0 else f"{f}-{k + 1}" for f, k in zip(u.fire, repeats, strict=True)]
    s = pd.DataFrame(study).merge(w[["key", "p90_peak"]], on="key", how="left")
    r = pd.concat([u, s], ignore_index=True)
    live = r.status.isin(["candidate", "study", "exam"])
    r["storm"] = None
    r.loc[live, "storm"] = storms(r.t[live], region(r.lat[live], r.lon[live]))
    r["socal"] = region(r.lat, r.lon) == "socal"
    r = attach_dins(r)
    r.to_parquet(REGISTER)
    print(r.groupby(["status", "socal"]).size().unstack(fill_value=0).to_string())
    print("windstorms among the live fires:", r.storm.nunique())
    return r


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    for step in sys.argv[1:]:
        {"universe": universe, "maps": maps, "wind": wind, "build": build}[step]()
