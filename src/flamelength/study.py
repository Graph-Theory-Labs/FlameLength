"""The Southern California study: its fires, the fetchers for a fire's maps, fuels and weather, and what the scorer reads.

The engine grew out of a study of Southern California's wind-driven fires, and keeps that study's fires, fetchers and measures.
FIRES are its 19 training fires, each with timed perimeters, and EXAM the four fires of the 7-9 January 2025 windstorm, which the
study held out as its own exam. A model starts from the reported ignition point and time and is scored at every mapped perimeter in
the first 48 hours: overlap with the mapped burned area (Sorensen) and area ratio. The study scored ELMFIRE this way, and those
stored scores are what the engine's are set beside. Nothing here runs ELMFIRE.

    python -m flamelength.study <step> [fire]

Steps, in the order a fire needs them: perims, then goes.py's arrival, then perims-qc, fuels, crops, dins, buildings, roads, hrrr.
With no fire named a step runs on all 19. Each caches under la-fire-spread/<fire>/ in the data root. For any other fire, fetch.py
points these same functions at the fire's folder under fire-engine/fires/ (common.configure), one fire to a process.

dins fetches CAL FIRE's damage inspections and buildings fetches Microsoft's building outlines. Neither comes with this package:
read each owner's terms before using what they return.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/la-fire-spread")  # common.py points this at the data root, and at another folder for a fire from the register
PACIFIC = "America/Los_Angeles"
UTM = "EPSG:32611"  # all of Southern California lies in UTM zone 11
NIFC = "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"

# Training fires: ignition (local time, point of origin) and where their timed perimeters are
# kept. Points are the fire-occurrence database's (FPA FOD), else WFIGS's or CAL FIRE's
# incident list; Blue Ridge's FPA point lies 4.5 km from its first VIIRS perimeter and GOES
# pixels, so CAL FIRE's, inside both, is used. Times: FPA FOD, CAL FIRE and WFIGS disagree by up to two hours on several
# fires, so each was checked against the first GOES fire detection within 6 km
# (goes.py reads the detections). A reported time no later than 15 minutes after
# that detection is kept; where every report comes later (Tick, Easy, Maria, Cave), the
# detection's scan time is the start. GOES-16's archive has a gap in December 2017, where
# CAL FIRE's time, which matches the press reports, is used (FPA FOD's is two hours later
# for Thomas, Creek and Saddleridge, the last of which GOES confirms). Perimeter sources:
# ("oda", year) NIFC's operational archive, ("geomac", year, fire id) the GeoMAC archive,
# ("feds",) NASA's 12-hourly VIIRS perimeters. Highland (30 October 2023) was dropped: its
# only perimeter in the first two days is an auto-generated circle.
FIRES = {
    "thomas-2017": {"name": "THOMAS", "start": "2017-12-04 18:28", "lat": 34.425278, "lon": -119.060278,
                    "perims": [("geomac", 2017, "2017-CAVNC-103156")], "dins": ("Thomas", "2017-12-04")},
    "creek-2017": {"name": "CREEK", "start": "2017-12-05 03:44", "lat": 34.322222, "lon": -118.341389,
                   "perims": [("geomac", 2017, "2017-CALAC-362189")], "dins": ("Creek", "2017-12-05")},
    "rye-2017": {"name": "RYE", "start": "2017-12-05 09:32", "lat": 34.457681, "lon": -118.582677,
                 "perims": [("geomac", 2017, "2017-CALAC-362441")]},
    "lilac-2017": {"name": "LILAC", "start": "2017-12-07 11:15", "lat": 33.3237, "lon": -117.163,
                   "perims": [("geomac", 2017, "2017-CAMVU-024612")], "dins": ("Lilac", "2017-12-07")},
    "canyon2-2017": {"name": "CANYON 2", "start": "2017-10-09 09:51", "lat": 33.86528, "lon": -117.72,
                     "perims": [("geomac", 2017, "2017-CAORC-110494")], "dins": ("Canyon 2", "2017-10-09")},
    "woolsey-2018": {"name": "WOOLSEY", "start": "2018-11-08 14:24", "lat": 34.24, "lon": -118.6997,
                     "perims": [("geomac", 2018, "2018-CAVNC-091023"), ("feds",)], "dins": ("Woolsey", "2018-11-08")},
    "hill-2018": {"name": "HILL", "start": "2018-11-08 14:03", "lat": 34.22685, "lon": -118.93444,
                  "perims": [("geomac", 2018, "2018-CAVNC-090993")]},
    "saddleridge-2019": {"name": "SADDLERIDGE", "start": "2019-10-10 21:02", "lat": 34.328333, "lon": -118.480278,
                         "perims": [("geomac", 2019, "2019-CALFD-001582"), ("feds",)],
                         "dins": ("Saddleridge", "2019-10-10")},
    "tick-2019": {"name": "TICK", "start": "2019-10-24 13:56", "lat": 34.472778, "lon": -118.367778,
                  "perims": [("geomac", 2019, "2019-CALAC-326166"), ("feds",)], "dins": ("Tick", "2019-10-24")},
    "easy-2019": {"name": "EASY", "start": "2019-10-30 06:16", "lat": 34.281667, "lon": -118.803056,
                  "perims": [("feds",)]},
    "maria-2019": {"name": "MARIA", "start": "2019-10-31 19:31", "lat": 34.337222, "lon": -119.053333,
                   "perims": [("geomac", 2019, "2019-CAVNC-090135"), ("feds",)]},
    "cave-2019": {"name": "CAVE", "start": "2019-11-25 16:46", "lat": 34.514444, "lon": -119.792778,
                  "perims": [("geomac", 2019, "2019-CALPF-002908"), ("feds",)]},
    "silverado-2020": {"name": "SILVERADO", "start": "2020-10-26 06:49", "lat": 33.752705, "lon": -117.686602,
                       "perims": [("feds",)], "dins": ("Silverado", "2020-10-26")},
    "blueridge-2020": {"name": "BLUE RIDGE", "start": "2020-10-26 12:56", "lat": 33.877257, "lon": -117.675067,
                       "perims": [("feds",)], "dins": ("Blue Ridge", "2020-10-26")},
    "bond-2020": {"name": "BOND", "start": "2020-12-02 22:14", "lat": 33.743611, "lon": -117.616389,
                  "perims": [("feds",)], "dins": ("Bond", "2020-12-02")},
    "mountain-2024": {"name": "MOUNTAIN", "start": "2024-11-06 09:00", "lat": 34.315278, "lon": -118.971111,
                      "perims": [("oda", 2024)], "dins": ("Mountain", "2024-11-06")},
    "franklin-2024": {"name": "FRANKLIN", "start": "2024-12-09 22:50", "lat": 34.06343, "lon": -118.69642,
                      "perims": [("oda", 2024)], "dins": ("Franklin", "2024-12-09")},
    "hughes-2025": {"name": "HUGHES", "start": "2025-01-22 10:37", "lat": 34.551719, "lon": -118.57574,
                    "perims": [("oda", 2025)]},
    "border2-2025": {"name": "BORDER 2", "start": "2025-01-23 13:58", "lat": 32.600524, "lon": -116.841271,
                     "perims": [("oda", 2025)]},
}


# The study's own exam: the fires of the 7-9 January 2025 windstorm, never in FIRES, so nothing fitted
# or summarised over FIRES ever reads them. Starts and origins are the public records', chosen before any run:
# CAL FIRE's incident list, except Eaton's point (WFIGS's: CAL FIRE's sits 3.4 km east of Eaton Canyon; GOES's first
# pixel is 1.1 km from WFIGS's). Hurst and Kenneth start at their first GOES detection, 14 and 3 minutes before the first
# reports, as Tick, Easy, Maria and Cave do.
EXAM = {
    "palisades-2025": {"name": "PALISADES", "start": "2025-01-07 10:30", "lat": 34.07022, "lon": -118.54453,
                       "perims": [("oda", 2025)], "dins": ("Palisades", "2025-01-07")},
    "eaton-2025": {"name": "EATON", "start": "2025-01-07 18:18", "lat": 34.19163, "lon": -118.10544,
                   "perims": [("oda", 2025)], "dins": ("Eaton", "2025-01-07")},
    "hurst-2025": {"name": "HURST", "start": "2025-01-07 22:11", "lat": 34.32533, "lon": -118.478134,
                   "perims": [("oda", 2025)]},
    "kenneth-2025": {"name": "KENNETH", "start": "2025-01-09 14:36", "lat": 34.185198, "lon": -118.66991,
                     "perims": [("oda", 2025)]},
}
ALL_FIRES = {**FIRES, **EXAM}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get_json(url: str, params: dict | None = None, tries: int = 6, timeout: int = 180) -> dict:
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 - retry anything transient
            log("retry", i + 1, type(e).__name__, str(e)[:120])
            time.sleep(10 * (i + 1))
    raise RuntimeError(f"failed: {url[:200]}")


def fire_dir(fire: str) -> Path:
    d = ROOT / fire
    d.mkdir(parents=True, exist_ok=True)
    return d


def start_utc(fire: str) -> pd.Timestamp:
    return pd.Timestamp(ALL_FIRES[fire]["start"]).tz_localize(PACIFIC).tz_convert("UTC").tz_localize(None)


# --- observed perimeters -----------------------------------------------------------------

def esri_polygon(geom: dict):
    """Shapely geometry from an Esri JSON polygon (rings: outer clockwise, holes anticlockwise)."""
    import shapely

    shells, holes = [], []
    for ring in geom.get("rings", []):
        r = shapely.LinearRing(ring)
        (holes if r.is_ccw else shells).append(r)
    polys = [shapely.Polygon(s) for s in shells]
    for h in holes:
        hp = shapely.Polygon(h)
        for k, p in enumerate(polys):
            if p.contains(hp.representative_point()):
                polys[k] = p.difference(hp)
                break
    return shapely.make_valid(shapely.MultiPolygon(
        [g for p in polys for g in (p.geoms if hasattr(p, "geoms") else [p])]))


GEOMAC = {2017: "Historic_Geomac_Perimeters_2017", 2018: "Historic_Geomac_Perimeters_2018",
          2019: "Historic_GeoMAC_Perimeters_2019"}
FEDS = "https://openveda.cloud/api/features/collections/public.eis_fire_lf_perimeter_archive/items"


def feds_perims(fire: str) -> list[dict]:
    """NASA FEDS fire-event perimeters from VIIRS 375 m detections, every half day (Chen et
    al. 2022). Each step's perimeter holds every detection up to that overpass: 't' at 00:00
    is the night pass of that local date (about 01:30 local solar time), at 12:00 the
    afternoon pass (about 13:30). The event is the one whose first perimeter lies nearest the
    origin."""
    import shapely

    f = ALL_FIRES[fire]
    start = start_utc(fire)
    feats, url = [], FEDS + "?" + urllib.parse.urlencode({
        "bbox": f"{f['lon'] - 0.3},{f['lat'] - 0.3},{f['lon'] + 0.3},{f['lat'] + 0.3}",
        "datetime": f"{(start - pd.Timedelta(hours=12)).isoformat()}Z/{(start + pd.Timedelta(hours=96)).isoformat()}Z",
        "limit": 200})
    while url:
        d = get_json(url)
        feats += d["features"]
        url = next((lk["href"] for lk in d.get("links", []) if lk.get("rel") == "next"), None)
    origin = shapely.Point(f["lon"], f["lat"])
    first = {}
    for ft in feats:
        p = ft["properties"]
        if p["fireid"] not in first or p["t"] < first[p["fireid"]][0]:
            first[p["fireid"]] = (p["t"], shapely.geometry.shape(ft["geometry"]).distance(origin))
    fid = min(first, key=lambda k: first[k][1])
    solar = pd.Timedelta(hours=f["lon"] / 15)  # local solar time minus UTC
    rows = []
    for ft in feats:
        p = ft["properties"]
        if p["fireid"] != fid:
            continue
        t = pd.Timestamp(p["t"])
        tt = t.normalize() + pd.Timedelta(hours=1.5 if t.hour < 12 else 13.5) - solar
        rows.append({"time": tt, "alt": tt, "source": "FEDS", "method": "VIIRS", "acres": p["farea"] * 247.105,
                     "geom": shapely.geometry.shape(ft["geometry"])})
    log(fire, "FEDS event", fid, f"{first[fid][1] * 111:.1f} km from the origin,", len(rows), "steps")
    return rows


def local_as_utc(ms: int) -> pd.Timestamp:
    """A Pacific wall-clock time that an archive stored as if it were UTC, as true UTC."""
    return pd.Timestamp(ms, unit="ms").tz_localize(PACIFIC, ambiguous=True, nonexistent="shift_forward"
                                                   ).tz_convert("UTC").tz_localize(None)


def perims(fire: str):
    """Timed perimeters of one fire, in UTM metres, one row per distinct time and source.

    GeoMAC's perimeter times are Pacific wall-clock times stored as UTC: its California
    infrared maps for 2017-2019 cluster at stored hours 20:00-02:00, when the night flights
    fly, and Woolsey's then agree with NASA's VIIRS perimeters. NIFC's archive is mixed. So
    every map keeps both readings ('time' the likelier, 'alt' the other), and perims-qc picks
    one against GOES or drops the map. Its auto-generated circles are left out."""
    import shapely
    from pyproj import Transformer

    f = ALL_FIRES[fire]
    start = start_utc(fire)
    raw = []
    for source in f["perims"]:
        if source[0] == "oda":
            year = source[1]
            lay = NIFC + f"Operational_Data_Archive_{year}/FeatureServer/{7 if year <= 2023 else 6}"
            # A map's edits all keep the first PolygonDateTime in this archive (Palisades' reads 06:31 on 8 January
            # from the first map to the last), while DateCurrent follows each edit: so DateCurrent is the likelier
            # reading and the polygon time the other, and perims-qc chooses between them against GOES.
            params = {"where": f"FeatureCategory='Wildfire Daily Fire Perimeter' AND UPPER(IncidentName) LIKE '{f['name']}%'",
                      "geometry": f"{f['lon'] - 0.5},{f['lat'] - 0.5},{f['lon'] + 0.5},{f['lat'] + 0.5}",
                      "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
                      "outFields": "PolygonDateTime,DateCurrent,GISAcres,MapMethod", "returnGeometry": "true",
                      "outSR": 4326, "f": "json", "resultRecordCount": 2000}
            for ft in get_json(lay + "/query", params)["features"]:
                a = ft["attributes"]
                t, poly = a.get("DateCurrent") or a.get("PolygonDateTime"), a.get("PolygonDateTime")
                if t and ft.get("geometry") and not str(a.get("MapMethod")).startswith("Auto-generated"):
                    raw.append({"time": pd.Timestamp(t, unit="ms"),
                                "alt": pd.Timestamp(poly, unit="ms") if poly and poly != t else local_as_utc(t),
                                "alt_kind": "polygon" if poly and poly != t else "local",
                                "source": "NIFC", "method": a.get("MapMethod"), "acres": a.get("GISAcres"),
                                "geom": esri_polygon(ft["geometry"])})
        elif source[0] == "geomac":
            _, year, uid = source
            params = {"where": f"uniquefireidentifier='{uid}'", "outFields": "perimeterdatetime,datecurrent,gisacres,mapmethod",
                      "returnGeometry": "true", "outSR": 4326, "f": "json", "resultRecordCount": 2000}
            for ft in get_json(NIFC + GEOMAC[year] + "/FeatureServer/0/query", params)["features"]:
                a = ft["attributes"]
                t = a.get("perimeterdatetime") or a.get("datecurrent")
                if t and ft.get("geometry"):
                    raw.append({"time": local_as_utc(t), "alt": pd.Timestamp(t, unit="ms"), "source": "GeoMAC",
                                "method": a.get("mapmethod"), "acres": a.get("gisacres"),
                                "geom": esri_polygon(ft["geometry"])})
        elif source[0] == "feds":
            raw += feds_perims(fire)
        else:
            raise ValueError(source)
    to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    rows = []
    for r in raw:
        g = shapely.transform(shapely.make_valid(r.pop("geom")),
                              lambda xy: np.column_stack(to_utm.transform(xy[:, 0], xy[:, 1])))
        g = shapely.union_all([p for p in getattr(g, "geoms", [g]) if p.area > 0]) if hasattr(g, "geoms") else g
        rows.append({**r, "area_ha": g.area / 1e4, "wkb": shapely.to_wkb(g)})
    df = pd.DataFrame(rows).sort_values(["time", "area_ha"])
    df = df[((df.time >= start) | (df.alt >= start)) & (df.area_ha > 0)]
    # Several edits of one map share a time; keep the largest at each time.
    df = df.groupby(["source", "time"]).tail(1).sort_values("time").reset_index(drop=True)
    df["hours"] = (df.time - start).dt.total_seconds() / 3600
    df["hours_alt"] = (df.alt - start).dt.total_seconds() / 3600
    if "alt_kind" in df:  # sorted by time: the first map to carry its polygon time (a first edit's is its own time)
        df["first_edit"] = ~df.alt.where(df.alt_kind == "polygon", df.time).duplicated()
    df.to_parquet(fire_dir(fire) / "perims-raw.parquet")
    if not (fire_dir(fire) / "perims.parquet").exists():
        df[df.hours >= 0].to_parquet(fire_dir(fire) / "perims.parquet")
    for r in df.itertuples():
        log(fire, f"{r.hours:6.1f} h (or {r.hours_alt:6.1f})", r.source, f"{r.area_ha:8.0f} ha", r.method)


GOES_FIRE = [10, 11, 12, 13, 14, 30, 31, 32, 33, 34]  # fire pixels, all but low probability
QC_LATE, QC_STALE = 0.25, 0.25


def goes_first(fire: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Each GOES pixel's first fire detection (seen in at least two frames), in hours after
    ignition, with the pixel centres in UTM: (x, y, hours), never-detected pixels left out."""
    from pyproj import Transformer

    f = fire_dir(fire) / "goes.npz"
    if not f.exists():
        return None
    d = np.load(f)
    hit = np.isin(d["mask"], GOES_FIRE)
    t = (d["times"] - start_utc(fire).value // 10 ** 9) / 3600
    seen = hit.sum(0) >= 2
    first = np.where(hit.any(0), t[np.argmax(hit, axis=0)], np.inf)
    ok = seen & np.isfinite(d["lat"]) & np.isfinite(first)
    x, y = Transformer.from_crs("EPSG:4326", UTM, always_xy=True).transform(d["lon"][ok], d["lat"][ok])
    return np.asarray(x), np.asarray(y), first[ok]


def perims_qc(fire: str):
    """Pick each perimeter's time reading and drop maps that contradict GOES.

    Only GOES pixels within 2 km of the fire's own maps count (a neighbouring fire's would
    otherwise pass for this one's). For a reading t, 'late' is the share of those inside the
    map (by pixel centre) first seen burning more than an hour after t: a map dated too early
    holds ground the satellite only saw burn later. 'stale' is the share of those seen before
    t - 1 h whose centre lies over 2 km outside the map: an old or partial map misses ground
    already burned. The likelier reading is kept unless the other scores better by 0.05; the
    map is kept if that reading falls in the first 48 hours and both shares are at most a
    quarter. Without GOES (December 2017) the likelier reading is kept. Then any map under
    70 % of the area of an earlier kept one from the same source is dropped as stale. Writes
    perims.parquet and perims-qc.csv."""
    import shapely

    df = pd.read_parquet(fire_dir(fire) / "perims-raw.parquet")
    g = goes_first(fire)
    if g is not None:
        gx, gy, gt = g
        pts = shapely.points(gx, gy)
        own = shapely.distance(shapely.union_all(shapely.from_wkb(df.wkb)), pts) <= 2000
        pts, gt = pts[own], gt[own]
    rows, keep = [], []
    for r in df.itertuples():
        geom = shapely.from_wkb(r.wkb)
        best, other = None, {}
        for which, h in (("time", r.hours), ("alt", r.hours_alt)):
            if which == "alt" and r.hours_alt == r.hours:
                continue
            late = stale = np.nan
            if g is not None:
                inside = shapely.contains(geom, pts)
                late = (gt[inside] > h + 1).mean() if inside.sum() >= 3 else np.nan
                before = gt < h - 1
                far = shapely.distance(geom, pts) > 2000
                stale = (before & far).sum() / before.sum() if before.sum() >= 3 else np.nan
            bad = np.nansum([late, stale])
            other[which] = (round(h, 1), round(late, 2), round(stale, 2))
            if best is None or bad < best[1] - 0.05:
                best = (which, bad, h, late, stale)
        which, bad, h, late, stale = best
        # NIFC's edit time against its polygon time (perims): an edit time that passes stands, since the polygon time
        # can't be right for every edit that keeps it. It is taken only for that time's first edit, when the edit time fails.
        if getattr(r, "alt_kind", None) == "polygon":
            passes = lambda v: not (v[2] > QC_LATE or v[3] > QC_STALE)
            ht, lt, st = other["time"]
            if 0 <= ht <= MAX_HOURS and passes(("time", 0, lt, st)) or not r.first_edit:
                which, h, late, stale = "time", r.hours, lt, st
        ok = (0 <= h <= MAX_HOURS) and not (late > QC_LATE or stale > QC_STALE)
        rows.append({"source": r.source, "method": r.method, "area_ha": round(r.area_ha), "reading": which,
                     "hours": round(h, 2), "late": late, "stale": stale, "kept": ok,
                     "other": other.get("alt" if which == "time" else "time")})
        if ok:
            keep.append({**r._asdict(), "hours": h, "time": r.time if which == "time" else r.alt})
    qc = pd.DataFrame(rows)
    out = pd.DataFrame(keep).drop(columns=["Index", "alt", "hours_alt"]).sort_values("hours")
    stale = []
    for src, grp in out.groupby("source"):
        top = 0.0
        for k, r in grp.iterrows():
            if r.area_ha < 0.7 * top:
                stale.append(k)
            top = max(top, r.area_ha)
    out = out.drop(index=stale).reset_index(drop=True)
    qc["kept"] = qc.kept & qc.hours.isin(out.hours.round(2)) if len(out) else False
    qc.to_csv(fire_dir(fire) / "perims-qc.csv", index=False)
    out.to_parquet(fire_dir(fire) / "perims.parquet")
    log(fire, f"{len(out)} of {len(qc)} perimeters kept;", "readings:", qc[qc.kept].reading.value_counts().to_dict(),
        "GOES" if g is not None else "no GOES")
    print(qc[qc.hours <= 60].round(2).to_string(index=False))


# --- fuels and terrain (LANDFIRE, 30 m) ----------------------------------------------------

LANDFIRE = "https://lfps.usgs.gov/arcgis/rest/services/"
FUEL_LAYERS = ("FBFM40", "CC", "CH", "CBH", "CBD")
TOPO_LAYERS = ("Elev", "SlpD", "Asp")
CELL = 30.0
MARGIN = 6000.0  # metres of unburned country around the final perimeter


def edition(fire: str) -> int:
    """The last LANDFIRE edition mapped before the fire. LF2016 serves 2017-2020: the LF2020
    image services are gone, and LF2020 maps 2020's own fires anyway."""
    year = pd.Timestamp(ALL_FIRES[fire]["start"]).year
    return max(e for e in (2016, 2022, 2023, 2024) if e < year)


DOMAIN_HOURS = 72.0


def domain(fire: str) -> tuple[float, float, float, float]:
    """UTM box around every perimeter observed in the first three days (or the first one, if
    none is) plus the margin, snapped to the grid. Once the fuels are fetched, their grid."""
    import shapely

    lf = fire_dir(fire) / "fuels" / "FBFM40.tif"
    if lf.exists():
        import rasterio

        with rasterio.open(lf) as r:
            return tuple(r.bounds)
    p = pd.read_parquet(fire_dir(fire) / "perims.parquet")
    p = p[p.hours <= max(DOMAIN_HOURS, p.hours.min())]
    x0, y0, x1, y1 = shapely.union_all(shapely.from_wkb(p.wkb)).bounds
    x0, y0 = np.floor((x0 - MARGIN) / CELL) * CELL, np.floor((y0 - MARGIN) / CELL) * CELL
    x1, y1 = np.ceil((x1 + MARGIN) / CELL) * CELL, np.ceil((y1 + MARGIN) / CELL) * CELL
    return x0, y0, x1, y1


def fuels(fire: str):
    """FBFM40 fuel models, canopy cover/height/base height/bulk density, elevation, slope
    and aspect on the fire's 30 m UTM grid, one GeoTIFF each."""
    out = fire_dir(fire) / "fuels"
    out.mkdir(exist_ok=True)
    x0, y0, x1, y1 = domain(fire)
    w, h = int(round((x1 - x0) / CELL)), int(round((y1 - y0) / CELL))
    ed = edition(fire)
    layers = [(f"Landfire_LF{ed}/LF{ed}_{n}_CONUS", n) for n in FUEL_LAYERS]
    layers += [(f"Landfire_Topo/LF2020_{n}_CONUS", n) for n in TOPO_LAYERS]
    for svc, name in layers:
        dest = out / f"{name}.tif"
        if dest.exists():
            continue
        url = LANDFIRE + svc + "/ImageServer/exportImage?" + urllib.parse.urlencode({
            "bbox": f"{x0},{y0},{x1},{y1}", "bboxSR": UTM.split(":")[1], "imageSR": UTM.split(":")[1], "size": f"{w},{h}",
            "format": "tiff", "interpolation": "RSP_NearestNeighbor", "f": "image"})
        for i in range(6):
            r = subprocess.run(["curl", "-s", "--max-time", "300", "-o", str(dest), "-w", "%{http_code}", url],
                               capture_output=True, text=True)
            if r.returncode == 0 and r.stdout == "200" and dest.read_bytes()[:2] in (b"II", b"MM"):
                break
            dest.unlink(missing_ok=True)
            log("retry", name, r.returncode, r.stdout)
            time.sleep(10 * (i + 1))
        else:
            raise RuntimeError(f"LANDFIRE export failed: {svc}")
        log(fire, f"LF{ed}" if name in FUEL_LAYERS else "LF2020", name, f"{w}x{h}", dest.stat().st_size // 1000, "kB")


# --- structures: building outlines (input) and CAL FIRE damage inspections (scoring only) ---

DINS = ("https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services/"
        "POSTFIRE_MASTER_DATA_SHARE/FeatureServer/0/query")
DINS_FIELDS = ("OBJECTID,DAMAGE,STRUCTURETYPE,STRUCTURECATEGORY,ROOFCONSTRUCTION,EAVES,VENTSCREEN,EXTERIORSIDING,"
               "WINDOWPANE,DECKPORCHONGRADE,DECKPORCHELEVATED,FENCEATTACHEDTOSTRUCTURE,YEARBUILT")
MS_BUILDINGS = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"


def dins(fire: str):
    """Every structure CAL FIRE inspected in and around the fire: where it stood, what it was
    built of and how badly it burned. It decides nothing in the model; it scores it."""
    if (fire_dir(fire) / "dins.parquet").exists():
        return
    from pyproj import Transformer

    if "dins" not in ALL_FIRES[fire]:
        log(fire, "no damage inspections")
        return
    name, day = ALL_FIRES[fire]["dins"]
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).date()
    rows, off = [], 0
    while True:
        d = get_json(DINS, {"where": f"INCIDENTNAME = '{name}' AND INCIDENTSTARTDATE >= DATE '{day}' "
                                     f"AND INCIDENTSTARTDATE < DATE '{nxt}'",
                            "outFields": DINS_FIELDS, "returnGeometry": "true", "outSR": 4326,
                            "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": 2000, "f": "json"})
        feats = d.get("features", [])
        rows += [{**f["attributes"], "lon": f["geometry"]["x"], "lat": f["geometry"]["y"]}
                 for f in feats if f.get("geometry")]
        if not d.get("exceededTransferLimit") and len(feats) < 2000:
            break
        off += len(feats)
    df = pd.DataFrame(rows)
    df["x"], df["y"] = Transformer.from_crs("EPSG:4326", UTM, always_xy=True).transform(df.lon.values, df.lat.values)
    # Destroyed (>50 %) and major (25-50 %) count as burned; inaccessible ones are left out.
    df["burned"] = df.DAMAGE.str.startswith(("Destroyed", "Major"))
    df = df[~df.DAMAGE.str.startswith("Inaccessible")].reset_index(drop=True)
    df.to_parquet(fire_dir(fire) / "dins.parquet")
    log(fire, len(df), "inspected structures,", int(df.burned.sum()), "destroyed or major damage")


def quadkeys(lon0: float, lat0: float, lon1: float, lat1: float, z: int = 9) -> list[str]:
    """Bing map tile keys at zoom z covering a lon/lat box."""
    def tile(lon, lat):
        s = np.sin(np.radians(lat))
        n = 2 ** z
        return int((lon + 180) / 360 * n), int((0.5 - np.log((1 + s) / (1 - s)) / (4 * np.pi)) * n)

    (tx0, ty1), (tx1, ty0) = tile(lon0, lat0), tile(lon1, lat1)
    keys = []
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            keys.append("".join(str(((tx >> i) & 1) + 2 * ((ty >> i) & 1)) for i in range(z - 1, -1, -1)))
    return keys


def buildings(fire: str):
    """Building outlines in the fire's box, traced by Microsoft from aerial imagery at about
    1 m, in UTM. Kept as polygons so arrival times can be drawn per building on a 1 m map."""
    if (fire_dir(fire) / "buildings.parquet").exists():
        return
    import gzip

    import shapely
    from pyproj import Transformer

    x0, y0, x1, y1 = domain(fire)
    to_ll = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    lon, lat = to_ll.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    cache = ROOT / "buildings"
    cache.mkdir(exist_ok=True)
    links = cache / "dataset-links.csv"
    if not links.exists():
        subprocess.run(["curl", "-s", "--max-time", "300", "-o", str(links), MS_BUILDINGS], check=True)
    idx = pd.read_csv(links, dtype=str)
    idx = idx[idx.Location == "UnitedStates"].set_index("QuadKey")
    to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    polys = []
    for qk in quadkeys(min(lon), min(lat), max(lon), max(lat)):
        if qk not in idx.index:
            continue
        f = cache / f"ms-{qk}.csv.gz"
        if not f.exists():
            subprocess.run(["curl", "-s", "--max-time", "900", "-o", str(f), idx.loc[qk, "Url"]], check=True)
        with gzip.open(f, "rt") as fh:
            for line in fh:
                ring = np.asarray(json.loads(line)["geometry"]["coordinates"][0])
                if not (min(lon) <= ring[0, 0] <= max(lon) and min(lat) <= ring[0, 1] <= max(lat)):
                    continue
                polys.append(shapely.Polygon(np.column_stack(to_utm.transform(ring[:, 0], ring[:, 1]))))
    g = shapely.make_valid(np.array(polys))
    c = shapely.centroid(g)
    keep = (shapely.get_x(c) >= x0) & (shapely.get_x(c) < x1) & (shapely.get_y(c) >= y0) & (shapely.get_y(c) < y1)
    g = g[keep]
    df = pd.DataFrame({"wkb": shapely.to_wkb(g), "area": shapely.area(g),
                       "x": shapely.get_x(c[keep]), "y": shapely.get_y(c[keep])})
    df.to_parquet(fire_dir(fire) / "buildings.parquet")
    log(fire, len(df), "building outlines,", f"median {df.area.median():.0f} m2")


# USDA Cropland Data Layer (30 m, yearly): LANDFIRE draws most of Ventura County's irrigated
# citrus and avocado orchards as dry grass (GR2), which the fire model then burns. Cultivated
# classes, as the CDL numbers them; fallow land (61) stays whatever LANDFIRE says.
CDL_STATE = "https://nassgeodata.gmu.edu/nass_data_cache/byfips"
CDL_FIPS = "06"  # California
CDL_LAST = 2025  # the latest year NASS has published
CDL_ORCHARD = {66, 67, 68, 70, 71, 72, 74, 75, 76, 77, 204, 210, 211, 212, 215, 217, 218, 220, 223}
CDL_CULTIVATED = (set(range(1, 61)) | set(range(66, 81)) | set(range(204, 255))) - {61}


def cdl_year(fire: str, year: int) -> np.ndarray:
    """One year's Cropland Data Layer on the fire's grid, from NASS's cached statewide file
    (about 70 MB a year, kept in cdl/ beside the fires' folders)."""
    import rasterio
    from pyproj import Transformer
    from rasterio.warp import Resampling, reproject

    state = ROOT / "cdl" / f"CDL_{year}_{CDL_FIPS}.zip"
    state.parent.mkdir(exist_ok=True)
    if not state.exists():
        tmp = state.with_suffix(f".part{time.time_ns()}")
        subprocess.run(["curl", "-s", "--max-time", "1800", "-o", str(tmp), f"{CDL_STATE}/CDL_{year}_{CDL_FIPS}.zip"],
                       check=True)
        tmp.rename(state)
    tif = next(n for n in subprocess.run(["unzip", "-Z1", str(state)], capture_output=True, text=True,
                                         check=True).stdout.split() if n.endswith(".tif"))
    fuel, tr = grid(fire)
    out = np.zeros(fuel.shape, np.uint8)
    with rasterio.open(f"/vsizip/{state.resolve()}/{tif}") as r:
        x0, y0, x1, y1 = domain(fire)
        xs, ys = Transformer.from_crs(UTM, r.crs, always_xy=True).transform([x0, x1, x0, x1], [y0, y0, y1, y1])
        win = rasterio.windows.from_bounds(min(xs) - 300, min(ys) - 300, max(xs) + 300, max(ys) + 300, r.transform)
        win = win.round_offsets().round_lengths()
        reproject(r.read(1, window=win), out, src_transform=r.window_transform(win), src_crs=r.crs,
                  dst_transform=tr, dst_crs=UTM, resampling=Resampling.nearest)
    return out


def crops(fire: str):
    """The Cropland Data Layer of the last summer before the fire, on the fire's grid. Orchards
    are perennial and some years' maps miss them (2017's draws Santa Paula's avocado groves
    as shrubland), so where that year shows no crop, an orchard on the next year's map counts."""
    start = pd.Timestamp(ALL_FIRES[fire]["start"])
    year = start.year if start.month >= 7 else start.year - 1
    fuel, tr = grid(fire)
    out = cdl_year(fire, year)
    nxt = cdl_year(fire, year + 1) if year < CDL_LAST else out
    add = ~np.isin(out, list(CDL_CULTIVATED)) & np.isin(nxt, list(CDL_ORCHARD))
    out[add] = nxt[add]
    write_tif(fire_dir(fire) / "fuels" / "CDL.tif", out, tr)
    cult = np.isin(out, list(CDL_CULTIVATED))
    log(fire, f"CDL {year} (+{add.sum()} orchard cells from {year + 1}):", f"{cult.mean():.1%} cultivated,",
        f"{np.isin(out, list(CDL_ORCHARD)).mean():.1%} orchard;",
        f"{(cult & ((fuel < 91) | (fuel > 99))).sum()} burnable LANDFIRE cells are crops")


# OpenStreetMap roads with their paved widths. LANDFIRE draws a road 30 m wide or not at all;
# the engine reads these for holding's distance to a road. Widths: OSM's width tag, else
# lanes, else a typical paved width for the class (one carriageway of a divided highway).
OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter")
USER_AGENT = "flamelength/0.1 (+https://github.com/Graph-Theory-Labs/FlameLength)"
ROAD_WIDTH = {"motorway": 15.0, "trunk": 14.0, "primary": 14.0, "secondary": 12.0, "tertiary": 10.0,
              "unclassified": 7.0, "residential": 9.0, "living_street": 7.0, "service": 5.0, "track": 4.0,
              "motorway_link": 8.0, "trunk_link": 8.0, "primary_link": 8.0, "secondary_link": 8.0,
              "tertiary_link": 7.0}


def road_width(tags: dict) -> float:
    for key, scale in (("width", 1.0), ("lanes", 3.6)):
        try:
            return float(str(tags[key]).split(";")[0].replace("m", "").strip()) * scale + (2.0 if key == "lanes" else 0)
        except (KeyError, ValueError):
            pass
    return ROAD_WIDTH[tags["highway"]]


def roads(fire: str):
    """OpenStreetMap roads in the fire's box with their estimated paved width, in UTM."""
    if (fire_dir(fire) / "roads.parquet").exists():
        return
    import shapely
    from pyproj import Transformer

    x0, y0, x1, y1 = domain(fire)
    lon, lat = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True).transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    q = (f"[out:json][timeout:300];way[highway~\"^({'|'.join(ROAD_WIDTH)})$\"]"
         f"({min(lat)},{min(lon)},{max(lat)},{max(lon)});out tags geom;")
    for i in range(6):
        r = subprocess.run(["curl", "-s", "--max-time", "400", "-A", USER_AGENT, "--data-urlencode", f"data={q}",
                            OVERPASS[i % 2]],
                           capture_output=True, text=True)
        try:
            ways = json.loads(r.stdout)["elements"]
            break
        except (json.JSONDecodeError, KeyError):
            log("overpass retry", i + 1, r.stdout[:120])
            time.sleep(20 * (i + 1))
    else:
        raise RuntimeError("Overpass failed")
    to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    rows = []
    for w in ways:
        pts = np.array([(p["lon"], p["lat"]) for p in w.get("geometry", [])])
        if len(pts) < 2:
            continue
        line = shapely.LineString(np.column_stack(to_utm.transform(pts[:, 0], pts[:, 1])))
        rows.append({"wkb": shapely.to_wkb(line), "highway": w["tags"]["highway"], "width": road_width(w["tags"])})
    df = pd.DataFrame(rows)
    df.to_parquet(fire_dir(fire) / "roads.parquet")
    log(fire, len(df), "road segments,", df.groupby("highway").width.median().round(1).to_dict())


# --- HRRR weather (3 km, hourly) ----------------------------------------------------------

HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ymd}/conus/hrrr.t{hh:02d}z.wrfsfcf00.grib2"
HRRR_FIELDS = {"u": ":UGRD:10 m above ground:anl:", "v": ":VGRD:10 m above ground:anl:",
               "gust": ":GUST:surface:anl:", "t2": ":TMP:2 m above ground:anl:", "rh": ":RH:2 m above ground:anl:"}
HRRR_HOURS = 48


def fetch(url: str, rng: str | None = None) -> bytes:
    cmd = ["curl", "-s", "--max-time", "120", "-w", "\n%{http_code}"] + (["-r", rng] if rng else []) + [url]
    for attempt in range(6):
        r = subprocess.run(cmd, capture_output=True)
        body, _, code = r.stdout.rpartition(b"\n")
        if r.returncode == 0 and code in (b"200", b"206"):
            return body
        if code in (b"403", b"404"):  # S3 answers 403 for a key that isn't there
            break
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}")


def hrrr(fire: str):
    """Hourly HRRR analyses over the fire, from the hour before ignition to 48 hours after:
    10 m wind turned from the model grid to true north, gust, 2 m temperature and humidity."""
    import eccodes
    from pyproj import Transformer

    dest = fire_dir(fire) / "hrrr.npz"
    if dest.exists():
        return
    x0, y0, x1, y1 = domain(fire)
    to_ll = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    lon_b, lat_b = to_ll.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    t0 = start_utc(fire).floor("h") - pd.Timedelta(hours=1)
    times = pd.date_range(t0, periods=HRRR_HOURS + 2, freq="h")
    crop, out = None, {k: [] for k in HRRR_FIELDS}
    for t in times:
        url = HRRR.format(ymd=t.strftime("%Y%m%d"), hh=t.hour)
        try:
            lines = fetch(url + ".idx").decode().strip().splitlines()
        except RuntimeError:
            # A missing analysis hour: the previous run's one-hour forecast stands in.
            p = t - pd.Timedelta(hours=1)
            url = HRRR.format(ymd=p.strftime("%Y%m%d"), hh=p.hour).replace("wrfsfcf00", "wrfsfcf01")
            lines = fetch(url + ".idx").decode().strip().splitlines()
            log(fire, "hrrr", t, "missing; using the 1-hour forecast from", p)
        offs = [int(line.split(":")[1]) for line in lines]
        for k, tag in HRRR_FIELDS.items():
            i = next(n for n, line in enumerate(lines) if tag in line or tag.replace(":anl:", ":1 hour fcst:") in line)
            buf = fetch(url, f"{offs[i]}-{offs[i + 1] - 1}")
            h = eccodes.codes_new_from_message(buf)
            try:
                nj, ni = eccodes.codes_get(h, "Ny"), eccodes.codes_get(h, "Nx")
                vals = eccodes.codes_get_values(h).reshape(nj, ni)
                if crop is None:
                    lat = eccodes.codes_get_array(h, "latitudes").reshape(nj, ni)
                    lon = eccodes.codes_get_array(h, "longitudes").reshape(nj, ni)
                    lon = np.where(lon > 180, lon - 360, lon)
                    inside = ((lat >= min(lat_b) - 0.06) & (lat <= max(lat_b) + 0.06)
                              & (lon >= min(lon_b) - 0.06) & (lon <= max(lon_b) + 0.06))
                    jj, ii = np.nonzero(inside)
                    crop = (slice(jj.min(), jj.max() + 1), slice(ii.min(), ii.max() + 1))
                    lat_c, lon_c = lat[crop], lon[crop]
                    lov = eccodes.codes_get(h, "LoVInDegrees")
                    latin = eccodes.codes_get(h, "Latin1InDegrees")
                    grid_rel = bool(eccodes.codes_get(h, "uvRelativeToGrid"))
            finally:
                eccodes.codes_release(h)
            out[k].append(vals[crop].astype(np.float32))
        log(fire, "hrrr", t)
    u, v = np.array(out["u"]), np.array(out["v"])
    if grid_rel:
        # Lambert conformal: the grid's north turns by sin(latin) x (lon - LoV) from true north.
        a = np.deg2rad(np.sin(np.deg2rad(latin)) * (((lon_c - lov) + 180) % 360 - 180))
        u, v = np.cos(a) * u + np.sin(a) * v, -np.sin(a) * u + np.cos(a) * v
    np.savez_compressed(dest, times=times.values.astype("datetime64[s]").astype(np.int64), lat=lat_c, lon=lon_c,
                        u=u.astype(np.float32), v=v.astype(np.float32), gust=np.array(out["gust"]),
                        t2=np.array(out["t2"]), rh=np.array(out["rh"]))
    log(fire, "hrrr", u.shape, "grid-relative winds turned" if grid_rel else "earth-relative")


# --- the grid, the weather on it, and arrival times ----------------------------------------
# Every model writes an arrival-time raster (hours after ignition, inf where it never got)
# on the fire's 30 m LANDFIRE grid, so they are all scored the same way.

WX_CELL = 300.0  # the weather grid's cell, metres: a 30 m cell reads the 300 m cell that holds it
MAX_HOURS = 48.0


def grid(fire: str):
    import rasterio

    with rasterio.open(fire_dir(fire) / "fuels" / "FBFM40.tif") as r:
        return r.read(1), r.transform


def ignition_cell(fire: str, transform) -> tuple[int, int]:
    from pyproj import Transformer

    x, y = Transformer.from_crs("EPSG:4326", UTM, always_xy=True).transform(ALL_FIRES[fire]["lon"], ALL_FIRES[fire]["lat"])
    col, row = ~transform * (x, y)
    return int(row), int(col)


def hrrr_at(fire: str, gx: np.ndarray, gy: np.ndarray, fields=("u", "v")) -> dict[str, np.ndarray]:
    """HRRR fields per hour, interpolated linearly to UTM points gx, gy: (hours, *gx.shape)."""
    from pyproj import Transformer
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay

    d = np.load(fire_dir(fire) / "hrrr.npz")
    hx, hy = Transformer.from_crs("EPSG:4326", UTM, always_xy=True).transform(d["lon"].ravel(), d["lat"].ravel())
    tri = Delaunay(np.column_stack([hx, hy]))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    return {f: np.stack([LinearNDInterpolator(tri, d[f][k].ravel())(pts).reshape(gx.shape)
                         for k in range(len(d[f]))]) for f in fields}


def hrrr_t0(fire: str) -> pd.Timestamp:
    return pd.Timestamp(int(np.load(fire_dir(fire) / "hrrr.npz")["times"][0]), unit="s")


def emc(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Equilibrium moisture of dead fine fuel (%), Simard (1968), from deg C and % humidity."""
    t = t_c * 9 / 5 + 32
    return np.where(rh < 10, 0.03229 + 0.281073 * rh - 0.000578 * rh * t,
                    np.where(rh < 50, 2.22749 + 0.160107 * rh - 0.01478 * t,
                             21.0606 + 0.005565 * rh ** 2 - 0.00035 * rh * t - 0.483199 * rh))


def write_tif(path: Path, arr: np.ndarray, transform, nodata=None):
    import rasterio

    arr = arr if arr.ndim == 3 else arr[None]
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                       dtype=arr.dtype, crs=UTM, transform=transform, nodata=nodata, compress="deflate") as w:
        w.write(arr)


# --- scoring -----------------------------------------------------------------------------

def burned_obs(fire: str, shape, transform) -> list[tuple[float, pd.Timestamp, np.ndarray]]:
    import shapely
    from rasterio.features import rasterize

    p = pd.read_parquet(fire_dir(fire) / "perims.parquet")
    p = p[(p.hours <= MAX_HOURS) & (p.area_ha > 0)]
    return [(r.hours, r.time, rasterize([shapely.from_wkb(r.wkb)], out_shape=shape, transform=transform,
                                         fill=0, default_value=1).astype(bool)) for r in p.itertuples()]


# The study's house-loss scoring counted the buildings near a burn. The town model's scoring keeps its reach (town_fit.py).
LOSS_RADIUS = 2000.0  # m: buildings farther than this from both burns are left out


def goes_timing(fire: str, model: str = "final") -> dict | None:
    """The model's arrival against GOES's first detection over the fire's own pixels in the first
    48 hours: the share of them it reaches, and how far off it is (model minus GOES, hours, the
    earliest arrival within 1 km of the pixel's centre, a pixel being about 2 km)."""
    import shapely
    from scipy.ndimage import minimum_filter

    g = goes_first(fire)
    if g is None:
        return None
    gx, gy, gt = g
    fuel, tr = grid(fire)
    obs = burned_obs(fire, fuel.shape, tr)
    p = pd.read_parquet(fire_dir(fire) / "perims.parquet")
    own = shapely.distance(shapely.union_all(shapely.from_wkb(p.wkb)), shapely.points(gx, gy)) <= 2000
    keep = own & (gt <= MAX_HOURS)
    if keep.sum() < 3 or not len(obs):
        return None
    gx, gy, gt = gx[keep], gy[keep], gt[keep]
    T = np.load(fire_dir(fire) / "models" / f"{model}.npy").astype(np.float64)
    T = np.where(np.isfinite(T), T, 1e6)
    near = minimum_filter(T, size=int(2000 / CELL) | 1)
    col, row = ~tr * (gx, gy)
    rr, cc = np.clip(row.astype(int), 0, T.shape[0] - 1), np.clip(col.astype(int), 0, T.shape[1] - 1)
    tm = near[rr, cc]
    hit = tm <= MAX_HOURS
    e = tm[hit] - gt[hit]
    return {"fire": fire, "pixels": int(keep.sum()), "reached": float(hit.mean()),
            "median_h": float(np.median(e)) if hit.any() else np.nan,
            "abs_median_h": float(np.median(np.abs(e))) if hit.any() else np.nan,
            "within_3h": float((np.abs(e) <= 3).mean()) if hit.any() else np.nan,
            "last_goes_h": float(gt.max()), "first_goes_h": float(gt.min())}


STEPS = {"perims": perims, "perims-qc": perims_qc, "fuels": fuels, "crops": crops, "dins": dins, "buildings": buildings, "roads": roads,
         "hrrr": hrrr}


def main(step: str, fire: str = "all"):
    fires = list(FIRES) if fire == "all" else fire.split(",")
    for f in fires:
        log("step", step, f)
        STEPS[step](f)


if __name__ == "__main__":
    from flamelength.common import S as _study  # the copy of this module that common.py has pointed at the data root

    _study.main(*sys.argv[1:])
