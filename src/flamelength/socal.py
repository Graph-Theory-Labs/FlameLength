"""Southern California's box: the table of its reported fires and the cache of its 100-hour fuel moisture.

    python -m flamelength.socal fires       every reported wildfire in the box -> la-fire-risk/fires.parquet
    python -m flamelength.socal weather     gridMET's daily 100-hour moisture over the box -> la-fire-risk/gridmet/fm100.npy and .json

Both come from a study of fire risk in the box (Point Conception to the border, coast to desert) that went before the engine.
register.py reads the fire table for Southern California fires that WFIGS lacks, and inputs.py reads the moisture cache for any
fire inside the box, so both are built before either of those runs.

`fires` reads the Fire Program Analysis fire-occurrence database, 7th edition (Short 2026, FPA_FOD_20260615,
doi:10.2737/RDS-2013-0009.7), which you download from the Forest Service's Research Data Archive and unpack to
la-fire-risk/raw/fpafod7/ under the data root, and adds NIFC's incident points from 2025 on. `weather` fetches gridMET
(Abatzoglou 2013) from the Northwest Knowledge Network, a year or two at a time, from 1991.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .common import DATA

ROOT = DATA / "la-fire-risk"
RAW = ROOT / "raw"
FPA_DB = RAW / "fpafod7/Data/FPA_FOD_20260615.sqlite"
# Point Conception to the border, coast to desert.
SOUTH, NORTH, WEST, EAST = 32.5, 35.0, -120.6, -116.0
LARGE_AC = 300
START = dt.date(1991, 1, 1)  # a year of antecedent rain before the first fire season
GRIDMET = {"fm100": ("fm100", "dead_fuel_moisture_100hr")}  # the name here -> (dataset, variable); the engine reads this one alone
NCSS = "http://thredds.northwestknowledge.net:8080/thredds/ncss/agg_met_{ds}_1979_CurrentYear_CONUS.nc"
WFIGS = (
    "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
    "WFIGS_Incident_Locations/FeatureServer/0/query"
)
PACIFIC = "America/Los_Angeles"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(url: str, data: dict | None = None, tries: int = 6, timeout: int = 300) -> bytes:
    if data is not None:
        url = url + "?" + urllib.parse.urlencode(data, doseq=True)
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - retry anything transient
            log("retry", i + 1, type(e).__name__, str(e)[:120])
            time.sleep(10 * (i + 1))
    raise RuntimeError(f"failed: {url[:200]}")


def fires():
    """All reported wildfires in the box: FPA FOD 1992-2024 and WFIGS 2025 on."""
    con = sqlite3.connect(FPA_DB)
    q = f"""SELECT FOD_ID, FIRE_NAME, DISCOVERY_DATE, DISCOVERY_TIME, FIRE_SIZE, LATITUDE,
                   LONGITUDE, NWCG_CAUSE_CLASSIFICATION, NWCG_GENERAL_CAUSE, STATE, COUNTY,
                   FIPS_NAME, MTBS_ID
            FROM Fires WHERE LATITUDE BETWEEN {SOUTH} AND {NORTH}
            AND LONGITUDE BETWEEN {WEST} AND {EAST}"""
    f = pd.read_sql(q, con)
    con.close()
    # DISCOVERY_DATE is a Julian day number at local midnight.
    f["date"] = pd.to_datetime(f.DISCOVERY_DATE - 2440587.5, unit="D").dt.normalize()
    hhmm = pd.to_numeric(f.DISCOVERY_TIME, errors="coerce")
    f["hour"] = (hhmm // 100).where(hhmm.between(0, 2359))
    out = pd.DataFrame({
        "id": "fpa-" + f.FOD_ID.astype(str),
        "source": "fpa",
        "name": f.FIRE_NAME.fillna(""),
        "date": f.date,
        "hour": f.hour,
        "lat": f.LATITUDE,
        "lon": f.LONGITUDE,
        "acres": f.FIRE_SIZE,
        "cause": f.NWCG_CAUSE_CLASSIFICATION.fillna(""),
        "county": f.FIPS_NAME.fillna(f.COUNTY.fillna("")),
    })
    log("fpa", len(out), "fires,", int((out.acres >= LARGE_AC).sum()), "large")
    out = pd.concat([out, wfigs()], ignore_index=True)
    out["year"] = out.date.dt.year
    out.to_parquet(ROOT / "fires.parquet")
    log("fires", len(out), "written")


def wfigs() -> pd.DataFrame:
    """NIFC incident points from 2025 on, deduplicated."""
    rows, offset = [], 0
    fields = ("IncidentName,FireDiscoveryDateTime,IncidentSize,FinalAcres,DiscoveryAcres,"
              "POOCounty,FireCauseGeneral,UniqueFireIdentifier,IrwinID")
    while True:
        body = get(WFIGS, {
            "where": "IncidentTypeCategory='WF' AND FireDiscoveryDateTime >= DATE '2025-01-01'",
            "geometry": f"{WEST},{SOUTH},{EAST},{NORTH}", "geometryType": "esriGeometryEnvelope",
            "inSR": 4326, "outSR": 4326, "spatialRel": "esriSpatialRelIntersects",
            "outFields": fields, "returnGeometry": "true", "resultOffset": offset,
            "resultRecordCount": 2000, "orderByFields": "OBJECTID", "f": "json",
        })
        d = json.loads(body)
        feats = d.get("features", [])
        for ft in feats:
            a, g = ft["attributes"], ft.get("geometry") or {}
            if g.get("x") is None or a["FireDiscoveryDateTime"] is None:
                continue
            rows.append({
                "uid": a["UniqueFireIdentifier"] or a["IrwinID"], "name": a["IncidentName"] or "",
                "t": a["FireDiscoveryDateTime"], "lat": g["y"], "lon": g["x"],
                "acres": a["FinalAcres"] or a["IncidentSize"] or a["DiscoveryAcres"] or 0.0,
                "cause": a["FireCauseGeneral"] or "", "county": a["POOCounty"] or "",
            })
        if not d.get("exceededTransferLimit") and len(feats) < 2000:
            break
        offset += len(feats)
    w = pd.DataFrame(rows)
    local = pd.to_datetime(w.t, unit="ms", utc=True).dt.tz_convert(PACIFIC)
    w["date"] = local.dt.tz_localize(None).dt.normalize()
    w["hour"] = local.dt.hour.astype(float)
    # Duplicates: the same fire under two records (e.g. "BDU/LAKE" and "LAKE"), within
    # 3 km and a day. Keep the larger.
    w = w.sort_values("acres", ascending=False).drop_duplicates("uid")
    keep = np.ones(len(w), bool)
    lat, lon, day = w.lat.to_numpy(), w.lon.to_numpy(), w.date.to_numpy()
    for i in range(len(w)):
        if not keep[i]:
            continue
        near = (np.abs(lat - lat[i]) < 0.027) & (np.abs(lon - lon[i]) < 0.033)
        near &= np.abs((day - day[i]) / np.timedelta64(1, "D")) <= 1
        near[: i + 1] = False
        keep[near] = False
    w = w[keep]
    log("wfigs", len(w), "fires,", int((w.acres >= LARGE_AC).sum()), "large")
    return pd.DataFrame({
        "id": "wfigs-" + w.uid.astype(str), "source": "wfigs", "name": w.name, "date": w.date,
        "hour": w.hour, "lat": w.lat, "lon": w.lon, "acres": w.acres.astype(float),
        "cause": w.cause, "county": w.county,
    })


def weather():
    """Daily gridMET over the box, packed as the source stores it, one array per variable."""
    import xarray as xr

    out = ROOT / "gridmet"
    out.mkdir(parents=True, exist_ok=True)
    end = dt.date.today()
    for name, (ds, var) in GRIDMET.items():
        dest = out / f"{name}.npy"
        if dest.exists():
            continue
        parts, meta = [], None
        y = START.year
        while y <= end.year:
            y2 = min(y + 1, end.year)
            part = out / f"{name}-{y}.nc"
            if not part.exists():
                body = get(NCSS.format(ds=ds), {
                    "var": var, "north": NORTH, "south": SOUTH, "west": WEST, "east": EAST,
                    "time_start": f"{y}-01-01T00:00:00Z", "time_end": f"{y2}-12-31T00:00:00Z",
                    "accept": "netcdf",
                })
                part.write_bytes(body)
            with xr.open_dataset(part, mask_and_scale=False, decode_times=True) as x:
                v = x[var]
                parts.append((x["day"].values, v.values))
                if meta is None:
                    meta = {
                        "lat": x["lat"].values.tolist(), "lon": x["lon"].values.tolist(),
                        "scale": float(v.attrs.get("scale_factor", 1.0)),
                        "offset": float(v.attrs.get("add_offset", 0.0)),
                        "fill": float(v.attrs.get("_FillValue", v.attrs.get("missing_value", np.nan))),
                        "dtype": str(v.dtype),
                    }
            log(name, y, y2, parts[-1][1].shape)
            y = y2 + 1
        days = np.concatenate([p[0] for p in parts])
        arr = np.concatenate([p[1] for p in parts])
        _, first = np.unique(days, return_index=True)  # chunk edges can repeat a day
        days, arr = days[first], arr[first]
        np.save(dest, arr)
        meta["days"] = [str(np.datetime_as_string(d, "D")) for d in days]
        (out / f"{name}.json").write_text(json.dumps(meta))
        for p in out.glob(f"{name}-*.nc"):
            p.unlink()
        log(name, "saved", arr.shape, arr.dtype)


STEPS = {"fires": fires, "weather": weather}


def main(step: str):
    ROOT.mkdir(parents=True, exist_ok=True)
    names = list(STEPS) if step == "all" else [step]
    for n in names:
        log("step", n)
        STEPS[n]()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
