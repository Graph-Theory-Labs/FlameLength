"""Wildfires beyond California, as a set apart, because more windstorms are what any fit lacks most. Its register and folders sit under fire-engine/west/ in the data root,
so the fit set and the sealed draw stay exactly as they are, and nothing fits on it until a stage decides to.

    FLAMELENGTH_SET=west python -m flamelength.west universe maps wind build
    FLAMELENGTH_SET=west python -m flamelength.fetch qualify <lanes>
    FLAMELENGTH_SET=west python -m flamelength.fetch inputs <lanes>

The rules are the register's: 300 acres, two maps in 48 hours, the wind rule, the GOES check. Inspections are California's own, so these fires carry fuels, crops and HRRR only.
A sealed fire is dropped by name and place before anything is read about it, and so is any fire near one in the days around it, since it could share the storm.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import register as R
from .common import ENGINE, REGISTER, SET, S
from .sources import is_sealed, sealed_rows

assert SET == "west", "run with FLAMELENGTH_SET=west, or this would overwrite the fit set's register"

FIPS = {"OR": "41", "WA": "53", "NV": "32", "AZ": "04", "UT": "49", "ID": "16", "MT": "30", "WY": "56", "CO": "08", "NM": "35"}
BOX = "-125,31,-102,49.5"
STORM_DAYS = 3.0
STORM_KM = 800.0


def near_sealed_storm(lat, lon, t: pd.Series, sealed: pd.DataFrame) -> np.ndarray:
    """Any fire within a few days and a long way of a sealed one: the same storm could be behind both."""
    hit = np.zeros(len(t), bool)
    for s in sealed.itertuples():
        hit |= (np.abs((t - s.t) / pd.Timedelta(days=1)).to_numpy() <= STORM_DAYS) & (R.km(s.lat, s.lon, np.asarray(lat, float), np.asarray(lon, float)) < STORM_KM)
    return hit


def universe() -> pd.DataFrame:
    states = ",".join(f"'US-{s}'" for s in FIPS)
    rows = R.page(R.WFIGS + "/query", {
        "where": f"POOState IN ({states}) AND IncidentTypeCategory='WF' AND (FinalAcres>={R.MIN_ACRES} OR IncidentSize>={R.MIN_ACRES}) "
                 "AND FireDiscoveryDateTime>=DATE '2017-01-01' AND FireDiscoveryDateTime<DATE '2026-01-01'",
        "outFields": "IrwinID,IncidentName,FireDiscoveryDateTime,FinalAcres,IncidentSize,InitialLatitude,InitialLongitude,POOState",
        "returnGeometry": "true", "outSR": 4326})
    u = pd.DataFrame([{**f["attributes"], "x": f.get("geometry", {}).get("x"), "y": f.get("geometry", {}).get("y")} for f in rows])
    u["key"] = u.IrwinID.fillna("").str.strip("{}").str.upper()
    u["name"] = u.IncidentName.fillna("").str.upper().str.strip()
    u["t"] = pd.to_datetime(u.FireDiscoveryDateTime, unit="ms")
    u["acres"] = u[["FinalAcres", "IncidentSize"]].max(axis=1)
    u["lon"], u["lat"] = u.x.fillna(u.InitialLongitude), u.y.fillna(u.InitialLatitude)
    u["state"] = u.POOState.str.replace("US-", "")
    u["source"] = "wfigs"
    u = u.dropna(subset=["lat", "lon", "t"]).drop_duplicates("key")[["key", "name", "t", "lat", "lon", "acres", "source", "state"]].reset_index(drop=True)
    sealed = sealed_rows()
    out = is_sealed(u.lat, u.lon, u.t, u.name, sealed=sealed) | near_sealed_storm(u.lat, u.lon, u.t, sealed)
    print("west universe", len(u), "fires,", int(out.sum()), "dropped near sealed fires,", u.groupby(u.t.dt.year).size().to_dict(), flush=True)
    u = u[~out].reset_index(drop=True)
    u.to_parquet(R.CACHE / "universe.parquet")
    return u


def maps() -> None:
    """Perimeter records' times and sizes across the West, no shapes, without anything that could be a sealed fire."""
    states = ",".join(f"'{s}'" for s in FIPS)
    R.maps(geomac_where=f"state IN ({states})", feds_bbox=BOX)
    sealed = sealed_rows()
    m = pd.read_parquet(R.CACHE / "maps.parquet")
    hit = is_sealed(m.lat, m.lon, m.t, m.name.fillna(""), sealed=sealed)
    m[~hit].to_parquet(R.CACHE / "maps.parquet")
    f = pd.read_parquet(R.CACHE / "feds.parquet")
    hit = is_sealed(f.lat, f.lon, pd.to_datetime(f.t).dt.tz_localize(None), pd.Series([""] * len(f)), sealed=sealed)
    f[~hit].to_parquet(R.CACHE / "feds.parquet")
    print("west maps", len(m), "records, feds", len(f), flush=True)


def wind() -> None:
    """HRRR's wind at each origin. The study's fires are read too in the register's pass, so their stored values go in first."""
    seed = R.CACHE / "wind.parquet"
    if not seed.exists():
        w = pd.read_parquet(ENGINE / "register-cache" / "wind.parquet")
        w[w.key.isin(S.ALL_FIRES)].to_parquet(seed)
    R.wind()


def build() -> pd.DataFrame:
    u = pd.read_parquet(R.CACHE / "universe.parquet").reset_index(drop=True)
    u = u.merge(R.match(u), on="key", how="left")
    u["maps"] = u[["geomac_maps", "oda_maps", "feds_steps"]].max(axis=1)
    u["dup"] = R.duplicates(u)
    w = pd.read_parquet(R.CACHE / "wind.parquet")
    u = u.merge(w[["key", "p90_peak"]], on="key", how="left")
    u["status"] = "candidate"
    u.loc[u.p90_peak.fillna(0) < R.WIND_RULE, "status"] = "calm"
    u.loc[u.maps < R.MIN_MAPS, "status"] = "thin"
    u.loc[u.dup, "status"] = "duplicate"
    u.loc[u.name.str.contains(R.COMPLEX), "status"] = "complex"
    u["fire"] = [f"{R.slug(n, y)}-{s.lower()}" for n, y, s in zip(u.name, u.t.dt.year, u.state, strict=True)]
    u["fire"] = [f if k == 0 else f"{f}-{k + 1}" for f, k in zip(u.fire, u.groupby("fire").cumcount(), strict=True)]
    u["fips"] = u.state.map(FIPS)
    u["socal"] = False
    u["storm"] = None
    live = u.status == "candidate"
    u.loc[live, "storm"] = R.storms(u.t[live], u.state[live].to_numpy())
    u.to_parquet(REGISTER)
    print(u.groupby(["status", "state"]).size().unstack(fill_value=0).to_string())
    print("candidates", int(live.sum()), "in", u.storm.nunique(), "windstorms", flush=True)
    return u


if __name__ == "__main__":
    R.CACHE.mkdir(parents=True, exist_ok=True)
    for step in sys.argv[1:]:
        {"universe": universe, "maps": maps, "wind": wind, "build": build}[step]()
