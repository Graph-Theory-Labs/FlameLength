"""A fire's inputs for the core, from what the study's functions fetched, cached under fire-engine/inputs/ in the data root.

    python -m flamelength.inputs all [lanes]     every fit fire, one process each
    python -m flamelength.inputs one <fire>
    python -m flamelength.inputs roads [lanes]   every fit fire's distance to a road
    python -m flamelength.inputs dry <fire>      one fire's codes and wind factor with dry fields burning
    python -m flamelength.inputs drys [lanes]    every fit fire's

Fuels and canopy are LANDFIRE's at 30 m, with the Cropland Data Layer's crops as unburnable farmland and orchards marked, as in
the study. Slope comes from the elevation grid itself, so its bearings are on the fire's own grid; LANDFIRE's aspect layer differs
from them by a median of 4 degrees on Woolsey. Weather is hourly HRRR on a 300 m grid, with its wind turned to the fire grid's axes. Dead moisture is the study's: 1 and 10 hour from the hour's air (NFDRS 1978 ratios to Simard's EMC), 100 hour from
gridMET's daily value. A sealed fire is refused.

Every fit after fit5 burns dry fields (`dry`, below), from a file kept beside each fire's inputs, so earlier fits run as they did.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, label, sobel
from scipy.spatial import cKDTree

from .common import DATA, FIRES, HOME, S, configure, module, use_study
from .core import ORCHARD, FireArrays
from .fetch import LOGS, fit_fires, row_of, sealed_fires, spec_of
from .fuels import SCOTT_BURGAN, waf_sheltered, waf_unsheltered

OUT = HOME / "inputs"  # a set apart (FLAMELENGTH_SET) keeps its inputs in its own folder
GRIDMET = DATA / "la-fire-risk" / "gridmet"
GRIDMET_NCSS = "http://thredds.northwestknowledge.net:8080/thredds/ncss/agg_met_fm100_1979_CurrentYear_CONUS.nc"
GRIDMET_VAR = "dead_fuel_moisture_100hr"
MIN_FUEL_PATCH_HA = 50.0  # the study's rule: a fire that grew large started next to enough to grow
SHELTERED_FILL = 0.05  # crown fill above which the canopy shelters the fuel (Andrews 2012)
# Dry fields burn, so the wind gate (sanity.py) counts a stop at one as a failure, as it does a stop at a
# town. Every fit after fit5 reads them as GR2 grass, as the gate's test turns them: cells the fuel build left with nothing to burn,
# where LANDFIRE marks no water, snow, bare ground or town, and the Cropland Data Layer calls grain, hay, clover, sod, fallow, shrub or
# pasture (sanity.DRY). Crops kept green stay off.
DRY_CDL = frozenset({21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 37, 58, 59, 60, 205, 61, 152, 176})
DRY_GRASS = 102
DRY_FIELDS = os.environ.get("FLAMELENGTH_FIT", "fit3") not in ("fit3", "fit4", "fit5")
NOT_FIELDS = (91, 92, 98, 99)  # LANDFIRE's developed land, snow, open water and bare ground


def point_at(fire: str) -> None:
    """Point the study's functions at this fire, wherever it lives."""
    if fire in sealed_fires():
        raise SystemExit(f"{fire} is sealed.")
    if fire in S.FIRES or fire in S.EXAM:
        use_study()
    else:
        configure(fire, spec_of(row_of(fire)))


def tif(fire: str, name: str) -> np.ndarray:
    import rasterio

    with rasterio.open(S.fire_dir(fire) / "fuels" / f"{name}.tif") as r:
        return r.read(1)


def fuel_codes(fire: str) -> np.ndarray:
    """Scott and Burgan codes, ORCHARD added in orchards, 0 where nothing burns."""
    fuel = tif(fire, "FBFM40")
    codes = np.where(np.isin(fuel, list(SCOTT_BURGAN)), fuel, 0).astype(np.int16)
    if (S.fire_dir(fire) / "fuels" / "CDL.tif").exists():
        cdl = tif(fire, "CDL")
        crop = np.isin(cdl, list(S.CDL_CULTIVATED)) & ~np.isin(fuel, (91, 98, 99))
        orchard = crop & np.isin(cdl, list(S.CDL_ORCHARD))
        codes[crop & ~orchard] = 0
        codes[orchard & (codes > 0)] += ORCHARD
    return codes


def slope(fire: str, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Rise per metre eastward and northward, by Horn's weights, from the elevation grid."""
    z = tif(fire, "Elev").astype(np.float32)
    bad = z < -1000
    if bad.any():
        z[bad] = np.median(z[~bad])
    return sobel(z, axis=1) / (8 * cell), -sobel(z, axis=0) / (8 * cell)


def wind_factor(codes: np.ndarray, fire: str) -> np.ndarray:
    """20 ft wind to midflame, per cell: under the canopy where there's enough of one, else from the fuel bed's depth."""
    depth = np.ones(codes.shape, np.float32)
    for c, m in SCOTT_BURGAN.items():
        depth[(codes == c) | (codes == c + ORCHARD)] = m.depth
    cc = np.clip(tif(fire, "CC"), 0, 100) / 100
    ch = np.clip(tif(fire, "CH"), 0, None) / 10
    cbh = np.clip(tif(fire, "CBH"), 0, None) / 10
    ratio = np.where(ch > 0, np.clip((ch - cbh) / np.maximum(ch, 0.1), 0, 1), 0)
    fill = cc / 3 * ratio
    out = waf_unsheltered(depth).astype(np.float32)
    shelter = (fill > SHELTERED_FILL) & (ch > 2)
    out[shelter] = waf_sheltered(ch[shelter] * 3.2808, fill[shelter]).astype(np.float32)
    return np.clip(out, 0.05, 0.9)


def fm100(fire: str, days: list, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """gridMET's 100-hour moisture (%) per local day at UTM points, taking the nearest land cell. From Southern California's cache in its box (socal.py),
    otherwise fetched once for this fire."""
    from pyproj import Transformer

    plon, plat = Transformer.from_crs(S.UTM, "EPSG:4326", always_xy=True).transform(gx.ravel(), gy.ravel())
    k = np.cos(np.deg2rad(plat.mean()))
    m = json.loads((GRIDMET / "fm100.json").read_text())
    if m["lat"][-1] < plat.min() and plat.max() < m["lat"][0] and m["lon"][0] < plon.min() and plon.max() < m["lon"][-1]:
        a = np.load(GRIDMET / "fm100.npy", mmap_mode="r")
        lat, lon = np.meshgrid(m["lat"], m["lon"], indexing="ij")
        out = []
        for d in days:
            raw = np.asarray(a[m["days"].index(d.isoformat())])
            raw = raw.view(np.uint16) if raw.dtype == np.int16 else raw  # stored _Unsigned
            land = raw != m["fill"]
            val = raw[land].astype(np.float32) * m["scale"] + m["offset"]
            _, near = cKDTree(np.column_stack([lat[land], lon[land] * k])).query(np.column_stack([plat, plon * k]))
            out.append(val[near].reshape(gx.shape))
        return np.stack(out)

    cache = FIRES / fire / "fm100.nc"
    if not cache.exists():
        q = {"var": GRIDMET_VAR, "north": plat.max() + 0.1, "south": plat.min() - 0.1, "west": plon.min() - 0.1, "east": plon.max() + 0.1,
             "disableProjSubset": "on", "horizStride": 1, "time_start": f"{days[0].isoformat()}T00:00:00Z",
             "time_end": f"{days[-1].isoformat()}T23:59:59Z", "timeStride": 1, "accept": "netcdf"}
        with urllib.request.urlopen(GRIDMET_NCSS + "?" + urllib.parse.urlencode(q), timeout=300) as r:
            body = r.read()
        cache.write_bytes(body)
    return read_fm100_nc(cache, days, plat, plon, k, gx.shape)


def read_fm100_nc(path: Path, days: list, plat: np.ndarray, plon: np.ndarray, k: float, shape: tuple) -> np.ndarray:
    """gridMET's subset, day by latitude by longitude whatever its `dimensions` attribute says, stored as unsigned shorts."""
    from scipy.io import netcdf_file

    with netcdf_file(path, mmap=False) as nc:
        v = nc.variables[GRIDMET_VAR]
        raw = v.data.astype(np.int16).view(np.uint16)
        fill, scale, add = int(v._FillValue), float(v.scale_factor), float(v.add_offset)
        when = [pd.Timestamp("1900-01-01").date() + pd.Timedelta(days=float(d)) for d in nc.variables["day"].data]
        lat, lon = np.meshgrid(nc.variables["lat"].data.astype(float), nc.variables["lon"].data.astype(float), indexing="ij")
    assert raw.shape == (len(when), *lat.shape)
    out = []
    for d in days:
        n = int(np.argmin([abs((w - d).days) for w in when]))
        land = raw[n] != fill
        _, near = cKDTree(np.column_stack([lat[land], lon[land] * k])).query(np.column_stack([plat, plon * k]))
        out.append((raw[n][land].astype(np.float32) * scale + add)[near].reshape(shape))
    return np.stack(out)


def weather(fire: str, shape: tuple, transform, cell: float, wcell: float) -> dict:
    from pyproj import Transformer
    from rasterio import Affine

    ny, nx = int(np.ceil(shape[0] * cell / wcell)), int(np.ceil(shape[1] * cell / wcell))
    wt = Affine(wcell, 0, transform.c, 0, -wcell, transform.f)
    gx, gy = wt * np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5)
    w = S.hrrr_at(fire, gx, gy, ("u", "v", "t2", "rh"))
    for k, a in w.items():  # HRRR's box can stop just short of the grid's corners
        for h in range(len(a)):
            bad = ~np.isfinite(a[h])
            if bad.any():
                _, near = cKDTree(np.column_stack([gx[~bad], gy[~bad]])).query(np.column_stack([gx[bad], gy[bad]]))
                a[h][bad] = a[h][~bad][near]
    lon, lat = Transformer.from_crs(S.UTM, "EPSG:4326", always_xy=True).transform(gx, gy)
    nx_, ny_ = Transformer.from_crs("EPSG:4326", S.UTM, always_xy=True).transform(lon, lat + 0.01)
    north = np.arctan2(nx_ - gx, ny_ - gy)  # true north's bearing on this grid
    u = w["u"] * np.cos(north) + w["v"] * np.sin(north)
    v = -w["u"] * np.sin(north) + w["v"] * np.cos(north)
    e = S.emc(w["t2"] - 273.15, np.clip(w["rh"], 0, 100))
    t0 = S.hrrr_t0(fire)
    days = list((t0 + pd.to_timedelta(np.arange(len(u)), unit="h")).tz_localize("UTC").tz_convert(S.PACIFIC).date)
    uniq = sorted(set(days))
    m100 = fm100(fire, uniq, gx, gy)[[uniq.index(d) for d in days]]
    return {"u": u, "v": v, "m1": np.maximum(1.03 * e, 2.0) / 100, "m10": np.maximum(1.28 * e, 2.0) / 100, "m100": m100 / 100, "t2": w["t2"] - 273.15}


def ignition(fire: str, codes: np.ndarray, transform, cell: float) -> tuple[int, int]:
    """The reported point, or the nearest fuel joined to at least 50 ha of fuel."""
    i0, j0 = S.ignition_cell(fire, transform)
    i0, j0 = min(max(i0, 0), codes.shape[0] - 1), min(max(j0, 0), codes.shape[1] - 1)
    burnable = codes > 0
    lab, _ = label(burnable)
    big = (np.bincount(lab.ravel())[lab] * cell ** 2 >= MIN_FUEL_PATCH_HA * 1e4) & burnable
    if not big[i0, j0]:
        ii, jj = np.nonzero(big)
        k = np.argmin(np.hypot(ii - i0, jj - j0))
        i0, j0 = int(ii[k]), int(jj[k])
    return i0, j0


def road_distance(fire: str) -> Path:
    """Metres from each cell to the nearest OpenStreetMap road, tracks included, cached beside the fire's inputs. The map is today's, so
    it can hold roads built since the fire. A window with no road in it measures to its edge, the nearest a road could be."""
    import rasterio.features
    import shapely

    point_at(fire)
    fuel, transform = S.grid(fire)
    roads = pd.read_parquet(S.fire_dir(fire) / "roads.parquet")
    if len(roads):
        lines = rasterio.features.rasterize(((g, 1) for g in shapely.from_wkb(roads.wkb)), out_shape=fuel.shape, transform=transform, dtype=np.uint8, all_touched=True)
    else:
        lines = np.zeros(fuel.shape, np.uint8)
        lines[0, :] = lines[-1, :] = lines[:, 0] = lines[:, -1] = 1
    d = distance_transform_edt(lines == 0).astype(np.float32) * S.CELL
    path = OUT / f"{fire}.road.npy"
    np.save(path, d)
    return path


def build(fire: str) -> Path:
    import rasterio.features  # noqa: F401 - burned_obs needs it

    point_at(fire)
    cell, wcell = S.CELL, S.WX_CELL
    fuel, transform = S.grid(fire)
    codes = fuel_codes(fire)
    sx, sy = slope(fire, cell)
    wx = weather(fire, fuel.shape, transform, cell, wcell)
    i0, j0 = ignition(fire, codes, transform, cell)
    offset = (S.start_utc(fire) - S.hrrr_t0(fire)).total_seconds()
    maps = S.burned_obs(fire, fuel.shape, transform)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"{fire}.tmp.npz"
    np.savez(tmp, codes=codes, sx=sx.astype(np.float32), sy=sy.astype(np.float32), waf=wind_factor(codes, fire), cbh=np.clip(tif(fire, "CBH"), 0, None).astype(np.float32) / 10,
             cbd=np.clip(tif(fire, "CBD"), 0, None).astype(np.float32) / 100, ch=np.clip(tif(fire, "CH"), 0, None).astype(np.float32) / 10,
             **{k: v.astype(np.float32) for k, v in wx.items()}, i0=i0, j0=j0, offset_s=offset, cell=cell, wcell=wcell,
             map_hours=np.array([h for h, _, _ in maps], np.float32), map_cells=np.stack([np.packbits(m) for _, _, m in maps]) if maps else np.zeros((0, 1), np.uint8))
    tmp.rename(OUT / f"{fire}.npz")
    return OUT / f"{fire}.npz"


def dry_cells(codes: np.ndarray, fuel: np.ndarray, cdl: np.ndarray) -> np.ndarray:
    """The dry fields: nothing to burn in `codes`, a LANDFIRE class that isn't water, snow, bare ground or town, and a dry CDL class."""
    named = np.isin(fuel, list(SCOTT_BURGAN)) | np.isin(fuel, (*NOT_FIELDS, 93))  # anything else in FBFM40 is no data
    return (codes == 0) & named & ~np.isin(fuel, NOT_FIELDS) & np.isin(cdl, list(DRY_CDL))


def dry(fire: str) -> Path:
    """The fire's codes and wind factor with its dry fields as GR2 grass, beside its inputs."""
    point_at(fire)
    d = np.load(OUT / f"{fire}.npz")
    codes = d["codes"].copy()
    fuel = tif(fire, "FBFM40")
    cdl = tif(fire, "CDL") if (S.fire_dir(fire) / "fuels" / "CDL.tif").exists() else np.zeros_like(fuel)
    m = dry_cells(codes, fuel, cdl)
    codes[m] = DRY_GRASS
    path = OUT / f"{fire}.dry.npz"
    tmp = OUT / f"{fire}.dry.tmp.npz"
    np.savez(tmp, codes=codes, waf=wind_factor(codes, fire), cells=int(m.sum()))
    tmp.rename(path)
    return path


def load(fire: str, folder: Path | None = None, dry_fields: bool | None = None) -> tuple[FireArrays, list[tuple[float, np.ndarray]]]:
    """A fire's arrays, and its maps as (hours after ignition, burned mask), from `folder` (this set's inputs by default). Dry fields
    burn in every fit after fit5, unless `dry_fields` says otherwise."""
    if fire in sealed_fires():
        raise SystemExit(f"{fire} is sealed.")
    folder = OUT if folder is None else folder
    d = dict(np.load(folder / f"{fire}.npz"))
    if DRY_FIELDS if dry_fields is None else dry_fields:
        path = folder / f"{fire}.dry.npz"
        assert path.exists(), f"{fire} has no dry-field file: inputs.py dry"
        x = np.load(path)
        d["codes"], d["waf"] = x["codes"], x["waf"]
    keys = ("codes", "sx", "sy", "waf", "cbh", "cbd", "ch", "u", "v", "m1", "m10", "m100", "t2")
    road = folder / f"{fire}.road.npy"
    f = FireArrays(**{k: d[k] for k in keys}, i0=int(d["i0"]), j0=int(d["j0"]), offset_s=float(d["offset_s"]), cell=float(d["cell"]), wcell=float(d["wcell"]),
                   road=np.load(road) if road.exists() else None)
    ny, nx = f.codes.shape
    maps = [(float(h), np.unpackbits(p, count=ny * nx).reshape(ny, nx).astype(bool)) for h, p in zip(d["map_hours"], d["map_cells"])]
    return f, maps


def study_fires() -> list[str]:
    return list(S.FIRES)


def everything() -> list[str]:
    """The fit set: the study's training fires and the new ones. The exam fires stay out of the spread fit's scoring list."""
    return list(S.FIRES) + list(S.EXAM) + fit_fires()


def spawn(fire: str, step: str = "one") -> tuple[str, int]:
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / f"inputs-core-{fire}.log", "a") as log:
        return fire, subprocess.run([*module("inputs"), step, fire], stdout=log, stderr=subprocess.STDOUT).returncode


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "one":
        print(build(a[1]), flush=True)
    elif a[0] == "road":
        print(road_distance(a[1]), flush=True)
    elif a[0] == "dry":
        print(dry(a[1]), flush=True)
    elif a[0] in ("all", "roads", "drys"):
        lanes = int(a[1]) if len(a) > 1 else 4
        step, done = {"all": ("one", "{}.npz"), "roads": ("road", "{}.road.npy"), "drys": ("dry", "{}.dry.npz")}[a[0]]
        todo = [f for f in everything() if not (OUT / done.format(f)).exists()]
        with ThreadPoolExecutor(lanes) as ex:
            for k, (fire, code) in enumerate(ex.map(lambda f: spawn(f, step), todo), 1):
                print(f"{k}/{len(todo)} {fire}{'' if code == 0 else f' FAILED (exit {code})'}", flush=True)
