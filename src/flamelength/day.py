"""Experimental: the day's weather for holding. Red Flag Warnings at the start, and the start's wind, gust and mixing from HRRR and RTMA.

    python -m flamelength.day

Writes fire-engine/day/weather.csv under the data root, one row per fit fire (`inputs.everything()`, which holds no sealed fire). Warnings count only if
issued before ignition. The weather is the start's own hours, from the files the fit fires already have, so a run's wind factor can
scale the winds in it. The warnings archive (Iowa Environmental Mesonet, `sources/warnings/`) is read only at the fit fires' starts.

This is data for an experiment, a holding that answers to the day it works in. No fit reads it yet, and none of the data comes with this
package.
"""

from __future__ import annotations

import struct
import zipfile

import numpy as np
import pandas as pd
import shapely

from .common import ENGINE, S
from .fetch import sealed_fires
from .inputs import everything, point_at

SRC = ENGINE / "sources"
OUT = ENGINE / "day" / "weather.csv"
EARLY, LATER = 6, 12  # hours after ignition: the first stretch crews work, and the first shift


def rings(shp: bytes, offset: int) -> list[np.ndarray]:
    """One polygon record's rings, from its byte offset in the .shp."""
    pos = offset + 8
    (kind,) = struct.unpack("<i", shp[pos:pos + 4])
    if kind == 0:
        return []
    assert kind in (5, 15, 25), f"not a polygon: shape type {kind}"
    nparts, npoints = struct.unpack("<2i", shp[pos + 36:pos + 44])
    parts = list(struct.unpack(f"<{nparts}i", shp[pos + 44:pos + 44 + 4 * nparts])) + [npoints]
    pts = np.frombuffer(shp, "<f8", count=2 * npoints, offset=pos + 44 + 4 * nparts).reshape(-1, 2)
    return [pts[a:b] for a, b in zip(parts[:-1], parts[1:])]


def inside(rs: list[np.ndarray], lon: float, lat: float) -> bool:
    """Even-odd over the rings, so holes count as outside."""
    return sum(bool(shapely.contains_xy(shapely.Polygon(r), lon, lat)) for r in rs if len(r) >= 4) % 2 == 1


def dbf(b: bytes, keep: tuple[str, ...]) -> pd.DataFrame:
    """These text columns of a dBase table, in record order, which is the .shp's."""
    n, header, size = struct.unpack("<IHH", b[4:12])
    cols, pos, start = {}, 32, 1
    while b[pos] != 0x0D:
        name, width = b[pos:pos + 11].split(b"\0")[0].decode(), b[pos + 16]
        cols[name] = (start, width)
        start, pos = start + width, pos + 32
    recs = [b[header + k * size:header + (k + 1) * size] for k in range(n)]
    return pd.DataFrame({c: [r[cols[c][0]:sum(cols[c])].decode("latin-1").strip() for r in recs] for c in keep})


def warnings(year: int) -> tuple[pd.DataFrame, bytes, np.ndarray]:
    """A year's fire-weather products, their .shp bytes and each record's offset."""
    z = zipfile.ZipFile(SRC / "warnings" / f"fire-weather-{year}.zip")
    stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
    d = dbf(z.read(stem + ".dbf"), ("ISSUED", "EXPIRED", "INIT_ISS", "PHENOM", "SIG"))  # the zip's CSV has rows with stray commas
    for c in ("ISSUED", "EXPIRED", "INIT_ISS"):
        d[c] = pd.to_datetime(d[c], format="%Y%m%d%H%M", errors="coerce")
    shx = z.read(stem + ".shx")
    offsets = np.array([struct.unpack(">i", shx[k:k + 4])[0] * 2 for k in range(100, len(shx), 8)])
    assert len(offsets) == len(d), f"{year}: {len(offsets)} shapes against {len(d)} rows"
    return d, z.read(stem + ".shp"), offsets


def red_flag(fires: pd.DataFrame) -> pd.DataFrame:
    """For each fire: a warning or watch valid at ignition, and a warning valid at any time in its first LATER hours, each issued before
    ignition, over the start."""
    out = []
    for year, g in fires.groupby(fires.t.dt.year):
        d, shp, offsets = warnings(int(year))
        for f in g.itertuples():
            issued = d.INIT_ISS.fillna(d.ISSUED) < f.t
            valid = d.EXPIRED > d.ISSUED
            row = {"fire": f.fire}
            for name, sig, t1 in (("rfw_now", "W", f.t), ("watch_now", "A", f.t), ("rfw_later", "W", f.t + pd.Timedelta(hours=LATER))):
                m = issued & valid & (d.SIG == sig) & (d.PHENOM == "FW") & (d.ISSUED <= t1) & (d.EXPIRED > f.t)
                row[name] = any(inside(rings(shp, offsets[k]), f.lon, f.lat) for k in np.flatnonzero(m.to_numpy()))
            out.append(row)
    return pd.DataFrame(out)


def at_start(path, lat: float, lon: float, t: pd.Timestamp, fields) -> dict:
    """The start's cell, hour by hour: each field's mean over the first EARLY hours and its peak over the first LATER."""
    if not path.exists():
        return {}
    d = np.load(path)
    j, i = np.unravel_index(np.argmin((d["lat"] - lat) ** 2 + ((d["lon"] - lon) * np.cos(np.deg2rad(lat))) ** 2), d["lat"].shape)
    h = (pd.to_datetime(d["times"], unit="s") - t).total_seconds().to_numpy() / 3600
    early, later = (h > -1) & (h <= EARLY), (h > -1) & (h <= LATER)
    row = {}
    for name, fn in fields.items():
        v = fn(d)[:, j, i]
        row[f"{name}_mean{EARLY}"] = float(np.nanmean(v[early])) if early.any() else np.nan
        row[f"{name}_max{LATER}"] = float(np.nanmax(v[later])) if later.any() else np.nan
    return row


def rh(t2, dpt):  # rtma_dry is 100 less this, so its peak is the driest hour
    """Relative humidity, per cent, from temperature and dew point in kelvin (Magnus)."""
    a, b = 17.625, 243.04
    tc, dc = t2 - 273.15, dpt - 273.15
    return 100 * np.exp(a * dc / (b + dc) - a * tc / (b + tc))


def main() -> None:
    fires = [f for f in everything() if f not in sealed_fires()]
    rows = []
    for f in fires:
        point_at(f)
        rows.append({"fire": f, "t": S.start_utc(f), "lat": S.ALL_FIRES[f]["lat"], "lon": S.ALL_FIRES[f]["lon"]})
    fires = pd.DataFrame(rows)
    weather = []
    for f in fires.itertuples():
        row = {"fire": f.fire}
        row |= at_start(SRC / "hrrr" / f"{f.fire}.npz", f.lat, f.lon, f.t,
                        {"wind80": lambda d: np.hypot(d["u80"], d["v80"]), "hpbl": lambda d: d["hpbl"]})
        row |= at_start(SRC / "hrrr-gust" / f"{f.fire}.npz", f.lat, f.lon, f.t, {"gust": lambda d: d["gust"]})
        row |= at_start(SRC / "rtma" / f"{f.fire}.npz", f.lat, f.lon, f.t,
                        {"rtma_wind": lambda d: np.hypot(d["u"], d["v"]), "rtma_gust": lambda d: d["gust"], "rtma_dry": lambda d: 100 - rh(d["t2"], d["dpt"])})
        weather.append(row)
    out = fires.merge(red_flag(fires), on="fire").merge(pd.DataFrame(weather), on="fire")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"{len(out)} fires -> {OUT.relative_to(ENGINE)}")
    print(out.drop(columns=["fire", "t", "lat", "lon"]).describe().T.round(2).to_string())
    print("Red Flag at ignition:", int(out.rfw_now.sum()), " watch:", int(out.watch_now.sum()), f" warning in the first {LATER} h:", int(out.rfw_later.sum()))


if __name__ == "__main__":
    main()
