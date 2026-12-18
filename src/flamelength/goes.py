"""GOES fire detections over a fire, for checking its start and the times of its maps.

    python -m flamelength.goes arrival <fire> [<fire> ...]

GOES ABI L2 fire detections (FDCC, 5-minute CONUS/PACUS sector, about 2 km) from NOAA's open buckets on AWS: GOES-17 for
2019-2022, GOES-18 from 2023, GOES-16 before (its archive has a gap during the December 2017 drift to 75.2 W, so the December
2017 fires can't be checked), and east of GOES-West's reach GOES-16, then GOES-19. `arrival` writes <fire>/goes.npz beside the
fire's perimeters, which it needs first (study.py's perims). The command line serves the study's fires; fetch.py calls `arrival`
for a fire from the register.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .common import S

GOES_EAST_OF = -109.0


def bucket(t: pd.Timestamp, lon: float = -120.0) -> str:
    if lon > GOES_EAST_OF:  # GOES-West's CONUS sector stops short of here
        return "noaa-goes19" if t >= pd.Timestamp("2025-04-07") else "noaa-goes16"
    if t >= pd.Timestamp("2023-01-04"):
        return "noaa-goes18"
    if t >= pd.Timestamp("2019-02-12"):
        return "noaa-goes17"
    return "noaa-goes16"


def keys(b: str, t0: pd.Timestamp, t1: pd.Timestamp) -> list[str]:
    out = []
    for h in pd.date_range(t0.floor("h"), t1, freq="h"):
        prefix = f"ABI-L2-FDCC/{h.year}/{h.dayofyear:03d}/{h.hour:02d}/"
        xml = subprocess.run(["curl", "-s", "--max-time", "60",
                              f"https://{b}.s3.amazonaws.com/?list-type=2&prefix={prefix}"],
                             capture_output=True, text=True).stdout
        out += re.findall(r"<Key>([^<]+)</Key>", xml)
    return out


def scan_time(key: str) -> pd.Timestamp:
    s = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
    y, d, hh, mm, ss = map(int, s.groups())
    return pd.Timestamp(y, 1, 1) + pd.Timedelta(days=d - 1, hours=hh, minutes=mm, seconds=ss)


def latlon(f) -> tuple[np.ndarray, np.ndarray]:
    """Pixel centres of the ABI fixed grid (GOES-R PUG vol. 3, 4.2.8)."""
    p = f["goes_imager_projection"].attrs
    req, rpol = float(p["semi_major_axis"][0]), float(p["semi_minor_axis"][0])
    H = float(p["perspective_point_height"][0]) + req
    lon0 = np.deg2rad(float(p["longitude_of_projection_origin"][0]))
    x = f["x"][:] * f["x"].attrs["scale_factor"][0] + f["x"].attrs["add_offset"][0]
    y = f["y"][:] * f["y"].attrs["scale_factor"][0] + f["y"].attrs["add_offset"][0]
    x, y = np.meshgrid(x, y)
    a = np.sin(x) ** 2 + np.cos(x) ** 2 * (np.cos(y) ** 2 + (req / rpol) ** 2 * np.sin(y) ** 2)
    b = -2 * H * np.cos(x) * np.cos(y)
    c = H ** 2 - req ** 2
    with np.errstate(invalid="ignore"):
        rs = (-b - np.sqrt(b ** 2 - 4 * a * c)) / (2 * a)
    sx, sy, sz = rs * np.cos(x) * np.cos(y), -rs * np.sin(x), rs * np.cos(x) * np.sin(y)
    lat = np.rad2deg(np.arctan((req / rpol) ** 2 * sz / np.sqrt((H - sx) ** 2 + sy ** 2)))
    lon = np.rad2deg(lon0 - np.arctan(sy / (H - sx)))
    return lat, lon


def arrival(fire: str, hours: float = 50.0, before: float = 0.5):
    """Every GOES frame from `before` hours before ignition to `hours` after, cropped to the
    fire's box: the fire mask per pixel per frame, saved to <fire>/goes.npz with each pixel's
    centre. Perimeter times are checked against it (study.py's perims-qc)."""
    import h5py
    import shapely
    from pyproj import Transformer

    dest = S.fire_dir(fire) / "goes.npz"
    if dest.exists():
        return
    p = pd.read_parquet(S.fire_dir(fire) / "perims.parquet")
    x0, y0, x1, y1 = shapely.union_all(shapely.from_wkb(p.wkb[p.hours <= max(72, p.hours.min())])).bounds
    lon, lat = Transformer.from_crs(S.UTM, "EPSG:4326", always_xy=True).transform(
        [x0 - 5000, x1 + 5000, x0 - 5000, x1 + 5000], [y0 - 5000, y0 - 5000, y1 + 5000, y1 + 5000])
    start = S.start_utc(fire)
    t0, t1 = start - pd.Timedelta(hours=before), start + pd.Timedelta(hours=hours)
    b = bucket(t0, (min(lon) + max(lon)) / 2)
    ks = [k for k in keys(b, t0, t1) if t0 <= scan_time(k) <= t1]

    def get(k):
        return k, subprocess.run(["curl", "-s", "--max-time", "120", f"https://{b}.s3.amazonaws.com/{k}"],
                                 capture_output=True).stdout

    win, frames, times = None, [], []
    with ThreadPoolExecutor(8) as ex:
        for k, buf in ex.map(get, ks):
            try:
                f = h5py.File(io.BytesIO(buf), "r")
            except OSError:
                continue
            with f:
                if win is None:
                    glat, glon = latlon(f)
                    inside = (glat >= min(lat)) & (glat <= max(lat)) & (glon >= min(lon)) & (glon <= max(lon))
                    jj, ii = np.nonzero(inside)
                    win = (slice(jj.min(), jj.max() + 1), slice(ii.min(), ii.max() + 1))
                frames.append(f["Mask"][win].astype(np.int16))
                times.append(scan_time(k))
    order = np.argsort(times)
    np.savez_compressed(dest, times=np.array(times, "datetime64[s]")[order].astype(np.int64),
                        mask=np.stack(frames)[order], lat=glat[win], lon=glon[win], satellite=b)
    log_t = [times[i] for i in order]
    print(fire, b, len(frames), "frames", log_t[0], "->", log_t[-1], frames[0].shape, flush=True)


def main(step: str, *fires: str):
    assert step == "arrival", __doc__
    for fire in fires:
        arrival(fire)


if __name__ == "__main__":
    main(*sys.argv[1:])
