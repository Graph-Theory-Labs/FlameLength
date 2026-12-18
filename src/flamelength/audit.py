"""The error check (docs/experiments.md, "Error analysis"): what the misses are made of, one figure and one row per fire.

    FLAMELENGTH_FIT=fit5 python -m flamelength.audit pick         the 30 misses and the 10 best
    FLAMELENGTH_FIT=fit5 python -m flamelength.audit runs         each picked fire's arrival grids
    FLAMELENGTH_FIT=fit5 [FLAMELENGTH_SET=west] python -m flamelength.audit evidence
                                                                  the ground, scars, lines, maps and GOES of the picked fires in that set
    FLAMELENGTH_FIT=fit5 python -m flamelength.audit figures      one PNG per fire, and audit/numbers.csv

The fires are the conditioning experiment's windy fires under its baseline with no runaway stop and holding on
(`step4/free-<law>-holdon.csv`, from condition.py's free), ranked by the two
laws' mean overlap. The runs are `fit5` as it stands, 8 members on that experiment's seed, with no runaway stop: both laws with holding on,
and the wind law with it off. Burn scars are MTBS's and NIFC's perimeters from the 10 years before the fire; crew lines are the
dozer and fire lines from NIFC's archive, which starts in 2022. Both had sealed fires dropped on the way in, and the fires come from
`windy.table()`, which drops them too.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from .common import ENGINE

OUT = ENGINE / "step4" / "audit"
SRC = ENGINE / "sources"
MISSES, BEST = 30, 10
SCAR_YEARS = 10
RUNS = (("wind", "on"), ("rothermel", "on"), ("wind", "off"))
NEVER = 1e9
FIRE_CODES = {10, 11, 12, 13, 14, 15, 30, 31, 32, 33, 34, 35}  # GOES's fire categories
NEAR_M = 6000.0  # a pixel counts as near the start within 6 km, as when the study's starts were checked
# LANDFIRE's non-burnable codes, and the crops the Cropland Data Layer turns off (class 6 here)
GROUND = {1: ("urban", 91), 2: ("snow", 92), 3: ("agriculture", 93), 4: ("water", 98), 5: ("bare", 99)}
CROPS = 6
FUEL_GROUPS = (("grass", 101, 109), ("grass-shrub", 121, 124), ("shrub", 141, 149), ("timber understory", 161, 165), ("timber litter", 181, 189),
               ("slash", 201, 204))


def picked() -> pd.DataFrame:
    return pd.read_csv(OUT / "picked.csv", index_col="fire")


def pick() -> None:
    from .windy import table

    d = table()
    w = d[d.windy]
    s = pd.concat({law: pd.read_csv(ENGINE / "step4" / f"free-{law}-holdon.csv").set_index("fire") for law in ("wind", "rothermel")}, axis=1)
    s = s.reindex(w.index)
    assert s.loc[:, (slice(None), ["sorensen", "log_area"])].notna().all().all(), "a windy fire has no uncapped baseline"
    m = (s[("wind", "sorensen")] + s[("rothermel", "sorensen")]) / 2
    order = m.sort_values()
    out = pd.DataFrame({"group": ["miss"] * MISSES + ["best"] * BEST}, index=list(order.index[:MISSES]) + list(order.index[-BEST:]))
    out.index.name = "fire"
    out["set"], out["place"] = w.set[out.index], w.place[out.index]
    out["mean_overlap"] = m[out.index].round(4)
    for law in ("wind", "rothermel"):
        out[f"{law}_overlap"] = s.loc[out.index, (law, "sorensen")].round(4)
        out[f"{law}_area"] = np.exp(s.loc[out.index, (law, "log_area")]).round(3)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "picked.csv")
    print(out.groupby(["group", "set"]).size().to_string())


def runs() -> None:
    from .condition import BASELINE, MEMBERS, Loaded, base, grid, load
    from .windy import table

    d = table()
    p = picked()
    bases = {law: base(law, d) for law in ("wind", "rothermel")}
    for k, fire in enumerate(p.index, 1):
        todo = [(law, hold) for law, hold in RUNS if not (OUT / f"{fire}-{law}-hold{hold}.npy").exists()]
        if not todo:
            continue
        f, maps = load(fire, p.set[fire])
        stop = min(48.0, max(h for h, _ in maps) + 1.0)
        with Loaded(f, gaps=True) as g:
            for law, hold in todo:
                s = {**bases[law][fire], **grid()[BASELINE]}
                if hold == "off":
                    s["hold_rate"] = 0.0
                out = g.run([{**s, "seed": s["seed"] + j} for j in range(MEMBERS)], hours=stop, max_cells=0)
                T = np.median(out["T"], axis=0) if MEMBERS > 1 else out["T"][0]
                np.save(OUT / f"{fire}-{law}-hold{hold}.npy", T.astype(np.float32))
        print(f"runs {k}/{len(p)} {fire}", flush=True)


def _to_utm(geoms, crs: str):
    import shapely
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return shapely.transform(geoms, lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))


def _raster(geoms, shape, transform, touched: bool) -> np.ndarray:
    import rasterio.features

    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, bool)
    return rasterio.features.rasterize(((g, 1) for g in geoms), out_shape=shape, transform=transform, dtype=np.uint8, all_touched=touched).astype(bool)


def _parts(folder: str, cols: list[str], box: tuple[float, float, float, float]) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(SRC / folder / "*.parquet"))):
        x = pd.read_parquet(f, columns=[c for c in cols if c])
        rows.append(x[x.lon.between(box[0], box[2]) & x.lat.between(box[1], box[3])])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


def evidence() -> None:
    """For the picked fires in this process's set: ground classes, old scars, crew lines, roads, the reported start, GOES and the maps' sources."""
    import shapely

    from .common import S
    from .inputs import point_at, tif

    west = os.environ.get("FLAMELENGTH_SET") == "west"
    p = picked()
    p = p[p.set == ("west" if west else "ca")]
    mtbs = pd.read_parquet(SRC / "history" / "mtbs.parquet", columns=["incid_name", "ig_date", "lat", "lon", "wkb"])
    mtbs["ig_date"] = pd.to_datetime(mtbs.ig_date, errors="coerce")
    for fire in p.index:
        dest = OUT / f"{fire}-evidence.npz"
        if dest.exists():
            continue
        point_at(fire)
        fb, tr = S.grid(fire)
        ny, nx = fb.shape
        cls = np.zeros(fb.shape, np.uint8)
        for k, (_, code) in GROUND.items():
            cls[fb == code] = k
        if (S.fire_dir(fire) / "fuels" / "CDL.tif").exists():
            cdl = tif(fire, "CDL")
            crop = np.isin(cdl, list(S.CDL_CULTIVATED)) & ~np.isin(fb, (91, 98, 99)) & ~np.isin(cdl, list(S.CDL_ORCHARD))
            cls[crop] = CROPS
        start = S.start_utc(fire)
        from pyproj import Transformer

        back = Transformer.from_crs(S.UTM, "EPSG:4326", always_xy=True)
        xs, ys = tr * (np.array([0, nx, 0, nx]), np.array([0, 0, ny, ny]))
        lon, lat = back.transform(xs, ys)
        pad = 0.25
        box = (min(lon) - pad, min(lat) - pad, max(lon) + pad, max(lat) + pad)
        # old scars: the 10 years before, this fire's own record excluded by date
        m = mtbs[mtbs.lon.between(box[0], box[2]) & mtbs.lat.between(box[1], box[3])]
        m = m[(m.ig_date < start - pd.Timedelta(days=2)) & (m.ig_date >= start - pd.DateOffset(years=SCAR_YEARS))]
        n = _parts("history/nifc", ["FIRE_YEAR_INT", "INCIDENT", "lat", "lon", "wkb"], box)
        n = n[(n.FIRE_YEAR_INT < start.year) & (n.FIRE_YEAR_INT >= start.year - SCAR_YEARS)]
        scar_geoms = _to_utm(shapely.from_wkb(pd.concat([m.wkb, n.wkb]).to_numpy()), S.UTM) if len(m) + len(n) else []
        scars = _raster(list(scar_geoms), fb.shape, tr, touched=False)
        # crew lines: dozer lines of the fire's year, and that year's fire lines, dated from the start to 60 days on where dated
        lines_geoms = []
        dz = _parts("lines/dozer", ["Year", "IncidentName", "lat", "lon", "wkb"], box)
        dz = dz[pd.to_numeric(dz.Year, errors="coerce") == start.year]
        lines_geoms += list(shapely.from_wkb(dz.wkb.to_numpy()))
        if (SRC / "lines" / f"line-{start.year}").exists():
            ln = _parts(f"lines/line-{start.year}", ["IncidentName", "FeatureCategory", "CreateDate", "lat", "lon", "wkb"], box)
            when = pd.to_datetime(ln.CreateDate, unit="ms", errors="coerce") if np.issubdtype(ln.CreateDate.dtype, np.number) else pd.to_datetime(ln.CreateDate, errors="coerce")
            when = when.dt.tz_localize(None) if getattr(when.dt, "tz", None) is not None else when
            keep = when.isna() | ((when >= start - pd.Timedelta(days=1)) & (when <= start + pd.Timedelta(days=60)))
            lines_geoms += list(shapely.from_wkb(ln.wkb[keep].to_numpy()))
        lines = _raster(list(_to_utm(np.array(lines_geoms, dtype=object), S.UTM)) if lines_geoms else [], fb.shape, tr, touched=True)
        # the reported start, before inputs.ignition moved it to fuel
        ri, rj = S.ignition_cell(fire, tr)
        # GOES: detected pixels by hour after the start
        goes_h, goes_n, first, goes_from = np.zeros(0), np.zeros(0), np.nan, np.nan
        gpath = S.fire_dir(fire) / "goes.npz"
        if gpath.exists():
            g = np.load(gpath)
            t = g["times"].astype(np.int64)
            t = pd.to_datetime(t, unit="ns" if t.max() > 1e15 else "s")
            goes_h = ((t - start).total_seconds() / 3600).to_numpy()
            fire_px = np.isin(g["mask"], list(FIRE_CODES))  # the study's fire categories; the rest are cloud, clear and the like
            gx, gy = Transformer.from_crs("EPSG:4326", S.UTM, always_xy=True).transform(g["lon"], g["lat"])
            sx, sy = tr * (rj + 0.5, ri + 0.5)
            near = np.hypot(gx - sx, gy - sy) < NEAR_M
            goes_n = fire_px.reshape(len(t), -1).sum(axis=1)
            seen = goes_h[(fire_px & near[None]).reshape(len(t), -1).any(axis=1)]
            first = float(seen.min()) if len(seen) else np.nan
            goes_from = float(goes_h.min())
        # the maps' sources
        srcs = []
        for name in ("perims-qc.csv",):
            q = S.fire_dir(fire) / name
            if q.exists():
                x = pd.read_csv(q)
                x = x[x.kept.astype(str) == "True"] if "kept" in x else x
                srcs = x[[c for c in ("source", "method", "area_ha", "hours") if c in x]].to_dict("records")
        if not srcs and (S.fire_dir(fire) / "perims.parquet").exists():
            x = pd.read_parquet(S.fire_dir(fire) / "perims.parquet")
            srcs = x[[c for c in ("source", "method", "area_ha", "hours") if c in x]].to_dict("records")
        np.savez_compressed(dest, cls=cls, scars=scars, lines=lines, reported=np.array([ri, rj]), goes_h=goes_h, goes_n=goes_n, first_goes_h=first, goes_from_h=goes_from,
                            sources=json.dumps(srcs, default=str), start=str(start), utm=S.UTM)
        print(f"evidence {fire}: scars {scars.mean():.1%} of the window, lines {int(lines.sum())} cells, GOES first {first:+.1f} h, {len(srcs)} maps", flush=True)


def _inputs(fire: str, where: str):
    from .windy import WEST

    return np.load((WEST if where == "west" else ENGINE) / "inputs" / f"{fire}.npz"), (WEST if where == "west" else ENGINE) / "inputs" / f"{fire}.road.npy"


def _groups(codes: np.ndarray) -> np.ndarray:
    base = np.where(codes >= 1000, codes - 1000, codes)
    out = np.zeros(codes.shape, np.uint8)  # 0 non-burnable
    for k, (_, lo, hi) in enumerate(FUEL_GROUPS, 1):
        out[(base >= lo) & (base <= hi)] = k
    return out


def _angle(a: tuple[float, float], b: tuple[float, float]) -> float:
    d = np.degrees(np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]))
    return float(abs((d + 180) % 360 - 180))


def numbers(fire: str, row: pd.Series) -> dict:
    """The check's numbers for one fire."""
    from scipy.ndimage import binary_dilation, binary_erosion

    z, road_path = _inputs(fire, row.set)
    e = np.load(OUT / f"{fire}-evidence.npz")
    ny, nx = z["codes"].shape
    cell = float(z["cell"])
    hours = z["map_hours"].astype(float)
    maps = [np.unpackbits(c, count=ny * nx).reshape(ny, nx).astype(bool) for c in z["map_cells"]]
    T = {k: np.load(OUT / f"{fire}-{k[0]}-hold{k[1]}.npy") for k in RUNS}
    last, h_last = maps[-1], hours[-1]
    cls, scars = e["cls"], e["scars"]
    burnable = z["codes"] > 0
    areas = [m.sum() * cell ** 2 / 1e4 for m in maps]
    out = {"fire": fire, "group": row.group, "set": row.set, "place": row.place, "wind_overlap": row.wind_overlap, "rothermel_overlap": row.rothermel_overlap,
           "wind_area": row.wind_area, "rothermel_area": row.rothermel_area, "maps": len(maps), "map_hours": " ".join(f"{h:.0f}" for h in hours),
           "map_ha": " ".join(f"{a:.0f}" for a in areas)}
    src = json.loads(str(e["sources"]))
    out["sources"] = ", ".join(sorted({f"{s.get('source', '?')}/{s.get('method', '?')}" for s in src})) or "?"
    out["first_map_share"] = round(areas[0] / areas[-1], 2) if areas[-1] else np.nan
    out["shrinks"] = int(any(areas[k + 1] < 0.9 * areas[k] for k in range(len(areas) - 1)))
    out["goes_first_h"] = round(float(e["first_goes_h"]), 1) if np.isfinite(float(e["first_goes_h"])) else np.nan
    out["goes_from_h"] = round(float(e["goes_from_h"]), 1) if np.isfinite(float(e["goes_from_h"])) else np.nan
    i0, j0 = int(z["i0"]), int(z["j0"])
    ri, rj = (int(x) for x in e["reported"])
    out["start_moved_km"] = round(np.hypot(i0 - ri, j0 - rj) * cell / 1000, 2)
    ii, jj = np.nonzero(maps[0])
    out["first_map_from_start_km"] = round(float(np.min(np.hypot(ii - i0, jj - j0))) * cell / 1000, 2) if len(ii) else np.nan
    # the real burn's ground
    nb = last.sum()
    out["real_nonburnable"] = round(float(((cls >= 1) & (cls <= 5) & last).sum() / nb), 3)
    out["real_crops"] = round(float(((cls == CROPS) & last).sum() / nb), 3)
    out["real_unburnable_all"] = round(float((~burnable & last).sum() / nb), 3)
    out["real_in_scars"] = round(float((scars & last).sum() / nb), 3)
    out["window_in_scars"] = round(float(scars.mean()), 3)
    # each run at the last map's hour
    for (law, hold), t in T.items():
        b = t <= h_last
        tag = f"{law}{'' if hold == 'on' else '_holdoff'}"
        extra = b & ~last
        out[f"{tag}_ha"] = round(float(b.sum() * cell ** 2 / 1e4))
        if hold == "on":
            out[f"{tag}_extra_in_scars"] = round(float((extra & scars).sum() / max(extra.sum(), 1)), 3)
            out[f"{tag}_reach_of_real"] = round(float((b & last).sum() / nb), 3)
    # stalls: per fuel group, the share of the real burn in it that each law reached
    g = _groups(z["codes"])
    stalls = []
    for k, (name, _, _) in enumerate(FUEL_GROUPS, 1):
        in_g = last & (g == k)
        if in_g.sum() >= 0.2 * nb:
            reach = {law: float(((T[(law, "on")] <= h_last) & in_g).sum() / in_g.sum()) for law in ("wind", "rothermel")}
            stalls.append(f"{name} {in_g.sum() / nb:.0%}: wind {reach['wind']:.0%}, roth {reach['rothermel']:.0%}")
    out["fuel_reach"] = "; ".join(stalls)
    # growth direction from the start to each burn's centroid
    def centroid(mask):
        y, x = np.nonzero(mask)
        return ((x.mean() - j0) * cell, (i0 - y.mean()) * cell) if len(x) else (0.0, 0.0)  # east, north in metres

    real_c = centroid(last)
    out["real_centroid_km"] = round(np.hypot(*real_c) / 1000, 2)
    for law in ("wind", "rothermel"):
        mc = centroid(T[(law, "on")] <= h_last)
        out[f"{law}_centroid_km"] = round(np.hypot(*mc) / 1000, 2)
        out[f"{law}_angle"] = round(_angle(real_c, mc)) if np.hypot(*real_c) > 500 and np.hypot(*mc) > 500 else np.nan
    # growth between the last two maps, real and with holding off
    if len(maps) >= 2:
        h0 = hours[-2]
        out["real_growth_last"] = round(areas[-1] / max(areas[-2], 1e-6), 2)
        toff = T[("wind", "off")]
        a0, a1 = (toff <= h0).sum(), (toff <= h_last).sum()
        out["holdoff_growth_last"] = round(float(a1 / max(a0, 1)), 2)
    # crew lines and roads along the real perimeter
    edge = last & ~binary_erosion(last)
    near = binary_dilation(e["lines"], iterations=2)
    out["edge_on_lines"] = round(float((edge & near).sum() / max(edge.sum(), 1)), 3)
    if road_path.exists():
        out["edge_on_roads"] = round(float((edge & (np.load(road_path) <= 60)).sum() / max(edge.sum(), 1)), 3)
    out["lines_in_window"] = int(e["lines"].sum())
    # the wind at the start, over the run
    wr = int(round(float(z["wcell"]) / cell))
    hs = np.arange(int(np.floor(float(z["offset_s"]) / 3600)), min(int(np.ceil(float(z["offset_s"]) / 3600 + h_last)) + 1, z["u"].shape[0]))
    u, v = z["u"][hs, i0 // wr, j0 // wr], z["v"][hs, i0 // wr, j0 // wr]
    out["wind_mean_ms"] = round(float(np.hypot(u, v).mean()), 1)
    out["wind_to_deg"] = round(float(np.degrees(np.arctan2(u.mean(), v.mean())) % 360))  # where it blows to, clockwise from north
    out["real_to_deg"] = round(float(np.degrees(np.arctan2(*real_c)) % 360))
    return out


def figure(fire: str, row: pd.Series, n: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    z, road_path = _inputs(fire, row.set)
    e = np.load(OUT / f"{fire}-evidence.npz")
    ny, nx = z["codes"].shape
    cell = float(z["cell"])
    hours = z["map_hours"].astype(float)
    maps = [np.unpackbits(c, count=ny * nx).reshape(ny, nx).astype(bool) for c in z["map_cells"]]
    T = {k: np.load(OUT / f"{fire}-{k[0]}-hold{k[1]}.npy") for k in RUNS}
    h_last = hours[-1]
    # the crop: the real burn and both laws' burns, with a margin
    any_b = maps[-1] | (T[("wind", "on")] <= h_last) | (T[("rothermel", "on")] <= h_last)
    ii, jj = np.nonzero(any_b)
    pad = max(20, int(0.15 * max(np.ptp(ii), np.ptp(jj))))
    r0, r1 = max(ii.min() - pad, 0), min(ii.max() + pad, ny)
    c0, c1 = max(jj.min() - pad, 0), min(jj.max() + pad, nx)
    sl = (slice(r0, r1), slice(c0, c1))
    ext = [c0 * cell / 1000, c1 * cell / 1000, (ny - r1) * cell / 1000, (ny - r0) * cell / 1000]  # km, north up

    # background: fuel groups, then LANDFIRE's non-burnable ground and green crops
    g = _groups(z["codes"]).astype(int)
    cls = e["cls"].astype(int)
    bg = g.copy()
    bg[(g == 0)] = 7  # other non-burnable
    bg[cls == 4] = 8  # water
    bg[(cls == 1)] = 9  # urban
    bg[(cls == CROPS)] = 10  # crops kept green
    colors = ["#ffffff", "#f3e9a6", "#dccf8a", "#b9b97a", "#8fb38a", "#5f8f63", "#a08a6a", "#d4d4d4", "#a9cbe6", "#9a9a9a", "#d7b8e8"]
    fig = plt.figure(figsize=(15, 9), dpi=90)
    ax = fig.add_axes([0.02, 0.05, 0.55, 0.88])
    ax.imshow(bg[sl], cmap=ListedColormap(colors), vmin=0, vmax=10, extent=ext, interpolation="nearest")
    X = np.linspace(ext[0], ext[1], c1 - c0)
    Y = np.linspace(ext[3], ext[2], r1 - r0)
    if e["scars"][sl].any():
        ax.contourf(X, Y, e["scars"][sl].astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
        ax.contour(X, Y, e["scars"][sl].astype(float), levels=[0.5], colors="#8b4513", linewidths=0.8, linestyles="dashed")
    if road_path.exists():
        rd = np.load(road_path)[sl] <= 15
        ax.contour(X, Y, rd.astype(float), levels=[0.5], colors="#555555", linewidths=0.4)
    if e["lines"][sl].any():
        ax.contour(X, Y, e["lines"][sl].astype(float), levels=[0.5], colors="#d4006a", linewidths=1.2)
    # the model at the last map's hour
    wb = (T[("wind", "on")] <= h_last)[sl]
    rb = (T[("rothermel", "on")] <= h_last)[sl]
    ob = (T[("wind", "off")] <= h_last)[sl]
    ax.contourf(X, Y, wb.astype(float), levels=[0.5, 1.5], colors=["#e4572e"], alpha=0.35)
    ax.contour(X, Y, wb.astype(float), levels=[0.5], colors="#e4572e", linewidths=1.2)
    ax.contour(X, Y, rb.astype(float), levels=[0.5], colors="#1f5fbf", linewidths=1.6)
    ax.contour(X, Y, ob.astype(float), levels=[0.5], colors="#e4572e", linewidths=0.8, linestyles="dotted")
    # the real maps, by hour; the last thick
    cm = plt.get_cmap("viridis")
    for k, (h, m) in enumerate(zip(hours, maps)):
        last = k == len(maps) - 1
        ax.contour(X, Y, m[sl].astype(float), levels=[0.5], colors=["black" if last else cm(k / max(len(maps) - 1, 1))], linewidths=2.2 if last else 1.2)
    i0, j0 = int(z["i0"]), int(z["j0"])
    ri, rj = (int(x) for x in e["reported"])
    ax.plot(j0 * cell / 1000, (ny - i0) * cell / 1000, marker="*", ms=18, mec="black", mfc="yellow")
    if (ri, rj) != (i0, j0):
        ax.plot(rj * cell / 1000, (ny - ri) * cell / 1000, marker="x", ms=12, mew=2.5, color="black")
    # mean wind over the run at the start, as an arrow from the start
    wr = int(round(float(z["wcell"]) / cell))
    hs = np.arange(int(np.floor(float(z["offset_s"]) / 3600)), min(int(np.ceil(float(z["offset_s"]) / 3600 + h_last)) + 1, z["u"].shape[0]))
    u, v = z["u"][hs, i0 // wr, j0 // wr].mean(), z["v"][hs, i0 // wr, j0 // wr].mean()
    span = 0.18 * (ext[1] - ext[0])
    sp = np.hypot(u, v)
    if sp > 0:
        ax.annotate("", xy=(j0 * cell / 1000 + span * u / sp, (ny - i0) * cell / 1000 + span * v / sp), xytext=(j0 * cell / 1000, (ny - i0) * cell / 1000),
                    arrowprops=dict(arrowstyle="-|>", color="#0b6", lw=2.5))
    ax.set_xlabel("km east")
    ax.set_ylabel("km north")
    ax.set_title(f"{fire} ({row.group}, {row.place}): real maps at {n['map_hours']} h (last black); fill/red = wind law, blue = Rothermel, "
                 f"dotted = wind law holding off, all at {h_last:.0f} h", fontsize=9)
    # area against hours
    a2 = fig.add_axes([0.62, 0.56, 0.36, 0.37])
    hh = np.linspace(0, max(h_last, 1) * 1.02, 120)
    for (law, hold), color, ls in ((("wind", "on"), "#e4572e", "-"), (("rothermel", "on"), "#1f5fbf", "-"), (("wind", "off"), "#e4572e", ":")):
        t = T[(law, hold)]
        fin = np.sort(t[t < NEVER / 2].ravel())
        a2.plot(hh, np.searchsorted(fin, hh) * cell ** 2 / 1e4, color=color, ls=ls, label=f"{law} hold {hold}")
    a2.plot(hours, [m.sum() * cell ** 2 / 1e4 for m in maps], "ko-", label="real maps")
    if len(e["goes_h"]):
        gh, gn = e["goes_h"], e["goes_n"]
        k = (gh >= -6) & (gh <= h_last * 1.02)
        a3 = a2.twinx()
        a3.step(gh[k], gn[k], where="post", color="#999999", lw=0.8)
        a3.set_ylabel("GOES pixels", color="#777777")
    a2.set_yscale("symlog", linthresh=10)
    a2.set_xlabel("hours after the recorded start")
    a2.set_ylabel("ha")
    a2.legend(fontsize=8, loc="upper left")
    # the numbers
    keys = ["sources", "map_ha", "first_map_share", "shrinks", "goes_first_h", "goes_from_h", "start_moved_km", "first_map_from_start_km", "real_nonburnable", "real_crops",
            "real_unburnable_all", "real_in_scars", "window_in_scars", "wind_extra_in_scars", "rothermel_extra_in_scars", "wind_reach_of_real",
            "rothermel_reach_of_real", "fuel_reach", "real_centroid_km", "wind_centroid_km", "rothermel_centroid_km", "wind_angle", "rothermel_angle",
            "real_to_deg", "wind_to_deg", "wind_mean_ms", "real_growth_last", "holdoff_growth_last", "edge_on_lines", "edge_on_roads", "lines_in_window",
            "wind_overlap", "rothermel_overlap", "wind_area", "rothermel_area", "wind_ha", "rothermel_ha", "wind_holdoff_ha"]
    text = "\n".join(f"{k}: {n.get(k, '')}" for k in keys)
    fig.text(0.62, 0.02, text, fontsize=7.5, family="monospace", va="bottom")
    fig.savefig(OUT / f"{fire}.png")
    plt.close(fig)


def figures(only: list[str] | None = None) -> None:
    p = picked()
    rows = []
    for fire, row in p.iterrows():
        if only and fire not in only:
            continue
        n = numbers(fire, row)
        rows.append(n)
        figure(fire, row, n)
        print(f"figure {fire}", flush=True)
    if not only:
        pd.DataFrame(rows).to_csv(OUT / "numbers.csv", index=False)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "pick":
        pick()
    elif a[0] == "runs":
        runs()
    elif a[0] == "evidence":
        evidence()
    elif a[0] == "figures":
        figures(a[1:] or None)
