"""The wind gate: a check that more wind doesn't give a smaller fire (docs/experiments.md, "Thin fuel breaks").

    FLAMELENGTH_FIT=<fit> python -m flamelength.sanity wind <law>-<train> [gaps=on|off] [GAP=<x>] [moves=<n>] [back=1 ...] [fire ...]
    FLAMELENGTH_FIT=<fit> python -m flamelength.sanity width <law>-<train> [hours=1] [shape=1 flank=1 back=0 ...]

Every windy fit fire (HRRR's 90th-percentile wind at least 12 m/s in the first 12 hours, the register's reading) runs under the
setting its fit chose without its windstorm, or for a fire the fit trained on the setting a new fire would use, with holding off,
8 members on the same seeds, for 24 hours. The wind is scaled by 0.8, 1, 1.25 and 1.5, at the reported start and at 4 starts moved
1.5 to 4 km, drawn once with a fixed seed. A comparison shrinks when more wind gives at least 2 % less burned area, of at least 5
ha, at hour 3, 6, 12 or 24. Each shrink is put down to the first of these that explains it: the burn reaching the window's
edge, then whichever layer of non-fuel, turned to grass on top of the ones before it, makes the shrink go away. The layers go in
this order: open water and LANDFIRE's no-data (sea, lakes, reservoirs, and the ocean past LANDFIRE's coast), rock and bare ground,
crops kept green (vineyards, unflagged orchards, rice, alfalfa, vegetables), dry fields (cells the Cropland Data Layer calls grass,
shrub, pasture, fallow, grain or hay), then towns and anything else. A rerun that still shrinks but only at the window's edge
counts as the edge, since a fire let loose over the sea can run off the window (Thomas does). What each kind counts as is
set in COUNTS. A stop at the sea or the window's edge is not a failure but an out-of-bounds signal. A stop at a town is a failure.
Dry fields burn, so a stop there fails like a town; crops kept green and rock don't carry flame, so a stop there is a signal like
the sea. moves=0 runs the reported starts only. Any other name=value overrides that number in the chosen setting, and goes in the
tag. Writes
fire-engine/<fit>/sanity-wind-<tag>.csv under the data root as it goes, with the starts done in sanity-wind-<tag>-starts.csv, so a killed run
picks up where it stopped.

`width` runs a fire on flat, uniform ground in a steady wind, under the setting a new fire would use with embers and holding off,
in GR2 grass, SH5 shrub, and TU5 under a canopy that can crown, from 4 to 28 m/s. A fire whose head stops grows by its flanks,
so its width shouldn't fall as the wind rises. The flank fix's first bar (docs/experiments.md) is that it never falls from one wind
to the next by more than 2 % or a cell, whichever is larger. Settings given as name=value override the chosen ones, to try the fix
on an older fit's setting. Writes fire-engine/<fit>/width-<pick>[-<overrides>].csv.
"""

from __future__ import annotations

import dataclasses
import json
import sys

import numpy as np
import pandas as pd

from .common import REGISTER
from .core import FireArrays, Loaded
from .fit import GAPS, OUT, POOL, SETTLED_SEED, complete, draw, groups
from .fuels import SCOTT_BURGAN
from .inputs import S, everything, load, point_at, tif

WINDY = 12.0
FACTORS = (0.8, 1.0, 1.25, 1.5)
HOURS = (3, 6, 12, 24)
MEMBERS = 8
SHRINK = 0.98
MOVES = 4
WATER, BARE, TOWN = (98,), (92, 99), (91,)  # LANDFIRE's open water; snow and bare ground; developed land
NAMED = set(SCOTT_BURGAN) | {91, 92, 93, 98, 99}  # anything else in FBFM40 is no data
DRY = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 37, 58, 59, 60, 205, 61, 152, 176}  # CDL grains, hay, clover, sod, fallow, shrub, pasture
GRASS = 102


def starts(f, moves: int = MOVES) -> list[tuple[str, int, int]]:
    """The reported start and `moves` moved ones, each on fuel with fuel all round it."""
    rng = np.random.default_rng(20261105)
    out = [("reported", f.i0, f.j0)]
    lo, hi = int(1500 / f.cell), int(4000 / f.cell)
    while len(out) < 1 + moves:
        r, a = rng.uniform(lo, hi), rng.uniform(0, 2 * np.pi)
        i, j = int(f.i0 + r * np.sin(a)), int(f.j0 + r * np.cos(a))
        if 3 <= i < f.codes.shape[0] - 3 and 3 <= j < f.codes.shape[1] - 3 and (f.codes[i - 3:i + 4, j - 3:j + 4] > 0).all():
            out.append((f"moved {r * f.cell / 1000:.1f} km", i, j))
    return out


def areas(f, setting: dict, gaps: bool, i: int, j: int) -> dict[float, list[tuple[float, bool]]]:
    """Burned hectares at each hour and wind factor, and whether the burn has reached the window's edge by then."""
    f = dataclasses.replace(f, i0=i, j0=j)
    out = {}
    with Loaded(f, gaps=gaps) as g:
        for w in FACTORS:
            s = {**setting, "wind": setting["wind"] * w, "hold_rate": 0.0}
            T = np.median(g.run([{**s, "seed": s["seed"] + m} for m in range(MEMBERS)], hours=float(max(HOURS)))["T"], axis=0)
            out[w] = []
            for h in HOURS:
                b = T <= h
                out[w].append((float(b.sum() * f.cell ** 2 / 1e4), bool(b[[0, -1], :].any() or b[:, [0, -1]].any())))
    return out


def failures(a: dict[float, list[tuple[float, bool]]]) -> list[tuple[float, float, int, float, float, bool]]:
    bad = []
    for lo, hi in zip(FACTORS, FACTORS[1:]):
        for h, (x, ex), (y, ey) in zip(HOURS, a[lo], a[hi]):
            if x >= 5 and y < SHRINK * x:
                bad.append((lo, hi, h, x, y, ex or ey))
    return bad


EDGE = "out of bounds: window edge"
SEA = "out of bounds: sea, lake or off the map"
ROCK = "out of bounds: rock or bare ground"
GREEN = "out of bounds: crops kept green"
DRIED = "stopped by dry fields"
TOWNS = "stopped by town or other non-fuel"
OPEN = "in the open"
COUNTS = {EDGE: "signal", SEA: "signal", ROCK: "signal", GREEN: "signal", DRIED: "failure", TOWNS: "failure", OPEN: "failure"}
COLUMNS = ["fire", "start", "from", "to", "hour", "ha_from", "ha_to", "stop", "counts"]


def layers(fire: str, codes: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Each kind of stop with the non-fuel to turn to grass to test it, every layer on top of the ones before."""
    point_at(fire)
    fuel = tif(fire, "FBFM40")
    cdl = tif(fire, "CDL") if (S.fire_dir(fire) / "fuels" / "CDL.tif").exists() else np.zeros_like(fuel)
    zero = codes == 0
    off = zero & (np.isin(fuel, WATER) | ~np.isin(fuel, list(NAMED)))
    rock = zero & np.isin(fuel, BARE)
    field = zero & ~off & ~rock & ~np.isin(fuel, TOWN)
    dry = field & np.isin(cdl, list(DRY))
    out, cum = [], np.zeros_like(zero)
    for kind, m in ((SEA, off), (ROCK, rock), (GREEN, field & ~dry), (DRIED, dry), (TOWNS, zero)):
        if (m & ~cum).any():
            cum = cum | m
            out.append((kind, cum.copy()))
    return out


def wind(pick: str, gaps: bool, gap: float | None, fires: list[str], moves: int = MOVES, over: dict | None = None) -> None:
    over = over or {}
    picks = json.loads((OUT / "chosen.json").read_text())[pick]
    grp = groups(sorted(pd.read_csv(POOL, usecols=["fire"]).fire.unique()))
    reg = pd.read_parquet(REGISTER).drop_duplicates("fire").set_index("fire").p90_peak
    fires = fires or [f for f in everything() if reg.get(f, 0) >= WINDY]
    tag = f"{pick}{'' if gaps else '-nogaps'}{'' if gap is None else f'-GAP{gap:g}'}{'' if moves == MOVES else f'-moves{moves}'}" + "".join(f"-{k}{v:g}" for k, v in over.items())
    path, done_path = OUT / f"sanity-wind-{tag}.csv", OUT / f"sanity-wind-{tag}-starts.csv"
    if path.exists() and (list((d := pd.read_csv(path)).columns) != COLUMNS or not set(d.stop) <= set(COUNTS)):
        raise SystemExit(f"{path} is from an older version of this check; move it aside to rerun.")
    done = set(map(tuple, pd.read_csv(done_path)[["fire", "start"]].values)) if done_path.exists() else set()
    if not done:
        pd.DataFrame(columns=COLUMNS).to_csv(path, index=False)
        pd.DataFrame(columns=["fire", "start", "i", "j", "shrink"]).to_csv(done_path, index=False)
    for fire in fires:
        p, k = picks.get(grp.get(fire, "None"), picks["None"])  # a fire the fit didn't train on, such as one fit6's check dropped, uses a new fire's setting
        setting = complete(p, draw(p, k + 1)[k], seed=float(SETTLED_SEED + k))
        if gap is not None:
            setting["GAP"] = gap
        assert set(over) <= set(setting), f"not a setting: {set(over) - set(setting)}"
        setting.update(over)
        f, _ = load(fire)
        fills = [(kind, dataclasses.replace(f, codes=np.where(m, GRASS, f.codes))) for kind, m in layers(fire, f.codes)]
        for name, i, j in starts(f, moves):
            if (fire, name) in done:
                continue
            bad = failures(areas(f, setting, gaps, i, j))
            why = {(lo, hi, h): EDGE for lo, hi, h, *_, e in bad if e}
            for kind, g in fills:
                left = [(lo, hi, h) for lo, hi, h, *_ in bad if (lo, hi, h) not in why]
                if not left:
                    break
                still = {(lo, hi, h): e for lo, hi, h, *_, e in failures(areas(g, setting, gaps, i, j))}
                for c in left:
                    if c not in still:
                        why[c] = kind
                    elif still[c]:
                        why[c] = EDGE
            rows = [{"fire": fire, "start": name, "from": lo, "to": hi, "hour": h, "ha_from": round(x), "ha_to": round(y),
                     "stop": (stop := why.get((lo, hi, h), OPEN)), "counts": COUNTS[stop]} for lo, hi, h, x, y, _ in bad]
            pd.DataFrame(rows, columns=COLUMNS).to_csv(path, mode="a", header=False, index=False)
            pd.DataFrame([{"fire": fire, "start": name, "i": i, "j": j, "shrink": len(bad)}]).to_csv(done_path, mode="a", header=False, index=False)
            print(fire, name, f"{len(bad)} of {len(HOURS) * (len(FACTORS) - 1)} comparisons shrink: {sum(r['counts'] == 'failure' for r in rows)} failures; "
                  + ", ".join(f"{n} {x}" for x in COUNTS if (n := sum(r['stop'] == x for r in rows))), flush=True)
    d, n = pd.read_csv(path), len(pd.read_csv(done_path)) * len(HOURS) * (len(FACTORS) - 1)
    d["counts"] = d.stop.map(COUNTS)  # as the rule stands now, whenever the row was written
    print(f"{len(d)} of {n} comparisons shrink with more wind, on {d.fire.nunique()} of {len(fires)} fires.")
    print(f"Failures: {int((d.counts == 'failure').sum())}")
    for x, c in COUNTS.items():
        print(f"  {x} ({c}): {int((d.stop == x).sum())}")
    if (d.counts == "failure").any():
        print(d[d.counts == "failure"].groupby(["fire", "stop"]).size().unstack(fill_value=0).to_string())


WIDTH_WINDS = (4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28)
WIDTH_FUELS = ((102, "GR2 grass", False), (145, "SH5 shrub", False), (165, "TU5 with crown fire", True))


def flat_ground(code: int, speed: float, canopy: bool, ny: int = 1000, nx: int = 1600, hours: int = 30) -> FireArrays:
    """A uniform fire on flat ground in a steady west wind, dry: 4 % dead fine moisture. Under a canopy the crown starts at 2 m."""
    z = np.zeros((ny, nx), np.float32)
    wy, wx = ny * 30 // 300 + 1, nx * 30 // 300 + 1
    w = np.ones((hours, wy, wx), np.float32)
    c = (lambda x: np.full((ny, nx), x, np.float32)) if canopy else (lambda x: z)
    return FireArrays(codes=np.full((ny, nx), code, np.int32), sx=z, sy=z, waf=np.full((ny, nx), 0.15 if canopy else 0.4, np.float32),
                      cbh=c(2.0), cbd=c(0.15), ch=c(15.0), u=w * speed, v=w * 0, m1=w * 0.04, m10=w * 0.05, m100=w * 0.07, t2=w * 25,
                      i0=ny // 2, j0=80, offset_s=0.0)


def width(pick: str, hours: float, over: dict) -> bool:
    p, k = json.loads((OUT / "chosen.json").read_text())[pick]["None"]
    setting = {**complete(p, draw(p, k + 1)[k], seed=float(SETTLED_SEED + k)), "ember_rate": 0.0, "hold_rate": 0.0, **over}
    rows = []
    for code, name, canopy in WIDTH_FUELS:
        for speed in WIDTH_WINDS:
            f = flat_ground(code, speed, canopy)
            with Loaded(f) as g:
                T = g.run([setting], hours=hours)["T"][0]
            b = T <= hours
            cols, lines = np.nonzero(b.any(axis=0))[0], np.nonzero(b.any(axis=1))[0]
            rows.append({"fuel": name, "wind": speed, "width_km": (lines.max() - lines.min() + 1) * f.cell / 1000 if len(lines) else 0.0,
                         "ha": float(b.sum() * f.cell ** 2 / 1e4), "head_ms": (cols.max() - f.j0) * f.cell / 3600 / hours if len(cols) else 0.0,
                         "edge": bool(b[[0, -1], :].any() or b[:, [0, -1]].any())})
    d = pd.DataFrame(rows)
    d["falls"] = d.groupby("fuel").width_km.diff() < -np.maximum(0.02 * d.groupby("fuel").width_km.shift(), 0.0301)
    tag = "".join(f"-{k}{v:g}" for k, v in over.items())
    d.round(3).to_csv(OUT / f"width-{pick}{tag}.csv", index=False)
    print(f"{OUT.name} {pick}{tag}, {hours:g} h: width in km (head m/s), * where it falls")
    t = d.assign(cell=lambda x: x.width_km.map("{:.2f}".format) + " (" + x.head_ms.map("{:.1f}".format) + ")" + np.where(x.falls, " *", "")
                 + np.where(x.edge, " EDGE", "")).pivot(index="wind", columns="fuel", values="cell")
    print(t[[n for _, n, _ in WIDTH_FUELS]].to_string())
    print("Bar 1:", "passes" if not d.falls.any() else f"fails at {int(d.falls.sum())} steps")
    return not d.falls.any()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "width":
        o = dict(x.split("=", 1) for x in a[2:])
        width(a[1], float(o.pop("hours", 1.0)), {k: float(v) for k, v in o.items()})
        raise SystemExit
    assert a[0] == "wind", __doc__
    opts = dict(x.split("=", 1) for x in a[2:] if "=" in x)
    names = [x for x in a[2:] if "=" not in x]
    wind(a[1], opts.get("gaps", "on" if GAPS else "off") == "on", float(opts["GAP"]) if "GAP" in opts else None, names,
         int(opts.get("moves", MOVES)), {k: float(v) for k, v in opts.items() if k not in ("gaps", "GAP", "moves")})
