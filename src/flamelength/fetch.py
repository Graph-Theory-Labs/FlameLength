"""Fetch a register fire's maps, satellite detections and inputs, with the study's own functions.

    python -m flamelength.fetch qualify <lanes> [socal]    maps, GOES and the GOES check, per fire
    python -m flamelength.fetch inputs <lanes>             fuels, crops, HRRR, buildings, inspections
    python -m flamelength.fetch town <lanes>               both, for town-only fires (town.py first)
    python -m flamelength.fetch roads                      OpenStreetMap roads, one fire at a time
    python -m flamelength.fetch summary                    counts only, safe before sealing

Each fire runs in its own process (it points the study's module at its folder), and its log goes to
fire-engine/logs/ under the data root. Those logs hold map times and sizes, so a sealed fire's are never read before the exam; everything
printed here is a count.

A fire's start is its reported time unless GOES saw it first: the study's rule, kept here. A report no later than 15
minutes after the first detection within 6 km stands, otherwise the detection is the start.

For the fit set, `inputs` and `town` also fetch Microsoft's building outlines and CAL FIRE's damage inspections, which only the
town experiment reads. Neither comes with this package: read their owners' terms before using what comes down (study.py).
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .common import ENGINE, FIRES, REGISTER, SET, S, configure, module

LOGS = ENGINE / "logs"
PACIFIC = "America/Los_Angeles"
GOES_BEFORE_H = 3.0
START_NEAR_M = 6000.0
START_GRACE_H = 0.25
ORIGIN_FAR_M = 5000.0  # the grid's margin is 6 km, and a fire must start inside it


def start_shift(detection_h: float | None, grace_h: float = START_GRACE_H, reach_h: float = GOES_BEFORE_H) -> float:
    """How far to move a reported start (hours, negative is earlier), given the first detection near the origin (hours
    after the report). A report no later than the grace after the detection stands."""
    if detection_h is None or not np.isfinite(detection_h) or detection_h < -reach_h:
        return 0.0
    return float(detection_h) if detection_h < -grace_h else 0.0


def local_start(t: pd.Timestamp) -> str:
    return t.tz_localize("UTC").tz_convert(PACIFIC).strftime("%Y-%m-%d %H:%M")


def text(x) -> str:
    """A register text field, empty where it's missing."""
    return x if isinstance(x, str) else ""


def spec_of(r) -> dict:
    """The study's description of a fire, from its register row."""
    year = r.t.year
    perims = []
    if text(r.geomac_uid) and year <= 2019:
        perims.append(("geomac", year, r.geomac_uid))
    if 2018 <= year <= 2021 and r.feds_steps > 0:
        perims.append(("feds",))
    if year >= 2022 and text(r.oda_name):
        perims.append(("oda", year))
    name = (text(r.oda_name) or text(r.name)).replace("'", "_")  # the archive's query takes it as a LIKE pattern
    spec = {"name": name, "start": local_start(r.t), "lat": float(r.lat), "lon": float(r.lon), "perims": perims}
    moved = FIRES / r.fire / "start.json"
    if moved.exists():
        spec["start"] = json.loads(moved.read_text())["start"]
    if text(getattr(r, "dins_name", None)):
        spec["dins"] = (r.dins_name, r.dins_day)
    if text(getattr(r, "fips", None)):
        spec["fips"] = r.fips
    return spec


def row_of(fire: str):
    reg = pd.read_parquet(REGISTER)
    return next(reg[reg.fire == fire].itertuples())


def first_near_origin(fire: str, spec: dict) -> float | None:
    """Hours after the report of GOES's first detection within START_NEAR_M of the origin."""
    from pyproj import Transformer

    g = S.goes_first(fire)
    if g is None:
        return None
    x0, y0 = Transformer.from_crs("EPSG:4326", S.UTM, always_xy=True).transform(spec["lon"], spec["lat"])
    near = np.hypot(g[0] - x0, g[1] - y0) <= START_NEAR_M
    return float(g[2][near].min()) if near.any() else None


def qualify_one(fire: str) -> dict:
    """Maps, GOES and the GOES check for one fire. Writes qualify.json, with counts only."""
    import shapely
    from pyproj import Transformer

    from .goes import arrival

    r = row_of(fire)
    spec = spec_of(r)
    configure(fire, spec)
    d = FIRES / fire
    d.mkdir(parents=True, exist_ok=True)
    out = {"fire": fire, "status": "ok", "maps": 0, "moved_h": 0.0, "goes": False, "origin_km": None}
    try:
        S.perims(fire)
        if not (d / "goes.npz").exists():
            try:
                arrival(fire, before=GOES_BEFORE_H)
            except (ValueError, KeyError, OSError) as e:
                print("no GOES:", repr(e)[:200], flush=True)
        out["goes"] = (d / "goes.npz").exists()
        shift = start_shift(first_near_origin(fire, spec)) if out["goes"] else 0.0
        if shift:
            start = pd.Timestamp(spec["start"]) + pd.Timedelta(hours=shift)
            spec["start"] = start.strftime("%Y-%m-%d %H:%M")
            (d / "start.json").write_text(json.dumps({"start": spec["start"], "report_moved_h": shift}))
            (d / "perims.parquet").unlink(missing_ok=True)
            configure(fire, spec)
            S.perims(fire)
            out["moved_h"] = round(shift, 2)
        try:
            S.perims_qc(fire)
        except KeyError:  # the study's check finds no map to keep
            print("no map passed the check", flush=True)
            out["status"] = "thin-after-check"
            (d / "qualify.json").write_text(json.dumps(out))
            return out
        p = pd.read_parquet(d / "perims.parquet")
        p = p[(p.hours >= 0) & (p.hours <= S.MAX_HOURS) & (p.area_ha > 0)]
        out["maps"] = int(len(p))
        if len(p):
            x0, y0 = Transformer.from_crs("EPSG:4326", S.UTM, always_xy=True).transform(spec["lon"], spec["lat"])
            far = float(shapely.distance(shapely.union_all(shapely.from_wkb(p.wkb)), shapely.Point(x0, y0)))
            out["origin_km"] = round(far / 1000, 1)
            if far > ORIGIN_FAR_M:
                out["status"] = "origin-far"
    except Exception as e:  # noqa: BLE001 - one fire's failure is a count, not a stop
        out["status"] = "failed"
        print("FAILED:", repr(e)[:400], flush=True)
    if out["status"] == "ok" and out["maps"] < 2:
        out["status"] = "thin-after-check"
    if out["status"] == "ok" and not out["goes"]:
        out["status"] = "no-goes"  # nothing checked its map times
    (d / "qualify.json").write_text(json.dumps(out))
    return out


def inputs_one(fire: str) -> dict:
    """Fuels, crops, hourly HRRR, building outlines and damage inspections for one fire."""
    spec = spec_of(row_of(fire))
    configure(fire, spec)
    out = {"fire": fire}
    town = () if SET else (("buildings", S.buildings), ("dins", S.dins))  # a set apart is for the wildland fit
    for name, fn in (("fuels", S.fuels), ("crops", S.crops), ("hrrr", S.hrrr), *town):
        try:
            fn(fire)
            out[name] = "ok"
        except Exception as e:  # noqa: BLE001
            out[name] = "failed"
            print("FAILED", name, repr(e)[:400], flush=True)
    (FIRES / fire / "inputs.json").write_text(json.dumps(out))
    return out


def roads_one(fire: str) -> str:
    """A window with no road in it gets an empty table: the study's roads() writes one and then fails summing up its roads by kind."""
    configure(fire, spec_of(row_of(fire)))
    try:
        S.roads(fire)
    except KeyError:
        path = S.fire_dir(fire) / "roads.parquet"
        if not path.exists() or len(pd.read_parquet(path)):
            raise
        pd.DataFrame({"wkb": pd.Series(dtype=object), "highway": pd.Series(dtype=str), "width": pd.Series(dtype=float)}).to_parquet(path)
        return "ok, no roads"
    return "ok"


def spawn(step: str, fire: str) -> tuple[str, int]:
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / f"{step}-{fire}.log", "a") as log:
        return fire, subprocess.run([*module("fetch"), "one", step, fire], stdout=log, stderr=subprocess.STDOUT).returncode


def many(step: str, fires: list[str], lanes: int) -> None:
    done = {"qualify": "qualify.json", "inputs": "inputs.json", "roads": "roads.parquet"}[step]
    fires = [f for f in fires if not (FIRES / f / done).exists()]
    with ThreadPoolExecutor(lanes) as ex:
        for k, (_fire, code) in enumerate(ex.map(lambda f: spawn(step, f), fires), 1):
            print(f"{step} {k}/{len(fires)} done{'' if code == 0 else f' (exit {code})'}", flush=True)


def sealed_fires() -> set[str]:
    """The fires still sealed: sealed.json's, less those the exam has opened (exam.py writes exam-opened.json, once)."""
    f, o = ENGINE / "sealed.json", ENGINE / "exam-opened.json"
    opened = set(json.loads(o.read_text())["fires"]) if o.exists() else set()
    return set(json.loads(f.read_text())["fires"]) - opened if f.exists() else set()


def candidates(socal_only: bool = False) -> list[str]:
    from .seal import town_storm

    reg = pd.read_parquet(REGISTER)
    keep = (reg.status == "candidate") & ~town_storm(reg) & ~reg.fire.isin(sealed_fires())
    if socal_only:
        keep &= reg.socal
    return reg[keep].sort_values("t").fire.tolist()


def qualified() -> pd.DataFrame:
    rows = [json.loads(f.read_text()) for f in FIRES.glob("*/qualify.json")]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["fire", "status", "maps", "moved_h", "goes", "origin_km"])


def summary() -> None:
    q = qualified()
    print("qualified so far:", len(q), q.status.value_counts().to_dict() if len(q) else {})
    if len(q):
        print("maps per fire:", q.maps.describe().round(1).to_dict())
        print("with GOES:", int(q.goes.sum()), " start moved:", int((q.moved_h != 0).sum()))


def fit_fires() -> list[str]:
    """Candidates that passed the GOES check and aren't sealed."""
    q = qualified()
    reg = pd.read_parquet(REGISTER)
    return sorted(set(q[q.status == "ok"].fire) & set(reg[reg.status == "candidate"].fire) - sealed_fires())


def town_only() -> list[str]:
    """Inspected fires outside the fit, too calm for the spread fit, whose losses were mapped within the first 48 hours."""
    t = pd.read_csv(ENGINE / "town.csv")
    t = t[(t.half_h <= S.MAX_HOURS) & t.status.isin(["calm", "thin"])]
    return sorted(set(t.fire) - sealed_fires())


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "one":
        print({"qualify": qualify_one, "inputs": inputs_one, "roads": roads_one}[a[1]](a[2]), flush=True)
    elif a[0] == "qualify":
        many("qualify", candidates(socal_only=a[2:] == ["socal"]), int(a[1]))
        summary()
    elif a[0] == "inputs":
        many("inputs", fit_fires(), int(a[1]))
    elif a[0] == "town":
        many("qualify", town_only(), int(a[1]))
        many("inputs", town_only(), int(a[1]))
    elif a[0] == "roads":
        many("roads", fit_fires() + town_only(), 1)
    elif a[0] == "summary":
        summary()
