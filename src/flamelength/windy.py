"""The conditioning experiment's fires (step 4): the windy set it's scored on, the fires it trains on, and folds that leave storms and places out together.

    python -m flamelength.windy list               the windy set and its folds
    python -m flamelength.windy build [lanes]      the western windy fires' roads and inputs, resuming
    python -m flamelength.windy build [lanes] calm the calmer western fires' too, for fit6

The windy set is every fire whose HRRR 90th-percentile wind in its first 12 hours reaches 12 m/s (the register's p90_peak): the
California fit fires that do, and the western candidates that passed the GOES check with fuels, crops and HRRR. Training uses the
windy set and California's calmer fit fires too, so a slope with wind has calm fires to pull against. A fold is a place: Southern,
central or northern California by the register's regions, or a group of western states. Leaving a fold out also leaves out every
fire within STORM_DAYS and STORM_KM of one of its fires, west.py's rule for fires that could share a storm, so no storm is on both
sides. Sealed fires never enter: the fit set's list and the western candidates both drop them, and they're dropped again here.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .common import ENGINE, module
from .fetch import sealed_fires

WINDY = 12.0  # m/s, the register's p90_peak
STORM_DAYS, STORM_KM = 3.0, 800.0  # west.py's
WEST = ENGINE / "west"
PLACES = {"OR": "northwest", "WA": "northwest", "MT": "north rockies", "ID": "north rockies", "WY": "north rockies", "CO": "south rockies",
          "UT": "south rockies", "AZ": "southwest", "NM": "southwest", "NV": "great basin"}
CA_PLACES = {"socal": "southern california", "central": "central california", "north": "northern california"}


def _ca() -> pd.DataFrame:
    from .inputs import everything
    from .register import region

    fires = [f for f in everything() if f not in sealed_fires()]
    r = pd.read_parquet(ENGINE / "register.parquet", columns=["fire", "t", "lat", "lon", "p90_peak"]).set_index("fire").reindex(fires)
    assert r.p90_peak.notna().all(), "a fit fire has no p90_peak"
    return r.assign(set="ca", place=[CA_PLACES[x] for x in region(r.lat, r.lon)]).reset_index()


def _west(calm: bool = False) -> pd.DataFrame:
    """The western candidates that passed the GOES check with fuels, crops and HRRR: the windy ones, or with `calm` all of them."""
    r = pd.read_parquet(WEST / "register.parquet", columns=["fire", "t", "lat", "lon", "p90_peak", "status", "state"])
    r = r[(r.status == "candidate") & (calm | (r.p90_peak >= WINDY)) & ~r.fire.isin(sealed_fires())]
    ok = []
    for f in r.fire:
        q, i = WEST / "fires" / f / "qualify.json", WEST / "fires" / f / "inputs.json"
        qa = json.loads(q.read_text()).get("status") == "ok" if q.exists() else False
        ia = json.loads(i.read_text()) if i.exists() else {}
        ok.append(qa and all(ia.get(k) == "ok" for k in ("fuels", "crops", "hrrr")))
    r = r[ok]
    return r.assign(set="west", place=r.state.map(PLACES)).drop(columns=["status", "state"])


def table(calm: bool = False) -> pd.DataFrame:
    """Every fire the conditioning experiment runs: the fit set and the western windy fires, each with its place, whether it's windy, and its fold. With
    `calm`, the calmer western fires too, as fit6 trains on."""
    d = pd.concat([_ca(), _west(calm)], ignore_index=True)
    d["t"] = pd.to_datetime(d.t, utc=True).dt.tz_localize(None)
    d["windy"] = d.p90_peak >= WINDY
    assert d.place.notna().all() and d.fire.is_unique
    assert not set(d.fire) & sealed_fires()
    return d.set_index("fire")


def linked(d: pd.DataFrame) -> np.ndarray:
    """Pairs of fires that could share a storm: within STORM_DAYS and STORM_KM."""
    t = d.t.to_numpy().astype("datetime64[s]").astype(float) / 86400
    lat, lon = np.deg2rad(d.lat.to_numpy()), np.deg2rad(d.lon.to_numpy())
    dlat, dlon = lat[:, None] - lat[None, :], lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    km = 2 * 6371 * np.arcsin(np.sqrt(a))
    return (np.abs(t[:, None] - t[None, :]) <= STORM_DAYS) & (km <= STORM_KM)


def storms(d: pd.DataFrame) -> pd.Series:
    """Each fire's storm, for intervals: fires sharing fit5's windstorm group, the western register's storm, or a link are joined."""
    from .fit import groups

    ca = groups(sorted(d.index[d.set == "ca"]))
    west = pd.read_parquet(WEST / "register.parquet", columns=["fire", "storm"]).set_index("fire").storm
    label = {f: f"ca:{ca[f]}" if r.set == "ca" else f"west:{west[f]}" for f, r in d.iterrows()}
    parent = list(range(len(d)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first: dict[str, int] = {}
    for k, f in enumerate(d.index):
        j = first.setdefault(label[f], k)
        parent[find(k)] = find(j)
    for a, b in zip(*np.nonzero(np.triu(linked(d), 1))):
        parent[find(a)] = find(b)
    return pd.Series([find(k) for k in range(len(d))], index=d.index, name="storm")


def training(d: pd.DataFrame) -> dict[str, list[str]]:
    """For each fold, the fires it may train on: outside its place, and sharing no storm with any of its fires."""
    link = linked(d)
    out = {}
    for place in sorted(d.place.unique()):
        inside = (d.place == place).to_numpy()
        near = link[inside].any(axis=0)
        out[place] = d.index[~inside & ~near].tolist()
    return out


def show() -> None:
    d = table()
    print(f"{len(d)} fires: {int((d.set == 'ca').sum())} California fit fires, {int((d.set == 'west').sum())} western; windy {int(d.windy.sum())}")
    tr = training(d)
    rows = []
    for place, g in d.groupby("place"):
        rows.append({"place": place, "fires": len(g), "windy": int(g.windy.sum()), "trains on": len(tr[place]),
                     "dropped as storm-linked": len(d) - len(g) - len(tr[place])})
    print(pd.DataFrame(rows).to_string(index=False))


def build_one(fire: str) -> tuple[str, int]:
    """One western fire's OpenStreetMap roads, its inputs and its road distance, each skipped if it's there already."""
    env = {**os.environ, "FLAMELENGTH_SET": "west"}
    steps = []
    if not (WEST / "fires" / fire / "roads.parquet").exists():
        steps.append([*module("fetch"), "one", "roads", fire])
    if not (WEST / "inputs" / f"{fire}.npz").exists():
        steps.append([*module("inputs"), "one", fire])
    if not (WEST / "inputs" / f"{fire}.road.npy").exists():
        steps.append([*module("inputs"), "road", fire])
    if not (WEST / "inputs" / f"{fire}.dry.npz").exists():
        steps.append([*module("inputs"), "dry", fire])
    (ENGINE / "logs").mkdir(exist_ok=True)
    with open(ENGINE / "logs" / f"windy-build-{fire}.log", "a") as log:
        for s in steps:
            code = subprocess.run(s, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
            if code:
                return fire, code
    return fire, 0


def build(lanes: int = 2, calm: bool = False) -> None:
    d = table(calm)
    todo = d.index[d.set == "west"].tolist()
    with ThreadPoolExecutor(lanes) as ex:
        for k, (fire, code) in enumerate(ex.map(build_one, todo), 1):
            print(f"{k}/{len(todo)} {fire}{'' if code == 0 else f' FAILED (exit {code})'}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "list":
        show()
    elif a[0] == "build":
        build(int(a[1]) if len(a) > 1 else 2, calm="calm" in a[2:])
