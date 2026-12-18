"""Experimental: a fire's buildings as a graph, for the town model, cached under fire-engine/inputs/ in the data root.

    python -m flamelength.graph all [lanes]     every town fire with inputs
    python -m flamelength.graph one <fire>

A node is a building outline, or, as in the study, the inspection point of a lost building the outlines miss: their imagery postdates
the fire and those were never rebuilt. So that a missing outline can't give a building away, nodes carry no size of their own: a ghost
takes the fire's median for working out gaps, and the model sees only places and gaps. `lost` says what happened to each, for scoring
only: 1 lost, 0 inspected and survived, -1 not inspected. A sealed fire is refused.

The town model is an experiment: no packaged setting turns it on. Its buildings are Microsoft's outlines and its losses CAL FIRE's damage
inspections. Neither comes with this package: fetch.py fetches both for a fire (study.py's buildings and dins), under their owners' terms.
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .common import ENGINE, S, module
from .core import Town
from .fetch import LOGS
from .inputs import OUT, everything, point_at

NBR = 16  # as in engine.cu
REACH = 100.0  # metres
MATCH = 5.0  # metres: the study's limit for tying an inspection to an outline
MIN_DESTROYED = 5


def neighbours(x: np.ndarray, y: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each node's nearest NBR within REACH, as (n, NBR) indexes with -1 after the last, and the gaps between their walls."""
    pts = np.column_stack([x, y])
    dist, near = cKDTree(pts).query(pts, k=NBR + 1, distance_upper_bound=REACH)
    n = len(pts)
    nbr = np.full((n, NBR), -1, np.int32)
    gap = np.zeros((n, NBR), np.float32)
    for k in range(n):
        found = near[k][(near[k] != k) & (near[k] < n)][:NBR]
        d = dist[k][(near[k] != k) & (near[k] < n)][:NBR]
        nbr[k, : len(found)] = found
        gap[k, : len(found)] = np.maximum(d - radius[k] - radius[found], 0.0)
    return nbr, gap


def build(fire: str) -> Path:
    import shapely

    point_at(fire)
    fuel, tr = S.grid(fire)
    b = pd.read_parquet(S.fire_dir(fire) / "buildings.parquet")
    g = shapely.from_wkb(b.wkb)
    d = pd.read_parquet(S.fire_dir(fire) / "dins.parquet")
    (src, tgt), _ = shapely.STRtree(g).query_nearest(shapely.points(d.x, d.y), max_distance=MATCH, return_distance=True, all_matches=False)
    label = np.full(len(g), -1, np.int8)
    label[tgt[~d.burned.values[src]]] = 0
    label[tgt[d.burned.values[src]]] = 1  # a lost building on the same outline as a survivor counts as lost
    ghost = d[d.burned.values & ~np.isin(np.arange(len(d)), src)]
    x = np.concatenate([b.x.values, ghost.x.values])
    y = np.concatenate([b.y.values, ghost.y.values])
    area = np.concatenate([b.area.values, np.full(len(ghost), np.median(b.area.values))])
    lost = np.concatenate([label, np.ones(len(ghost), np.int8)])
    building = np.concatenate([np.arange(len(g)), -1 - np.arange(len(ghost))])

    rows = ((tr.f - y) // S.CELL).astype(np.int64)
    cols = ((x - tr.c) // S.CELL).astype(np.int64)
    inside = (rows >= 0) & (rows < fuel.shape[0]) & (cols >= 0) & (cols < fuel.shape[1])
    cell = rows[inside] * fuel.shape[1] + cols[inside]
    order = np.argsort(cell, kind="stable")
    keep = np.flatnonzero(inside)[order]
    x, y, area, lost, building, cell = x[keep], y[keep], area[keep], lost[keep], building[keep], cell[order]
    east, north = (x - tr.c).astype(np.float32), (y - (tr.f - fuel.shape[0] * S.CELL)).astype(np.float32)
    nbr, gap = neighbours(east.astype(np.float64), north.astype(np.float64), np.sqrt(area / np.pi))
    path = OUT / f"{fire}.town.npz"
    tmp = OUT / f"{fire}.town.tmp.npz"
    np.savez(tmp, cell=cell.astype(np.int32), nbr=nbr, gap=gap, x=east, y=north, lost=lost, building=building.astype(np.int32))
    tmp.rename(path)
    print(fire, len(x), "nodes,", int((lost == 1).sum()), "lost,", int((lost == 0).sum()), "survived,", len(ghost), "without an outline;",
          f"{(nbr >= 0).sum(axis=1).mean():.1f} neighbours on average")
    return path


def load_town(fire: str) -> tuple[Town, np.ndarray, np.ndarray]:
    """A fire's graph, what happened to each node, and which building each is."""
    d = np.load(OUT / f"{fire}.town.npz")
    return Town(d["cell"], d["nbr"], d["gap"], d["x"], d["y"]), d["lost"], d["building"]


def town_fires() -> list[str]:
    """The town set: fires whose losses lie within a run, with inputs to run them on."""
    t = pd.read_csv(ENGINE / "town.csv")
    have = set(everything())
    return t[(t.half_h <= S.MAX_HOURS) & (t.destroyed >= MIN_DESTROYED) & t.fire.isin(have)].fire.tolist()


def spawn(fire: str) -> tuple[str, int]:
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / f"graph-{fire}.log", "a") as log:
        return fire, subprocess.run([*module("graph"), "one", fire], stdout=log, stderr=subprocess.STDOUT).returncode


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "one":
        build(a[1])
    elif a[0] == "all":
        todo = [f for f in town_fires() if not (OUT / f"{f}.town.npz").exists()]
        with ThreadPoolExecutor(int(a[1]) if len(a) > 1 else 4) as ex:
            for k, (fire, code) in enumerate(ex.map(spawn, todo), 1):
                print(f"{k}/{len(todo)} {fire}{'' if code == 0 else f' FAILED (exit {code})'}", flush=True)
