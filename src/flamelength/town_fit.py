"""Experimental: fit the town model on the town fires, with whole windstorms left out, and score it as the study scored its house layer.

    python -m flamelength.town_fit pool <settings> [law-train]     score settings on every town fire, resuming
    python -m flamelength.town_fit report [law-train]              the left-out score, against the bars

The wildland setting is the one fit.py chose without each fire's windstorm. A building's chance of being lost is the share of members that
burn it within the run. Scoring keeps the study's rule for which buildings count: those near the modelled or observed burn, without losses
more than 500 m beyond the observed one. Fires count equally here, because Camp, Eaton and Palisades would otherwise be the whole fit.

The town model is an experiment: no packaged setting turns it on. Its buildings are Microsoft's outlines and its losses CAL FIRE's damage
inspections. Neither comes with this package: fetch.py fetches both for a fire (study.py's buildings and dins), under their owners' terms.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.stats import qmc
from sklearn.metrics import roc_auc_score

from .common import ENGINE, S
from .core import Loaded
from .fit import OUT as WILD
from .fit import POOL as WILD_POOL
from .fit import SETTLED_SEED, complete, draw, groups
from .graph import load_town, town_fires
from .inputs import load, study_fires
from .scoring import per_fire, score_maps

OUT = ENGINE / "town-fit"
POOL = OUT / "pool.csv"
SEED = 20261105
MEMBERS = 8
BEYOND = 500.0  # metres: the study's limit on a loss outside the observed burn
SPACE = {"t_flame": (0.1, 50.0, True), "t_range": (5.0, 60.0, True), "t_ember": (0.01, 2.0, True), "t_nbr": (0.01, 10.0, True), "t_gap": (3.0, 50.0, True),
         "t_wind": (0.0, 3.0, False), "t_burn": (0.5, 4.0, False), "t_embers": (0.0, 3.0, False), "t_q": (0.2, 5.0, True), "t_yard": (0.0, 1.0, False)}


def draws(n: int) -> list[dict]:
    u = qmc.LatinHypercube(d=len(SPACE), seed=SEED).random(1024)[:n]
    return [{k: float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))) if log else float(lo + x * (hi - lo)) for x, (k, (lo, hi, log)) in zip(row, SPACE.items())} for row in u]


def counted(town, lost: np.ndarray, burned: np.ndarray, obs: np.ndarray, cell: float) -> np.ndarray:
    """Which nodes count: near the modelled or observed burn, minus losses too far beyond the observed one."""
    ny, nx = burned.shape
    i, j = town.cell // nx, town.cell % nx
    to_model = distance_transform_edt(~burned)[i, j] * cell
    to_obs = distance_transform_edt(~obs)[i, j] * cell
    return ((to_model <= S.LOSS_RADIUS) | (to_obs <= S.LOSS_RADIUS)) & ~((lost == 1) & (to_obs > BEYOND))


def score(p: np.ndarray, lost: np.ndarray, near: np.ndarray) -> dict:
    """A fire's building scores, from each node's chance of being lost. An uninspected building nearby counts as not lost, as in the study."""
    y, q = lost[near] == 1, p[near]
    base = max(y.mean(), 1e-6)
    clip = np.clip(q, 0.005, 0.995)
    loss = -(y * np.log(clip) + ~y * np.log(1 - clip)).mean()
    plain = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    top = np.argsort(-q + 1e-9 * np.arange(len(q)))[: max(1, int(0.05 * len(q)))]
    return {"nodes": int(near.sum()), "lost": int(y.sum()), "expected": float(q.sum()), "reached": float((q[y] >= 0.5).mean()) if y.any() else np.nan,
            "burned": int((q >= 0.5).sum()), "auc": roc_auc_score(y, q) if 0 < y.sum() < len(y) else np.nan, "top5": float(y[top].sum() / max(y.sum(), 1)), "skill": 1 - loss / plain}


def chances(handle, setting: dict, members: int = MEMBERS) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Each node's chance of being lost, which nodes count, the median arrival, and the run's time."""
    g, town, lost, maps = handle
    out = g.run([{**setting, "seed": setting["seed"] + k} for k in range(members)], hours=S.MAX_HOURS)
    T = np.median(out["T"], axis=0)
    obs = np.logical_or.reduce([m for _, m in maps])
    return np.isfinite(out["Tb"]).mean(axis=0), counted(town, lost, np.isfinite(T), obs, g.f.cell), T, out["wall"]


def run_fire(fire: str, handle, setting: dict, members: int = MEMBERS) -> dict:
    p, near, T, wall = chances(handle, setting, members)
    return {"fire": fire, **score(p, handle[2], near), **{k: v for k, v in per_fire(score_maps(T, handle[3])).items() if k in ("sorensen", "log_area")}, "wall": wall}


def open_town(fires: list[str]) -> dict:
    handles = {}
    for fire in fires:
        f, maps = load(fire)
        f.town, lost, _ = load_town(fire)
        handles[fire] = (Loaded(f), f.town, lost, maps)
    return handles


def wild_setting(fire: str, grp: dict, picks: dict) -> dict:
    p, k = picks[grp[fire]]
    return complete(p, draw(p, k + 1)[k], seed=float(SETTLED_SEED + k))


def pool(n: int, law: str = "rothermel-all") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(POOL, usecols=["k"]).k) if POOL.exists() else set()
    fires = town_fires()
    grp = groups(sorted(pd.read_csv(WILD_POOL, usecols=["fire"]).fire.unique()))
    picks = json.loads((WILD / "chosen.json").read_text())[law]
    handles = open_town(fires)
    print(len(fires), "town fires open", flush=True)
    for k, s in enumerate(draws(n)):
        if k in done:
            continue
        t = time.time()
        r = pd.DataFrame([run_fire(fire, handles[fire], {**wild_setting(fire, grp, picks), **s}) for fire in fires])
        r.insert(0, "k", k)
        r.to_csv(POOL, mode="a", header=not POOL.exists(), index=False)
        print(k, f"skill {r.skill.mean():.3f}, auc {r.auc.mean():.3f}, expected/lost {r.expected.sum() / max(r.lost.sum(), 1):.2f}, reached {r.reached.mean():.2f}, {time.time() - t:.0f}s", flush=True)


def log_loss(d: pd.DataFrame) -> pd.Series:
    """Nats per building, from a row's skill. Skill divides by how rare losses are, so a fire with 6 lost in 49,617 would outweigh all the others."""
    base = (d.lost / d.nodes).clip(lower=1e-6)
    return (1 - d.skill) * -(base * np.log(base) + (1 - base) * np.log(1 - base))


def report(law: str = "rothermel-all") -> None:
    """Each windstorm's fires run under the town setting with the lowest mean log loss on the other windstorms'. Buildings are kept, because the study's
    AUC and capture pool them."""
    d = pd.read_csv(POOL)
    grp = groups(sorted(pd.read_csv(WILD_POOL, usecols=["fire"]).fire.unique()))
    fires = list(d.fire.unique())
    wide = d.assign(loss=log_loss(d)).pivot(index="k", columns="fire", values="loss")
    picks = json.loads((WILD / "chosen.json").read_text())[law]
    handles = open_town(fires)
    rows, pooled = [], []
    for g in sorted({grp[f] for f in fires}):
        k = int(wide[[f for f in fires if grp[f] != g]].mean(axis=1).idxmin())
        for fire in (f for f in fires if grp[f] == g):
            p, near, T, wall = chances(handles[fire], {**wild_setting(fire, grp, picks), **draws(k + 1)[k]})
            lost = handles[fire][2]
            rows.append({"fire": fire, "k": k, **score(p, lost, near), **{m: v for m, v in per_fire(score_maps(T, handles[fire][3])).items() if m in ("sorensen", "log_area")}})
            if fire in study_fires():
                pooled.append((lost[near] == 1, p[near]))
    r = pd.DataFrame(rows).set_index("fire")
    r["per_loss"] = r.burned / r.lost
    r["miss"] = np.maximum(r.expected / r.lost, r.lost / r.expected.clip(lower=1e-3))
    r["area"] = np.exp(r.log_area)
    print(r[["k", "nodes", "lost", "expected", "reached", "per_loss", "auc", "top5", "skill", "sorensen", "area"]].round(3).sort_values("lost", ascending=False).to_string())
    r.to_csv(OUT / f"left-out-{law}.csv")
    y, q = (np.concatenate(x) for x in zip(*pooled))
    top = np.argsort(-q + 1e-9 * np.arange(len(q)))[: max(1, int(0.05 * len(q)))]
    print(f"The {len(pooled)} fires with inspections: AUC {roc_auc_score(y, q):.3f} (bar above 0.91), riskiest 5 % hold {y[top].sum() / max(y.sum(), 1):.0%} of losses (at least 55 %), "
          f"median miss {r.miss[r.index.isin(study_fires())].median():.2f}x (under 1.7x)")
    for fire, overlap in (("palisades-2025", 0.53), ("eaton-2025", 0.48)):
        x = r.loc[fire]
        print(f"{fire}: AUC {x.auc:.3f} (at least 0.85), expected {x.expected:.0f} of {x.lost:.0f}, {x.expected / x.lost:.2f}x (0.5-2x), reached {x.reached:.0%} (at least 60 %), "
              f"{x.per_loss:.2f} outlines per loss (at most 3), overlap {x.sorensen:.3f} (above {overlap})")
    print(f"mountain-2024: {r.per_loss['mountain-2024']:.2f} outlines per loss (at most 3)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "pool":
        pool(int(a[1]), *a[2:3])
    elif a[0] == "report":
        report(*a[1:2])
