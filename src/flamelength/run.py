"""Run the core on fires and score it with the study's own measures.

    python -m flamelength.run score <name> [--fires study|all] [--members 8] [key=value ...]

Each fire's members differ only in their ember seed. A cell counts as burned once most members have burned it, the study's rule,
so an arrival grid here scores directly against ELMFIRE's. Scores go to fire-engine/scores/<name>.csv under the data root.

This is the plain core as it was first scored: a fire is loaded without thin gaps. A fit's own runs go through fit.py, and one
fire under the fitted settings through the `flamelength run` command (cli.py).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from .common import BENCHMARK, ENGINE
from .core import Loaded, full
from .inputs import everything, load, study_fires
from .scoring import per_fire, score_maps, summarize

SCORES = ENGINE / "scores"


def fire_score(T: np.ndarray, maps: list, cell: float = 30.0) -> dict:
    return per_fire(score_maps(T, maps, cell))


def run_fire(fire: str, setting: dict, members: int = 8, hours: float | None = None) -> tuple[np.ndarray, dict]:
    """The members' median arrival on one fire, and the run's numbers. Runs stop an hour after the last map, which is all that's scored."""
    f, maps = load(fire)
    stop = hours if hours is not None else min(48.0, max((h for h, _ in maps), default=48.0) + 1.0)
    embers = setting["ember_rate"] > 0
    settings = [{**setting, "seed": float(setting["seed"] + k)} for k in range(members if embers else 1)]
    with Loaded(f) as g:
        out = g.run(settings, hours=stop)
    return np.median(out["T"], axis=0), {"maps": maps, **{k: out[k] for k in ("steps", "active", "wall")}, "stop": stop}


def table(rows: pd.DataFrame) -> str:
    """A run's scores beside ELMFIRE's."""
    b = pd.read_csv(BENCHMARK).set_index("fire")
    t = rows.set_index("fire").join(b[["overlap_left_out", "overlap_frozen"]], how="left")
    t["area"] = np.exp(t.log_area)
    return t[["sorensen", "overlap_frozen", "area", "early", "perims", "stop", "wall"]].round(3).sort_values("sorensen").to_string()


def score(name: str, fires: list[str], setting: dict, members: int) -> pd.DataFrame:
    rows = []
    for fire in fires:
        T, info = run_fire(fire, setting, members)
        if not info["maps"]:
            continue
        rows.append({"fire": fire, **fire_score(T, info["maps"]), "stop": info["stop"], "wall": info["wall"], "steps": info["steps"], "active": info["active"]})
        print(fire, f"{rows[-1]['sorensen']:.3f}", f"area {np.exp(rows[-1]['log_area']):.2f}x", f"{info['wall']:.1f}s, {info['steps']} steps, {info['active']:.0f} tiles", flush=True)
    out = pd.DataFrame(rows)
    SCORES.mkdir(parents=True, exist_ok=True)
    out.to_csv(SCORES / f"{name}.csv", index=False)
    return out


def main() -> None:
    a = sys.argv[1:]
    assert a[0] == "score"
    name, rest = a[1], a[2:]
    fires, members, over = study_fires(), 8, {}
    k = 0
    while k < len(rest):
        if rest[k] == "--fires":
            fires = study_fires() if rest[k + 1] == "study" else everything()
            k += 2
        elif rest[k] == "--members":
            members = int(rest[k + 1])
            k += 2
        else:
            key, value = rest[k].split("=")
            over[key] = float(value)
            k += 1
    t = time.time()
    rows = score(name, fires, full(**over), members)
    print(table(rows))
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in summarize(rows).items()}, f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
