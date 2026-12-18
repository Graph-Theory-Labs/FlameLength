"""Seal the blind test's fires, by the rule in docs/plan.md, set before any of them was read.

    python -m flamelength.seal

Town: the North Bay storm of 8 October 2017, whole, and Marshall, scored on Louisville's parcels only and read at the exam.
Wildland: Southern California candidates that passed the GOES check, in windstorms that none of the study's fires share.
Half those windstorms are drawn with a fixed seed, and the rest go to the fit. Writes fire-engine/sealed.json under the data root, moves the
sealed fires' files to fire-engine/sealed/ and prints names and counts only.
"""

from __future__ import annotations

import json
import math
import shutil

import numpy as np
import pandas as pd

from .common import ENGINE, FIRES, REGISTER

SEED = 20261103
MIN_FIRES, MIN_STORMS = 6, 4
SEALED = ENGINE / "sealed"
MARSHALL = "marshall-2021"
LOUISVILLE = "https://gis.louisvilleco.gov/arcgis/rest/services/Fire2021/Fire_Building_Assessment_Public/MapServer/0"


def town_storm(reg: pd.DataFrame) -> pd.Series:
    """The North Bay storm: every fire north of 37.5 N discovered from 8 to 11 October 2017 (UTC), whatever its status."""
    return (reg.t >= "2017-10-08") & (reg.t < "2017-10-12") & (reg.lat >= 37.5)


def draw(storm_fires: dict[str, list[str]], seed: int = SEED) -> list[str]:
    """Half the windstorms, rounded up, in a fixed random order, then more until the minimums are met. Empty if they can't be."""
    names = sorted(storm_fires)
    order = [names[i] for i in np.random.default_rng(seed).permutation(len(names))]
    take = math.ceil(len(order) / 2)
    while take <= len(order):
        chosen = order[:take]
        if len(chosen) >= MIN_STORMS and sum(len(storm_fires[s]) for s in chosen) >= MIN_FIRES:
            return chosen
        take += 1
    return []


def pool(reg: pd.DataFrame, ok: set[str]) -> dict[str, list[str]]:
    """Windstorm to fires: Southern California candidates that passed, in storms holding none of the study's fires."""
    shared = set(reg[reg.status.isin(["study", "exam"])].storm)
    c = reg[(reg.status == "candidate") & reg.socal & reg.fire.isin(ok) & ~reg.storm.isin(shared)]
    return {s: sorted(g.fire) for s, g in c.groupby("storm")}


def main() -> None:
    from .fetch import qualified

    if (ENGINE / "sealed.json").exists():
        raise SystemExit("Already sealed: the draw runs once.")
    reg = pd.read_parquet(REGISTER)
    q = qualified()
    ok = set(q[q.status == "ok"].fire)
    storms = pool(reg, ok)
    chosen = draw(storms)
    if not chosen:
        raise SystemExit(f"Only {len(storms)} windstorms qualify: the plan widens the pool to the rest of California.")
    wild = sorted(f for s in chosen for f in storms[s])
    town = reg[town_storm(reg)]
    sealed = {"seed": SEED, "wildland": wild, "wildland_storms": sorted(chosen), "town_storm": sorted(town.fire),
              "town_scored": ["tubbs-2017", MARSHALL], "marshall_parcels": LOUISVILLE, "pool_storms": len(storms),
              "pool_fires": sum(map(len, storms.values())), "fires": sorted(set(wild) | set(town.fire) | {MARSHALL})}
    (ENGINE / "sealed.json").write_text(json.dumps(sealed, indent=1))
    SEALED.mkdir(exist_ok=True)
    for f in sealed["fires"]:
        if (FIRES / f).exists():
            shutil.move(str(FIRES / f), str(SEALED / f))
    print(f"pool: {sealed['pool_fires']} fires in {sealed['pool_storms']} windstorms")
    print(f"sealed wildland: {len(wild)} fires in {len(chosen)} windstorms")
    for s in sorted(chosen):
        print(" ", s, ", ".join(storms[s]))
    print("sealed town storm:", ", ".join(sorted(town.fire)))


if __name__ == "__main__":
    main()
