"""Experimental: which inspected fires can teach the town model? When did each fire's destroyed buildings burn?

    python -m flamelength.town

The town set is CAL FIRE's single-start fires since 2017 with 100 or more structures destroyed, plus the study's smaller fires
with inspections, outside the sealed storm. For each, the first map holding half and nine tenths of its destroyed structures
says how long a run has to last to reach them. Maps are read at their likelier time, unchecked against GOES for a fire outside
the fit, so the hours are a rough guide. Writes fire-engine/town.csv under the data root. Sealed fires are never read.

The town model is an experiment: no packaged setting turns it on. Its buildings are Microsoft's outlines and its losses CAL FIRE's damage
inspections. Neither comes with this package: fetch.py fetches both for a fire (study.py's buildings and dins), under their owners' terms.
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .common import ENGINE, FIRES, REGISTER, STUDY, S, configure, module, use_study
from .fetch import LOGS, row_of, sealed_fires, spec_of
from .register import COMPLEX

OUT = ENGINE / "town"
MIN_DESTROYED = 100
FIRST_YEAR = "2017-01-01"


def town_list(reg: pd.DataFrame) -> list[str]:
    """Fire ids in the town set, largest first."""
    sealed = sealed_fires()
    single = ~reg.name.fillna("").str.contains(COMPLEX)
    big = (reg.destroyed >= MIN_DESTROYED) & (reg.t >= FIRST_YEAR)
    inspected = reg.fire.map(lambda f: "dins" in S.ALL_FIRES.get(f, {}))  # the study's fires it scored on houses
    keep = reg[(big & single | inspected) & ~reg.fire.isin(sealed) & (reg.status != "duplicate")]
    return keep.sort_values("destroyed", ascending=False).fire.tolist()


def first_covering(hours: np.ndarray, shares: np.ndarray, share: float) -> float:
    """The earliest map's hours holding at least this share, nan if none does. Maps in any order."""
    ok = hours[shares >= share]
    return float(ok.min()) if len(ok) else float("nan")


def one(fire: str) -> dict:
    import shapely

    r = row_of(fire)
    if r.status in ("study", "exam"):
        use_study()
        d = STUDY / fire
    else:
        configure(fire, spec_of(r))
        d = FIRES / fire
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "perims-raw.parquet").exists():
            S.perims(fire)
        if not (d / "dins.parquet").exists():
            S.dins(fire)
    dins = pd.read_parquet(d / "dins.parquet")
    lost = dins[dins.DAMAGE.str.startswith("Destroyed")]
    pts = shapely.points(lost.x.values, lost.y.values)
    maps = pd.read_parquet(d / "perims-raw.parquet")
    maps = maps[(maps.hours >= 0) & (maps.area_ha > 0)]
    shares = np.array([shapely.contains(shapely.from_wkb(w), pts).mean() for w in maps.wkb]) if len(maps) else np.zeros(0)
    hours = maps.hours.to_numpy()
    return {"fire": fire, "status": r.status, "destroyed": len(lost), "inspected": len(dins), "maps": len(maps),
            "first_map_h": float(hours.min()) if len(hours) else None, "half_h": first_covering(hours, shares, 0.5),
            "most_h": first_covering(hours, shares, 0.9), "best_share": float(shares.max()) if len(shares) else 0.0}


def spawn(fire: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / f"town-{fire}.log", "a") as log:
        subprocess.run([*module("town"), "one", fire], stdout=log, stderr=subprocess.STDOUT)


def main() -> None:
    reg = pd.read_parquet(REGISTER)
    fires = town_list(reg)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(spawn, [f for f in fires if not (OUT / f"{f}.json").exists()]))
    rows = [json.loads((OUT / f"{f}.json").read_text()) for f in fires if (OUT / f"{f}.json").exists()]
    t = pd.DataFrame(rows)
    t.to_csv(ENGINE / "town.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.round(1).to_string(index=False))
    print(len(fires), "fires;", len(t), "read;", int((t.half_h <= S.MAX_HOURS).sum()), "with half their losses mapped within 48 h;",
          int((t.half_h <= 96).sum()), "within 96 h")


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        out = one(sys.argv[2])
        (OUT / f"{sys.argv[2]}.json").write_text(json.dumps(out))
        print(out)
    else:
        main()
