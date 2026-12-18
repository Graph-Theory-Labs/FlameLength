"""The fitted settings and stored scores that come with the package, as the `flamelength` command reads them.

data/settings/
    fit5-wind.json, fit5-rothermel.json    fit5's setting for each of its 167 fires under each spread law, every number written
                                           out. A California fit fire carries the pick made without its windstorm where fit5 made
                                           one, and every other fire the pick made with nothing left out. Rothermel's runs with
                                           backing on. The seed is the conditioning experiment's, 4001.
    fit5-picks.json                        which pick each stored score ran under, and its seed: each of the study's 19 fires
                                           under the pick made without its windstorm, and the blind exam's four under the pick
                                           made with nothing left out. That setting is there whole, since a new fire takes it.
data/fires/
    elmfire-benchmark.csv                  the study's 19 fires, each with its windstorm and ELMFIRE's stored scores on it
    fit5-final-wind-all.csv, fit5-final-rothermel-all-back1.csv
                                           fit5's stored scores on the 19, each fire scored by the pick made without its windstorm
    exam-fit5.csv                          fit5's two runs on the four fires the blind exam could score, as the exam's run wrote them
    exam-scores.csv, exam-timing.csv       the exam's final scores and GOES timing on those fires: fit5's two runs again, and
                                           ELMFIRE's frozen model

fit5 is the fit the blind exam tested. It crosses thin gaps (core.gap_codes), it doesn't burn dry fields, and a fire's score is read
from the median arrival of 8 members that differ only in their seed.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGED = Path(__file__).resolve().parent / "data"
BENCHMARK = PACKAGED / "fires" / "elmfire-benchmark.csv"
EXAM_SCORES = PACKAGED / "fires" / "exam-scores.csv"
EXAM_TIMING = PACKAGED / "fires" / "exam-timing.csv"

# Every ELMFIRE number in the package is a stored result of this ELMFIRE under these settings. The package never runs ELMFIRE.
ELMFIRE = ("ELMFIRE 1.1 at commit f4927b7, as the study froze it: spotting on at its user guide's sample settings; row crops and vines "
           "unburnable, and orchards at 0.3 of their fuel's rate; a spread factor of 0.75 on grass, grass-shrub and shrub; its area-growth "
           "containment, updated every 12 hours; the median of 8 members over 48 hours")
ELMFIRE_RUN = "elmfire-frozen"  # its name in the stored scores

RUNS = {"wind": "fit5-wind", "rothermel": "fit5-rothermel-back1"}  # each spread law's run, by its name in the stored scores
GAPS = True
DRY_FIELDS = False
MEMBERS = 8


@functools.cache
def fitted(law: str) -> dict[str, dict]:
    """fit5's written-out setting for each of its fires, under this law."""
    return json.loads((PACKAGED / "settings" / f"fit5-{law}.json").read_text())


@functools.cache
def picks() -> dict:
    """Each run's picks: the one a new fire takes, and the one each stored score ran under."""
    return json.loads((PACKAGED / "settings" / "fit5-picks.json").read_text())["entries"]


def setting(law: str, fire: str) -> tuple[dict, str]:
    """The complete setting a fire runs under, and a few words on where it came from. A fire with a stored score gets the setting that
    score ran under, seed and all. Any other of fit5's fires gets its written-out setting as it stands. A fire fit5 never saw gets
    the pick made with nothing left out."""
    run = picks()[RUNS[law]]
    own = fitted(law).get(fire)
    if fire in run["fires"]:
        p = run["fires"][fire]
        left = "nothing left out" if p["group"] == "None" else f"the windstorm of {p['group']} left out"
        return ({**(own or run["new"]["setting"]), **run["over"], "seed": float(p["seed"])},
                f"fit5's pick {p['pool']} {p['k']}, made with {left}, on its stored score's seed")
    if own is not None:
        return {**own, **run["over"]}, "fit5's setting for this fire, on the conditioning experiment's seed"
    return dict(run["new"]["setting"]), f"fit5's pick {run['new']['pool']} {run['new']['k']}, made with nothing left out, as for any new fire"


def stored() -> pd.DataFrame:
    """Every stored score, a row per fire and run: fit5's two runs and ELMFIRE's frozen model, on the study's 19 fires (`set` is
    study) and on the blind exam's four (exam). ELMFIRE's rows on the 19 come from the benchmark, which holds four decimals."""
    parts = [pd.read_csv(PACKAGED / "fires" / picks()[run]["stored"]["the 19"]).assign(run=run, set="study") for run in RUNS.values()]
    b = pd.read_csv(BENCHMARK)
    parts.append(pd.DataFrame({"fire": b.fire, "run": ELMFIRE_RUN, "set": "study", "sorensen": b.overlap_frozen, "log_area": np.log(b.area_frozen),
                               "early": b.early_frozen, "late": b.late_frozen}))
    for run in RUNS.values():
        d = pd.read_csv(PACKAGED / "fires" / picks()[run]["stored"]["the exam"])
        parts.append(d[d.run == run].assign(set="exam"))
    e = pd.read_csv(EXAM_SCORES)
    parts.append(e[e.run == ELMFIRE_RUN].assign(set="exam"))
    return pd.concat(parts, ignore_index=True)[["fire", "set", "run", "sorensen", "log_area", "perims", "early", "late"]]
