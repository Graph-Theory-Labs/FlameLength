"""The blind exam's wildland part (docs/exam.md): fit5's wind law against ELMFIRE's frozen model on the six sealed
wildland fires, run once. The town storm and Marshall stay sealed.

    FLAMELENGTH_FIT=fit5 python -m flamelength.exam lock             SHA-256 of the code and fit5's numbers
    FLAMELENGTH_FIT=fit5 python -m flamelength.exam reproduce        both entries on the 19, against fit5's stored scores
    FLAMELENGTH_FIT=fit5 python -m flamelength.exam unseal           the six wildland fires only, once
    FLAMELENGTH_FIT=fit5 python -m flamelength.exam build            their inputs, as the fit fires' were built
    FLAMELENGTH_FIT=fit5 python -m flamelength.exam run              fit5's entry, and Rothermel with backing on beside it
    FLAMELENGTH_FIT=fit5 python -m flamelength.exam score            the pass, and what's reported beside it

The exam ran once, and `unseal` refuses a second time. When it ran, ELMFIRE's frozen model ran each opened fire once as well. This
package doesn't launch ELMFIRE: `score` reads ELMFIRE's stored scores and GOES timing on the exam's fires from the packaged
exam-scores.csv and exam-timing.csv (settings.ELMFIRE says which ELMFIRE, and under what settings).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

assert os.environ.get("FLAMELENGTH_FIT") == "fit5", "run with FLAMELENGTH_FIT=fit5"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .common import ENGINE, FIRES, S, module  # noqa: E402
from .fit import MEMBERS, OUT, POOL, SETTLED_SEED, complete, draw, groups, open_fires, score_on  # noqa: E402
from .inputs import study_fires  # noqa: E402
from .scoring import per_fire, score_maps  # noqa: E402
from .settings import ELMFIRE, EXAM_SCORES, EXAM_TIMING  # noqa: E402

HERE = Path(__file__).resolve().parent
LOCK = ENGINE / "exam-lock.sha256"
EXAM = ENGINE / "exam"
OPENED = ENGINE / "exam-opened.json"
# The entry and the run beside it: (name, law, overrides, fit5's stored scores on the 19).
ENTRIES = (("fit5-wind", "wind", {}, "final-wind-all.csv"),
           ("fit5-rothermel-back1", "rothermel", {"back": 1.0}, "final-rothermel-all-back1.csv"))
ENTRY = "fit5-wind"


def wildland() -> list[str]:
    return sorted(json.loads((ENGINE / "sealed.json").read_text())["wildland"])


def lock() -> None:
    """SHA-256 of every file the runs read that could change: the package's code, the study's module among it, and fit5's picks and
    draws. The list goes to fire-engine/exam-lock.sha256 under the data root."""
    files = sorted([*HERE.glob("*.py"), *HERE.glob("*.cu"), OUT / "chosen.json", OUT / "second.json"])
    lines = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(HERE.parent) if HERE in f.parents else f.relative_to(ENGINE)}" for f in files]
    LOCK.write_text("\n".join(lines) + "\n")
    print(len(lines), "files locked in", LOCK)


def setting(law: str, over: dict, group: str = "None") -> dict:
    p, k = json.loads((OUT / "chosen.json").read_text())[f"{law}-all"][group]
    return {**complete(p, draw(p, k + 1)[k], seed=float(SETTLED_SEED + k)), **over}


def reproduce() -> None:
    """Both entries on the 19 as fit.final runs them, each fire under the pick made without its windstorm; they must match fit5's
    stored scores exactly."""
    grp = groups(sorted(pd.read_csv(POOL, usecols=["fire"]).fire.unique()))
    handles = open_fires(study_fires())
    worst = 0.0
    for name, law, over, stored in ENTRIES:
        rows = []
        for fire in study_fires():
            rows += score_on(handles, setting(law, over, grp[fire]), [fire], members=MEMBERS, runaway=False)
        mine = pd.DataFrame(rows).set_index("fire")
        theirs = pd.read_csv(OUT / stored).set_index("fire").reindex(mine.index)
        d = max(float((mine[c] - theirs[c]).abs().max()) for c in ("sorensen", "log_area"))
        worst = max(worst, d)
        print(f"{name}: mean {mine.sorensen.mean():.4f} against stored {theirs.sorensen.mean():.4f}; largest difference {d:.2e}", flush=True)
    for _, (g, _m) in handles.items():
        g.free()
    print("reproduces" if worst < 1e-9 else "DOES NOT REPRODUCE")


def unseal() -> None:
    """Open the six wildland fires, once: record them, then move their folders back from sealed/."""
    if OPENED.exists():
        raise SystemExit("Already opened: the exam runs once.")
    fires = wildland()
    lock_file = LOCK
    assert lock_file.exists(), "lock first"
    OPENED.write_text(json.dumps({"fires": fires, "opened": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "lock": hashlib.sha256(lock_file.read_bytes()).hexdigest()}, indent=1))
    for f in fires:
        if (ENGINE / "sealed" / f).exists():
            shutil.move(str(ENGINE / "sealed" / f), str(FIRES / f))
    print("opened:", ", ".join(fires))


def opened() -> list[str]:
    assert OPENED.exists(), "not opened"
    return json.loads(OPENED.read_text())["fires"]


def build() -> None:
    """Each fire's inputs as the fit fires' were built: fetch.py's inputs and roads, then inputs.py's core arrays and road distance,
    each skipped if it's there already."""
    for fire in opened():
        steps = []
        j = FIRES / fire / "inputs.json"
        if not j.exists() or any(v != "ok" for k, v in json.loads(j.read_text()).items() if k != "fire"):
            steps.append(["fetch", "one", "inputs", fire])
        if not (FIRES / fire / "roads.parquet").exists():
            steps.append(["fetch", "one", "roads", fire])
        steps.append(["inputs", "one", fire])
        steps.append(["inputs", "road", fire])
        for s in steps:
            code = subprocess.run([*module(s[0]), *s[1:]]).returncode
            print(fire, " ".join(s[:2]), "ok" if code == 0 else f"FAILED ({code})", flush=True)
            if code:
                break


def run() -> None:
    """Both entries on each opened fire, with the pick made with nothing left out, as fit.final runs a fire. Arrival grids and scores
    go to exam/; the scores are written before ELMFIRE's are read."""
    EXAM.mkdir(exist_ok=True)
    rows = []
    for fire in opened():
        try:
            handles = open_fires([fire])
        except (FileNotFoundError, AssertionError) as e:
            print(fire, "can't be scored:", repr(e)[:200], flush=True)
            continue
        if fire not in handles:
            print(fire, "has no map to score", flush=True)
            continue
        g, maps = handles[fire]
        with g:
            for name, law, over, _ in ENTRIES:
                s = setting(law, over)
                stop = min(48.0, max(h for h, _ in maps) + 1.0)
                out = g.run([{**s, "seed": s["seed"] + j} for j in range(MEMBERS)], hours=stop, max_cells=0)
                T = np.median(out["T"], axis=0)
                np.save(EXAM / f"{fire}-{name}.npy", T.astype(np.float32))
                rows.append({"fire": fire, "run": name, **per_fire(score_maps(T, maps)), "wall": out["wall"]})
                print(fire, name, f"{rows[-1]['sorensen']:.3f}", flush=True)
                # GOES timing needs the full 48 hours, as fit.timing runs it; this run isn't scored against the maps.
                out = g.run([{**s, "seed": s["seed"] + j} for j in range(MEMBERS)], hours=S.MAX_HOURS, max_cells=0)
                np.save(EXAM / f"{fire}-{name}-48h.npy", np.median(out["T"], axis=0).astype(np.float32))
    pd.DataFrame(rows).to_csv(EXAM / "fit5.csv", index=False)


def score() -> None:
    """Both models on the same maps, the pass as docs/exam.md sets it, and what's reported beside it. ELMFIRE's rows are its stored
    scores and GOES timing on these fires, read from the package: nothing here runs it."""
    import math

    from .common import configure
    from .fetch import REGISTER, row_of, spec_of
    from .scoring import gain_interval
    from .windy import linked

    f5 = pd.read_csv(EXAM / "fit5.csv")
    reg = pd.read_parquet(REGISTER).set_index("fire")
    theirs = pd.read_csv(EXAM_SCORES).query("run == 'elmfire-frozen'").set_index("fire")
    their_timing = pd.read_csv(EXAM_TIMING).query("run == 'elmfire-frozen'").set_index("fire")
    print("ELMFIRE's scores are stored ones:", ELMFIRE, flush=True)
    rows, timing = [], []
    for fire in opened():
        if fire not in set(f5.fire):
            print(fire, "dropped: not scored", flush=True)
            continue
        if fire not in theirs.index:
            print(fire, "dropped: no stored ELMFIRE score", flush=True)
            continue
        e = theirs.loc[fire]
        rows.append({"fire": fire, "run": "elmfire-frozen", "sorensen": float(e.sorensen), "log_area": float(e.log_area), "perims": int(e.perims),
                     "early": float(e.early), "late": float(e.late)})
        configure(fire, spec_of(row_of(fire)))
        for name, *_ in ENTRIES:
            timing.append({"fire": fire, "run": name, **(S.goes_timing(fire, str(EXAM / f"{fire}-{name}-48h")) or {})})
        timing.append({"fire": fire, "run": "elmfire-frozen", **(their_timing.loc[fire].drop("run").to_dict() if fire in their_timing.index else {})})
    t = pd.concat([f5, pd.DataFrame(rows)], ignore_index=True)
    t = t[t.fire.isin([r["fire"] for r in rows])]
    t.to_csv(EXAM / "scores.csv", index=False)
    pd.DataFrame(timing).to_csv(EXAM / "timing.csv", index=False)
    w = t.pivot(index="fire", columns="run")
    entry, elm = w[("sorensen", ENTRY)], w[("sorensen", "elmfire-frozen")]
    n = len(entry)
    need = math.ceil(2 * n / 3)
    wins = int((entry > elm).sum())
    storm = reg.storm.reindex(entry.index)
    lo, hi = gain_interval(entry - elm, storm)
    out = {"fires": n, "storms": int(storm.nunique()), "fit5 wind law": round(float(entry.mean()), 4), "ELMFIRE frozen": round(float(elm.mean()), 4),
           "wins": f"{wins} of {n} (needs {need})", "gain, 90 % interval resampling storms": [round(float((entry - elm).mean()), 4), round(lo, 4), round(hi, 4)],
           "passes": bool(entry.mean() > elm.mean() and wins >= need), "target 0.46": bool(entry.mean() > 0.46),
           "Rothermel with backing on, beside": round(float(w[("sorensen", "fit5-rothermel-back1")].mean()), 4)}
    for run_ in (ENTRY, "fit5-rothermel-back1", "elmfire-frozen"):
        out[f"area x real, {run_}"] = round(float(np.exp(w[("log_area", run_)].mean())), 3)
        out[f"first 12 h, {run_}"] = round(float(w[("early", run_)].mean()), 4)
    tm = pd.DataFrame(timing)
    if len(tm) and "median_h" in tm:
        for run_, g in tm.groupby("run"):
            out[f"GOES, {run_}: median error h, within 3 h"] = [round(float(g.median_h.median()), 2), round(float(g.within_3h.median()), 3)]
    # Fit fires that could share a storm with an exam fire: within 3 days and 800 km.
    fit = pd.read_csv(POOL, usecols=["fire"]).fire.unique().tolist()
    both = reg.reindex([*entry.index, *fit])[["t", "lat", "lon"]].dropna()
    both["t"] = pd.to_datetime(both.t, utc=True).dt.tz_localize(None)
    link = linked(both)[: len(entry)][:, len(entry):]
    out["fit fires that could share a storm with an exam fire"] = {f: [fit[j] for j in np.flatnonzero(link[i])] for i, f in enumerate(entry.index) if link[i].any()}
    print(w[["sorensen", "log_area", "early", "perims"]].round(3).to_string())
    print(json.dumps(out, indent=1))
    (EXAM / "result.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"lock": lock, "reproduce": reproduce, "unseal": unseal, "build": build, "run": run, "score": score}.get(a[0], lambda: None)()
