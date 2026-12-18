"""The conditioning experiment (docs/experiments.md): does spread that answers to wind and moisture pay on windy fires?

    FLAMELENGTH_FIT=fit5 python -m flamelength.condition time               seconds per setting on a few fires
    FLAMELENGTH_FIT=fit5 python -m flamelength.condition search <law> [ids]  settings on all 167 fires, resuming
    FLAMELENGTH_FIT=fit5 python -m flamelength.condition signal             bar 0, from the baseline's scores
    FLAMELENGTH_FIT=fit5 python -m flamelength.condition report <law>       each fold's picks by arm, from the search
    FLAMELENGTH_FIT=fit5 python -m flamelength.condition final <law>        the picks rescored without the runaway stop
    FLAMELENGTH_FIT=fit5 python -m flamelength.condition bars <law>         bars 1 and 2 from the final runs
    FLAMELENGTH_FIT=fit5 python -m flamelength.condition free <law> on|off  the baseline with no runaway stop, holding on or off

Every fire keeps `fit5`'s numbers: a California fire the pick made without its windstorm where `fit5` made one, and otherwise, like
every western fire, the pick made with nothing left out. Rothermel's runs with backing on. On top go the experiment's three
settings, the same seeds for every setting, so settings differ only by their numbers. Arm L moves `rate` alone; arm C moves all
three. Each fold's setting is the best on its training fires (`windy.training`), and its windy fires are scored with it.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc, spearmanr

from .common import ENGINE

assert os.environ.get("FLAMELENGTH_FIT") == "fit5", "run with FLAMELENGTH_FIT=fit5: the base numbers are fit5's"
from . import inputs  # noqa: E402
from .core import Loaded  # noqa: E402
from .fit import RUNAWAY, RUNAWAY_FLOOR, complete, draw, groups  # noqa: E402
from .scoring import per_fire, score_maps  # noqa: E402
from .windy import WEST, table, training  # noqa: E402

OUT = ENGINE / "step4"
SEED = 4001.0
MEMBERS = int(os.environ.get("FLAMELENGTH_STEP4_MEMBERS", "8"))
LAWS = ("wind", "rothermel")
BASELINE = 4  # rate 1, c_wind 0, m_pow 1: fit5 itself


def grid() -> list[dict]:
    """Arm L's 9 levels (ids 0-8, the baseline at 4), then arm C's 48-point Latin hypercube (ids 9-56), drawn before anything ran."""
    rates = np.exp(np.linspace(np.log(0.5), np.log(2.0), 9))
    rates[BASELINE] = 1.0
    out = [{"rate": float(r), "c_wind": 0.0, "m_pow": 1.0} for r in rates]
    for x in qmc.LatinHypercube(d=3, seed=20261110).random(48):
        out.append({"rate": float(np.exp(np.log(0.5) + x[0] * np.log(4.0))), "c_wind": float(-0.6 + 1.2 * x[1]), "m_pow": float(0.5 + x[2])})
    return out


ARM_L = list(range(9))
ARM_C = list(range(57))


def base(law: str, fires: pd.DataFrame) -> dict[str, dict]:
    """Each fire's fit5 setting."""
    picks = json.loads((ENGINE / "fit5" / "chosen.json").read_text())[f"{law}-all"]
    grp = groups(sorted(pd.read_csv(ENGINE / "fit5" / "pool.csv", usecols=["fire"]).fire.unique()))
    out = {}
    for f, r in fires.iterrows():
        key = grp.get(f, "None") if r.set == "ca" else "None"
        p, k = picks.get(str(key), picks["None"])
        s = complete(p, draw(p, k + 1)[k], seed=SEED)
        if law == "rothermel":
            s["back"] = 1.0
        out[f] = s
    return out


def load(fire: str, where: str):
    inputs.OUT = (WEST if where == "west" else ENGINE) / "inputs"
    return inputs.load(fire)


def run_one(g: Loaded, maps, s: dict, runaway: bool = True) -> dict:
    stop = min(48.0, max(h for h, _ in maps) + 1.0)
    cap = max(RUNAWAY * max(int(m.sum()) for _, m in maps), RUNAWAY_FLOOR) if runaway else 0
    out = g.run([{**s, "seed": s["seed"] + j} for j in range(MEMBERS)], hours=stop, max_cells=cap)
    T = np.median(out["T"], axis=0) if MEMBERS > 1 else out["T"][0]
    return {**per_fire(score_maps(T, maps)), "wall": out["wall"]}


def path(law: str, kind: str = "search") -> os.PathLike:
    return OUT / f"{kind}-{law}.csv"


def search(law: str, ids: list[int] | None = None) -> None:
    """Every setting in `ids` (default all) on every fire, a fire at a time, adding to the file so it can stop and resume."""
    OUT.mkdir(parents=True, exist_ok=True)
    d = table()
    b = base(law, d)
    g_all = grid()
    ids = ids if ids is not None else list(range(len(g_all)))
    done = set()
    if os.path.exists(path(law)):
        x = pd.read_csv(path(law), usecols=["id", "fire"])
        done = set(zip(x.id, x.fire))
    t0 = time.time()
    for n, (fire, r) in enumerate(d.iterrows(), 1):
        todo = [i for i in ids if (i, fire) not in done]
        if not todo:
            continue
        if not ((WEST if r.set == "west" else ENGINE) / "inputs" / f"{fire}.npz").exists():
            print(f"{fire}: inputs not built yet, skipped", flush=True)
            continue
        f, maps = load(fire, r.set)
        assert maps, f"{fire} has no maps"
        rows = []
        with Loaded(f, gaps=True) as g:
            for i in todo:
                rows.append({"id": i, "fire": fire, **run_one(g, maps, {**b[fire], **g_all[i]})})
        pd.DataFrame(rows).to_csv(path(law), mode="a", header=not os.path.exists(path(law)), index=False)
        print(f"{law} {n}/{len(d)} {fire}: {len(todo)} settings, {time.time() - t0:.0f}s so far", flush=True)


def timing() -> None:
    d = table()
    pick = [*d[d.set == "west"].sort_values("p90_peak").index[[0, 40, -1]], *d[(d.set == "ca") & d.windy].index[[0, 15]]]
    for law in LAWS:
        b = base(law, d)
        for fire in pick:
            f, maps = load(fire, d.set[fire])
            with Loaded(f, gaps=True) as g:
                t = time.time()
                r = run_one(g, maps, {**b[fire], **grid()[BASELINE]})
                print(f"{law} {fire}: {time.time() - t:.1f}s with {MEMBERS} members, grid {f.codes.shape}, overlap {r['sorensen']:.3f}, area x{np.exp(r['log_area']):.2f}", flush=True)


def conditions(fire: str, where: str) -> dict:
    """The fire's mean 10 m wind and 1-hour moisture over the cells it really burned by its last map, from ignition to that map."""
    inputs.OUT = (WEST if where == "west" else ENGINE) / "inputs"
    z = np.load(inputs.OUT / f"{fire}.npz")
    ny, nx = z["codes"].shape
    h_last = float(z["map_hours"][-1])
    burned = np.unpackbits(z["map_cells"][-1], count=ny * nx).reshape(ny, nx).astype(bool)
    wr = int(round(float(z["wcell"]) / float(z["cell"])))
    ii, jj = np.nonzero(burned)
    cells = np.unique(np.column_stack([np.minimum(ii // wr, z["u"].shape[1] - 1), np.minimum(jj // wr, z["u"].shape[2] - 1)]), axis=0)
    h0 = float(z["offset_s"]) / 3600
    hours = np.arange(int(np.floor(h0)), min(int(np.ceil(h0 + h_last)) + 1, z["u"].shape[0]))
    speed = np.hypot(z["u"], z["v"])[hours][:, cells[:, 0], cells[:, 1]]
    m1 = z["m1"][hours][:, cells[:, 0], cells[:, 1]]
    return {"wind": float(speed.mean()), "moisture": float(m1.mean() * 100)}


def signal() -> None:
    d = table()
    w = d[d.windy]
    c = pd.DataFrame({f: conditions(f, w.set[f]) for f in w.index}).T
    rows = []
    for law in LAWS:
        s = pd.read_csv(path(law))
        s = s[s.id == BASELINE].set_index("fire").reindex(w.index)
        assert s.log_area.notna().all(), f"{law}: the baseline hasn't run on every windy fire"
        for x in ("wind", "moisture"):
            rho, p = spearmanr(c[x], s.log_area)
            rows.append({"law": law, "input": x, "rho": rho, "p": p})
        for part, m in (("California", w.set == "ca"), ("western", w.set == "west"), ("all windy", w.set.notna())):
            print(f"{law}, baseline on {int(m.sum())} {part} fires: overlap {s.sorensen[m].mean():.3f}, area x{np.exp(s.log_area[m].mean()):.2f}, "
                  f"first 12 h {s.early[m].mean():.3f}")
    print(c.describe().round(2).to_string())
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    c.to_csv(OUT / "conditions.csv")
    pd.DataFrame(rows).to_csv(OUT / "signal.csv", index=False)
    passed = max(abs(r["rho"]) for r in rows) >= 0.25
    print("bar 0:", "passes" if passed else "fails", flush=True)
    (OUT / "bar0.txt").write_text("passes" if passed else "fails")


def picks(law: str) -> tuple[pd.DataFrame, dict]:
    """Each fold's setting by arm, from the search, and every fire's score under its fold's picks."""
    d = table()
    tr = training(d)
    s = pd.read_csv(path(law)).pivot(index="id", columns="fire", values="sorensen")
    out, chosen = [], {}
    for place in sorted(d.place.unique()):
        for arm, ids in (("baseline", [BASELINE]), ("L", ARM_L), ("C", ARM_C)):
            means = s.loc[ids, tr[place]].mean(axis=1)
            chosen[(place, arm)] = int(means.idxmax())
    every = s[d.index].mean(axis=1)
    chosen[("none", "L")], chosen[("none", "C")] = int(every.loc[ARM_L].idxmax()), int(every.loc[ARM_C].idxmax())
    for fire, r in d.iterrows():
        row = {"fire": fire, "place": r.place, "set": r.set, "windy": r.windy}
        for arm in ("baseline", "L", "C"):
            row[arm] = s.loc[chosen[(r.place, arm)], fire]
        out.append(row)
    return pd.DataFrame(out).set_index("fire"), chosen


def report(law: str) -> None:
    sc, chosen = picks(law)
    g = grid()
    for (place, arm), i in sorted(chosen.items()):
        if arm != "baseline":
            print(f"{place:22s} {arm}: id {i:2d} rate {g[i]['rate']:.2f} c_wind {g[i]['c_wind']:+.2f} m_pow {g[i]['m_pow']:.2f}")
    w = sc[sc.windy]
    print(f"{law}, windy set (search's scores, runaway stop on): baseline {w.baseline.mean():.3f}, L {w.L.mean():.3f}, C {w.C.mean():.3f}")


def final(law: str) -> None:
    """Each fold's picks by arm rescored without the runaway stop, on the fold's windy fires and California's calmer fit fires."""
    d = table()
    _, chosen = picks(law)
    b, g = base(law, d), grid()
    done = set()
    if os.path.exists(path(law, "final")):
        x = pd.read_csv(path(law, "final"), usecols=["id", "fire"])
        done = set(zip(x.id, x.fire))
    for fire, r in d.iterrows():
        ids = sorted({chosen[(r.place, arm)] for arm in ("baseline", "L", "C")})
        todo = [i for i in ids if (i, fire) not in done]
        if not todo:
            continue
        f, maps = load(fire, r.set)
        rows = []
        with Loaded(f, gaps=True) as gl:
            for i in todo:
                rows.append({"id": i, "fire": fire, **run_one(gl, maps, {**b[fire], **g[i]}, runaway=False)})
        pd.DataFrame(rows).to_csv(path(law, "final"), mode="a", header=not os.path.exists(path(law, "final")), index=False)
        print(f"final {law} {fire}", flush=True)


def free(law: str, hold: str) -> None:
    """The baseline on every fire without the runaway stop, with holding on (as fit5) or off, adding to step4/free-<law>-hold<on|off>.csv
    so it can stop and resume. Descriptive: it changes no bar. fit6.py's bars and audit.py read the file with holding on."""
    dest = OUT / f"free-{law}-hold{hold}.csv"
    d = table()
    b = base(law, d)
    done = set(pd.read_csv(dest).fire) if dest.exists() else set()
    t0 = time.time()
    for n, (fire, r) in enumerate(d.iterrows(), 1):
        if fire in done:
            continue
        f, maps = load(fire, r.set)
        s = {**b[fire], **grid()[BASELINE]}
        if hold == "off":
            s["hold_rate"] = 0.0
        with Loaded(f, gaps=True) as g:
            row = {"fire": fire, **run_one(g, maps, s, runaway=False)}
        pd.DataFrame([row]).to_csv(dest, mode="a", header=not dest.exists(), index=False)
        print(f"{law} hold {hold} {n}/{len(d)} {fire} {time.time() - t0:.0f}s", flush=True)


def interval(x: pd.Series, storm: pd.Series, n: int = 4000) -> tuple[float, float]:
    """A 90 % interval for x's mean, resampling whole storms (seeded, so it reads the same each time)."""
    rng = np.random.default_rng(20261110)
    by = x.groupby(storm.reindex(x.index))
    s, c = by.sum().to_numpy(), by.size().to_numpy()
    k = rng.integers(0, len(s), size=(n, len(s)))
    means = s[k].sum(axis=1) / c[k].sum(axis=1)
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def bars(law: str) -> None:
    """Bars 1 and 2's scored parts, from the final runs; and the commands for the wind gate and GOES, with the picks filled in."""
    from .fit import study_fires
    from .windy import storms

    d = table()
    _, chosen = picks(law)
    f = pd.read_csv(path(law, "final")).set_index(["id", "fire"])
    rows = []
    for fire, r in d.iterrows():
        row = {"fire": fire, "place": r.place, "set": r.set, "windy": r.windy}
        for arm in ("baseline", "L", "C"):
            x = f.loc[(chosen[(r.place, arm)], fire)]
            row[arm], row[f"{arm}_area"] = x.sorensen, x.log_area
        rows.append(row)
    sc = pd.DataFrame(rows).set_index("fire")
    st = storms(d)
    w = sc[sc.windy]
    out = {"law": law, "windy fires": len(w), "storms": int(st[w.index].nunique())}
    for arm in ("baseline", "L", "C"):
        out[arm] = round(float(w[arm].mean()), 4)
    for name, a, b in (("C - L", "C", "L"), ("C - baseline", "C", "baseline"), ("L - baseline", "L", "baseline")):
        g = w[a] - w[b]
        lo, hi = interval(g, st)
        out[name] = [round(float(g.mean()), 4), round(lo, 4), round(hi, 4)]
    out["bar 1"] = "passes" if out["C - L"][0] >= 0.01 and out["C - baseline"][0] >= 0.01 else "fails"
    the19 = w.index.intersection(study_fires())
    out["the 19's windy (not gated)"] = {"fires": len(the19), **{arm: round(float(w.loc[the19, arm].mean()), 4) for arm in ("baseline", "L", "C")}}
    out["western (not gated)"] = {"fires": int((w.set == "west").sum()), **{arm: round(float(w[w.set == "west"][arm].mean()), 4) for arm in ("baseline", "L", "C")},
                                  "area baseline": round(float(np.exp(w[w.set == "west"].baseline_area.mean())), 3)}
    area = {arm: float(np.exp(w[f"{arm}_area"].mean())) for arm in ("baseline", "C")}
    out["area"] = {k: round(v, 3) for k, v in area.items()}
    out["bar 2 area"] = "passes" if 0.67 <= area["C"] <= 1.5 or abs(np.log(area["C"])) <= abs(np.log(area["baseline"])) else "fails"
    calm = sc[(sc.set == "ca") & ~sc.windy]
    out["calm California"] = {"fires": len(calm), "baseline": round(float(calm.baseline.mean()), 4), "C": round(float(calm.C.mean()), 4)}
    out["bar 2 calm"] = "passes" if calm.C.mean() >= calm.baseline.mean() - 0.01 else "fails"
    g = grid()
    over = lambda i: " ".join(f"{k}={v:.4f}" for k, v in g[i].items())  # noqa: E731
    back = " back=1" if law == "rothermel" else ""
    out["wind gate, run"] = f"FLAMELENGTH_FIT=fit5 python -m flamelength.sanity wind {law}-all{back} {over(chosen[('none', 'C')])}"
    out["GOES, run"] = f"FLAMELENGTH_FIT=fit5 python -m flamelength.fit timing {law} all{back} {over(chosen[('southern california', 'C')])}"
    sc.to_csv(OUT / f"scores-{law}.csv")
    (OUT / f"bars-{law}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "time":
        timing()
    elif a[0] == "search":
        search(a[1], [int(x) for x in a[2].split(",")] if len(a) > 2 else None)
    elif a[0] == "signal":
        signal()
    elif a[0] == "report":
        report(a[1])
    elif a[0] == "final":
        final(a[1])
    elif a[0] == "bars":
        bars(a[1])
    elif a[0] == "free":
        assert a[2] in ("on", "off"), __doc__
        free(a[1], a[2])
