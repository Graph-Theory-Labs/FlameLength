"""The refit with the West (docs/experiments.md): fit5's search on California's fit fires and the West's,
with dry fields burning, on fires that pass a start and map check, its picks left out by place and storm.

    FLAMELENGTH_FIT=fit6 python -m flamelength.fit6 check [final]         the start and map check: fit6/fires.csv;
                                                                          `final` once the build is done
    FLAMELENGTH_FIT=fit6 python -m flamelength.fit6 pool <first> <second> the pools, a fire at a time, resuming;
                                                                          the first runs while the build does
    FLAMELENGTH_FIT=fit6 python -m flamelength.fit6 settle                each pick's finalists with 8 members, resuming
    FLAMELENGTH_FIT=fit6 python -m flamelength.fit6 report                the picks: chosen.json and folds.json
    FLAMELENGTH_FIT=fit6 python -m flamelength.fit6 final <law>           the picks on the scored fires, no runaway stop
    FLAMELENGTH_FIT=fit6 python -m flamelength.fit6 bars <law>            bar 1 and bar 2's scored parts

The search is fit5's, from fit.py: the same box with backing held on, as in every fit after fit5; first pools drawn as a Latin
hypercube before anything is scored; racing on 24 fires outside the 19; second pools about the first's best on the fires outside the
19; and 8 members on fresh seeds for each pick's finalists. What changes is the fires and the folds:
- the fires are California's fit fires and the western candidates that passed the GOES check with fuels, crops and HRRR, less those
  failing the start and map check (`check`), with the 19 kept whole for continuity;
- dry fields burn (inputs.dry);
- a pick is made for each place, leaving out its fires and every fire that could share a storm with them (windy.training), for each
  of the 19's and the town's windstorms, leaving out every fire in the same storm (windy.storms), and with nothing left out.
A fit this size can't hold its fires on the GPU at once, so it runs a fire at a time, every setting waiting for that fire in turn.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

assert os.environ.get("FLAMELENGTH_FIT") == "fit6", "run with FLAMELENGTH_FIT=fit6"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .common import ENGINE  # noqa: E402
from .core import Loaded  # noqa: E402
from .fit import FINALISTS, FIRST, LAW, MEMBERS, OUT, POOL, POOL_MEMBERS, RACE_AFTER, RACE_FIRES, RUNAWAY, RUNAWAY_FLOOR, SECOND_POOLS, SEED, SETTLED, SETTLED_SEED, complete, draw, groups  # noqa: E402
from .graph import town_fires  # noqa: E402
from .inputs import load, study_fires  # noqa: E402
from .scoring import per_fire, score_maps  # noqa: E402
from .windy import WEST, storms, table, training  # noqa: E402

FIRES = OUT / "fires.csv"
FOLDS = OUT / "folds.json"
RACE = OUT / "race.json"  # the race fires, fixed when the first pools start
SETTLED_SET = OUT / "fires-final"  # written by `check final` once every candidate is built or given up: the second pools wait for it
BUILT_FOR_S = 60  # a fire counts as built once its dry fields have sat this long, so a file still being written isn't read
RECHECK_S = 300  # while the build runs, how often the first pools look for newly built fires
START_KM = 1.0  # the first map's nearest cell more than this from the run's start: the fire grew from somewhere else
FLAT = 0.95  # two or more maps, the smallest at least this share of the largest: the maps carry no growth
SCORE_SEED = 4001.0  # the conditioning experiment's seed, so the fold picks are scored on the members fit5's baseline ran
FIT5 = {"wind": 0.448, "rothermel": 0.450}  # fit5 on the 19, left out by windstorm (Rothermel with backing on)


def folder(where: str):
    return (WEST if where == "west" else ENGINE) / "inputs"


def check(quiet: bool = False) -> None:
    """Every candidate's start and maps, and whether it's in the fit: built, and passing the check unless it's one of the 19."""
    d = table(calm=True)
    the19 = set(study_fires())
    rows = []
    for fire, r in d.iterrows():
        f = folder(r.set)
        built = all((f / f"{fire}{x}").exists() for x in (".npz", ".road.npy", ".dry.npz"))
        built = built and time.time() - (f / f"{fire}.dry.npz").stat().st_mtime > BUILT_FOR_S
        row = {"fire": fire, "built": built}
        if built:
            z = np.load(f / f"{fire}.npz")
            ny, nx = z["codes"].shape
            maps = [np.unpackbits(c, count=ny * nx).reshape(ny, nx) for c in z["map_cells"]]
            ii, jj = np.nonzero(maps[0])
            row["start_km"] = float(np.min(np.hypot(ii - int(z["i0"]), jj - int(z["j0"])))) * float(z["cell"]) / 1000 if len(ii) else np.nan
            a = np.array([m.sum() for m in maps], float)
            row["maps"] = len(a)
            row["flat"] = bool(len(a) >= 2 and a.min() >= FLAT * a.max())
        rows.append(row)
    c = pd.DataFrame(rows).set_index("fire")
    out = d.join(c)
    out["the19"] = out.index.isin(the19)
    out["passes"] = out.built & (out.start_km <= START_KM) & ~out.flat.fillna(True).astype(bool)
    out["fit"] = out.built & (out.passes | out.the19)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(FIRES)
    if quiet:
        return
    t = out.assign(far=out.start_km > START_KM).groupby("set").agg(candidates=("built", "size"), built=("built", "sum"), start_far=("far", "sum"),
                                                                   flat=("flat", lambda x: int(x.fillna(False).astype(bool).sum())), fit=("fit", "sum"),
                                                                   windy_in_fit=("windy", lambda x: int((x & out.loc[x.index, "fit"]).sum())))
    print(t.to_string())
    print("the 19 kept though they fail:", ", ".join(out.index[out.the19 & ~out.passes]) or "none")


def fit_set() -> pd.DataFrame:
    d = pd.read_csv(FIRES, index_col="fire", parse_dates=["t"])
    d = d[d.fit]
    assert d.built.all()
    return d


def open_one(fire: str, where: str, dry_fields: bool | None = None) -> tuple[Loaded, list]:
    f, maps = load(fire, folder(where), dry_fields)
    assert f.road is not None and maps, fire
    return Loaded(f, gaps=True), maps


def run(g: Loaded, maps: list, setting: dict, members: int, runaway: bool) -> dict:
    stop = min(48.0, max(h for h, _ in maps) + 1.0)
    cap = max(RUNAWAY * max(int(m.sum()) for _, m in maps), RUNAWAY_FLOOR) if runaway else 0
    out = g.run([{**setting, "seed": setting["seed"] + j} for j in range(members)], hours=stop, max_cells=cap)
    T = out["T"][0] if members == 1 else np.median(out["T"], axis=0)
    return {**per_fire(score_maps(T, maps)), "wall": out["wall"]}


def done_in(path) -> set:
    if not path.exists():
        return set()
    x = pd.read_csv(path, usecols=["law", "k", "fire"])
    return set(zip(x.law, x.k, x.fire))


def sweep(d: pd.DataFrame, todo: list[tuple[str, int]], fires: list[str], path, members: int, seed_of, tag: str) -> None:
    """Every setting in `todo` on every fire in `fires`, a fire at a time, adding each fire's rows to `path` so it can stop and resume."""
    done = done_in(path)
    draws = {p: draw(p, max(k for q, k in todo if q == p) + 1) for p in {p for p, _ in todo}}
    t0 = time.time()
    for n, fire in enumerate(fires, 1):
        left = [(p, k) for p, k in todo if (p, k, fire) not in done]
        if not left:
            continue
        g, maps = open_one(fire, d.set[fire])
        rows = []
        with g:
            for p, k in left:
                rows.append({"law": p, "k": k, "fire": fire, **run(g, maps, complete(p, draws[p][k], seed=seed_of(k)), members, runaway=True)})
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"{tag} {n}/{len(fires)} {fire}: {len(left)} settings, {time.time() - t0:.0f}s so far", flush=True)


def race_fires() -> list[str]:
    """The 24 race fires, drawn once and read back after. They're drawn from the fires built and passing the check when the first pools
    start, so the GPU needn't wait for the build. The fires built first are the West's windy ones and the
    register's earlier years, so the draw keeps the whole candidate set's mix: each of California and the West, windy and calm, gets
    its share of the 24 by largest remainder, and fires are drawn within it as fit.pool draws them."""
    if RACE.exists():
        return json.loads(RACE.read_text())
    the19 = set(study_fires())
    every = table(calm=True)
    every = every[~every.index.isin(the19)]
    d = fit_set()
    ready = d[~d.index.isin(the19)]
    share = every.groupby(["set", "windy"]).size() * RACE_FIRES / len(every)
    n = np.floor(share).astype(int)
    n.loc[(share - n).sort_values(ascending=False).index[: RACE_FIRES - int(n.sum())]] += 1
    rng = np.random.default_rng(SEED)
    race = []
    for (s, w), k in n.items():
        pool_ = ready.index[(ready.set == s) & (ready.windy == w)].tolist()
        assert len(pool_) >= k, (s, w, len(pool_), k)
        race += list(rng.permutation(pool_)[:k])
    RACE.write_text(json.dumps(race, indent=1))
    print("race fires by set and wind:", n.to_dict(), flush=True)
    return race


def survivors(laws: tuple, n: int, race: list[str]) -> list[tuple[str, int]]:
    """Racing: in order, a setting is dropped when, after RACE_AFTER, its race mean is below the median of those before it."""
    x = pd.read_csv(POOL)
    means = x[x.fire.isin(race)].groupby(["law", "k"]).sorensen.mean()
    keep = []
    for p in laws:
        so_far = []
        for k in range(n):
            m = means[(p, k)]
            if not (len(so_far) >= RACE_AFTER and m < np.median(so_far)):
                keep.append((p, k))
            so_far.append(m)
    return keep


def pool(n_first: int, n_second: int) -> None:
    """fit5's pools: each on the race fires first, then the settings that survive the race on the rest. Racing reads the settings in
    order, as fit.pool does, so the same race means give the same survivors. The first pools' survivors run on fires as the build
    finishes them; the second pools are drawn from the first's results on every fire, so they wait for `check final`."""
    check(quiet=True)
    race = race_fires()
    print(len(fit_set()), "fires in the fit so far;", len(race), "race fires", flush=True)
    for laws, n in ((FIRST, n_first), (SECOND_POOLS, n_second)):
        todo = [(p, k) for k in range(n) for p in laws]
        d = fit_set()
        sweep(d, todo, race, POOL, POOL_MEMBERS, lambda k: float(1 + k), f"race {'/'.join(laws)}")
        keep = survivors(laws, n, race)
        print(f"{len(keep)} of {len(todo)} survive the race", flush=True)
        while True:
            final = SETTLED_SET.exists()
            if not final:
                check(quiet=True)
            d = fit_set()
            sweep(d, keep, [f for f in d.index if f not in race], POOL, POOL_MEMBERS, lambda k: float(1 + k), f"rest {'/'.join(laws)}")
            if final:
                break
            print(f"waiting for the build: {len(d)} fires in the fit so far", flush=True)
            time.sleep(RECHECK_S)


def targets(d: pd.DataFrame) -> dict[str, list[str]]:
    """The training fires for each pick: each place left out with every fire that could share a storm with it, each of the 19's and the
    town's windstorms left out with every fire in the same storm, and nothing left out."""
    out = {f"place:{p}": t for p, t in training(d).items()}
    st = storms(d)
    grp = groups(sorted(d.index))
    for g in sorted({grp[f] for f in [*study_fires(), *town_fires()] if f in grp}):
        blocks = {st[f] for f in d.index if grp[f] == g}
        out[f"storm:{g}"] = [f for f in d.index if st[f] not in blocks]
    out["None"] = list(d.index)
    return out


def wide(x: pd.DataFrame, law: str) -> pd.DataFrame:
    return x[x.law.map(LAW) == law].pivot(index=["law", "k"], columns="fire", values="sorensen").dropna()


def settle() -> None:
    d = fit_set()
    x = pd.read_csv(POOL)
    tg = targets(d)
    keep = set()
    for law in ("wind", "rothermel"):
        w = wide(x, law)
        for name, fires in tg.items():
            keep |= set(w[fires].mean(axis=1).nlargest(FINALISTS).index)
    keep = sorted(keep, key=lambda pk: (pk[1], pk[0]))
    print(len(keep), "finalists", flush=True)
    sweep(d, keep, list(d.index), SETTLED, MEMBERS, lambda k: float(SETTLED_SEED + k), "settle")


def picks() -> dict:
    """Each target's pick by law: its finalists named by the pool, chosen by the settled scores on its training fires."""
    d = fit_set()
    x, s = pd.read_csv(POOL), pd.read_csv(SETTLED)
    out = {}
    for law in ("wind", "rothermel"):
        first, settled = wide(x, law), wide(s, law)
        for name, fires in targets(d).items():
            fin = first[fires].mean(axis=1).nlargest(FINALISTS).index
            p, k = settled.reindex(fin).dropna()[fires].mean(axis=1).idxmax()
            out.setdefault(law, {})[name] = [p, int(k)]
    return out


def report() -> None:
    d = fit_set()
    pk = picks()
    s = pd.read_csv(SETTLED).set_index(["law", "k", "fire"]).sorensen
    grp = groups(sorted(d.index))
    chosen, folds = {}, {}
    for law, by in pk.items():
        chosen[f"{law}-all"] = {name.split(":", 1)[1] if name != "None" else "None": v for name, v in by.items() if not name.startswith("place:")}
        folds[law] = {name.split(":", 1)[1]: v for name, v in by.items() if name.startswith("place:")}
        the19 = [s[(*by[f"storm:{grp[f]}"], f)] for f in study_fires()]
        windy = d.index[d.windy]
        fold = [s[(*by[f"place:{d.place[f]}"], f)] for f in windy]
        print(f"{law} (8 members, runaway stop on): the 19 left out by storm {np.mean(the19):.3f}; windy fires left out by place {np.mean(fold):.3f} on {len(windy)}")
        for place, (p, k) in folds[law].items():
            print(f"   {place:22s} {p} {k}")
    (OUT / "chosen.json").write_text(json.dumps(chosen, indent=1))
    FOLDS.write_text(json.dumps(folds, indent=1))


def fit5_settings(law: str) -> dict:
    """fit5's setting for each scored fire, as the conditioning experiment ran it, from a process that reads fit5's draws. The package
    carries a copy of both files, as data/settings/fit5-<law>.json."""
    path = OUT / f"fit5-settings-{law}.json"
    if not path.exists():
        code = ("import json, sys; from flamelength.condition import base; from flamelength.windy import table; "
                f"print(json.dumps(base('{law}', table())))")
        out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "FLAMELENGTH_FIT": "fit5"}, capture_output=True, text=True, check=True)
        path.write_text(out.stdout.strip().splitlines()[-1])
    return json.loads(path.read_text())


def final(law: str) -> None:
    """The fold picks on the windy and calm California fires in the fit, with the conditioning experiment's seed and no runaway stop, beside fit5's on dry
    fields; and the 19 under the picks made without their storm, on the settled seeds, as fit.final scores fit5's."""
    d = fit_set()
    folds = json.loads(FOLDS.read_text())[law]
    chosen = json.loads((OUT / "chosen.json").read_text())[f"{law}-all"]
    grp = groups(sorted(d.index))
    f5 = fit5_settings(law)
    path = OUT / f"final-{law}.csv"
    done = set(pd.read_csv(path).apply(lambda r: (r.fire, r.run), axis=1)) if path.exists() else set()
    scored = [f for f in d.index if d.windy[f] or d.set[f] == "ca"]
    for n, fire in enumerate(scored, 1):
        jobs = []
        p, k = folds[d.place[fire]]
        jobs.append(("fit6", {**complete(p, draw(p, k + 1)[k]), "seed": SCORE_SEED}, None))
        if fire in f5:
            jobs.append(("fit5-dry", {**f5[fire], "seed": SCORE_SEED}, True))
        if fire in study_fires():
            p, k = chosen[grp[fire]]
            jobs.append(("fit6-the19", complete(p, draw(p, k + 1)[k], seed=float(SETTLED_SEED + k)), None))
        jobs = [j for j in jobs if (fire, j[0]) not in done]
        if not jobs:
            continue
        rows = []
        for name, s, dry_fields in jobs:
            g, maps = open_one(fire, d.set[fire], dry_fields)
            with g:
                rows.append({"fire": fire, "run": name, **run(g, maps, s, MEMBERS, runaway=False)})
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"final {law} {n}/{len(scored)} {fire}", flush=True)


def interval(x: pd.Series, storm: pd.Series, n: int = 4000) -> tuple[float, float]:
    """A 90 % interval for x's mean, resampling whole storms (seeded)."""
    rng = np.random.default_rng(20261111)
    by = x.groupby(storm.reindex(x.index))
    s, c = by.sum().to_numpy(), by.size().to_numpy()
    k = rng.integers(0, len(s), size=(n, len(s)))
    means = s[k].sum(axis=1) / c[k].sum(axis=1)
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def bars(law: str) -> None:
    d = fit_set()
    f = pd.read_csv(OUT / f"final-{law}.csv").pivot(index="fire", columns="run")
    base = pd.read_csv(ENGINE / "step4" / f"free-{law}-holdon.csv").set_index("fire")  # fit5 as it stands: the conditioning experiment's baseline with no runaway stop (condition.py free)
    st = storms(d)
    w = d.index[d.windy]
    out = {"law": law, "windy fires": len(w), "storms": int(st[w].nunique())}
    six, five = f[("sorensen", "fit6")].reindex(w), base.sorensen.reindex(w)
    g = six - five
    lo, hi = interval(g, st)
    out["windy: fit6, fit5"] = [round(float(six.mean()), 4), round(float(five.mean()), 4)]
    out["windy: gain, 90 % interval"] = [round(float(g.mean()), 4), round(lo, 4), round(hi, 4)]
    out["bar 1"] = "passes" if g.mean() >= 0.02 and lo > 0 else "fails"
    for part in ("ca", "west"):
        m = d.set[w] == part
        out[f"windy {part}: fit6, fit5, fires"] = [round(float(six[m].mean()), 4), round(float(five[m].mean()), 4), int(m.sum())]
    out["windy: fit5 on dry fields"] = round(float(f[("sorensen", "fit5-dry")].reindex(w).mean()), 4)
    a6, a5 = float(np.exp(f[("log_area", "fit6")].reindex(w).mean())), float(np.exp(base.log_area.reindex(w).mean()))
    out["windy area: fit6, fit5"] = [round(a6, 3), round(a5, 3)]
    out["bar 2 area"] = "passes" if 0.67 <= a6 <= 1.5 or abs(np.log(a6)) <= abs(np.log(a5)) else "fails"
    the19 = f[("sorensen", "fit6-the19")].reindex(study_fires())
    out["the 19 left out by storm: fit6, fit5"] = [round(float(the19.mean()), 4), FIT5[law]]
    out["bar 2 the 19"] = "passes" if the19.mean() >= FIT5[law] - 0.01 else "fails"
    calm = d.index[(d.set == "ca") & ~d.windy]
    c6, c5 = f[("sorensen", "fit6")].reindex(calm), base.sorensen.reindex(calm)
    out["calm California: fit6, fit5, fires"] = [round(float(c6.mean()), 4), round(float(c5.mean()), 4), len(calm)]
    out["bar 2 calm"] = "passes" if c6.mean() >= c5.mean() - 0.01 else "fails"
    out["wind gate, run"] = f"FLAMELENGTH_FIT=fit6 python -m flamelength.sanity wind {law}-all"
    out["GOES, run"] = f"FLAMELENGTH_FIT=fit6 python -m flamelength.fit timing {law} all"
    (OUT / f"bars-{law}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "check":
        check()
        if a[1:] == ["final"]:
            SETTLED_SET.write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    elif a[0] == "pool":
        pool(int(a[1]), int(a[2]))
    elif a[0] == "settle":
        settle()
    elif a[0] == "report":
        report()
    elif a[0] == "final":
        final(a[1])
    elif a[0] == "bars":
        bars(a[1])
