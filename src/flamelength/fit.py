"""Fit the core's shared numbers with whole windstorms left out, and let the left-out score pick the spread law.

    python -m flamelength.fit pool <settings> [pools]     score settings on every fit fire, resuming
    python -m flamelength.fit settle                      score each windstorm's finalists with 8 members, resuming
    python -m flamelength.fit report                      the left-out score so far, by law and training set
    python -m flamelength.fit final <law> <train>         the winner, rescored without the runaway stop
    python -m flamelength.fit timing <law> <train>        the winner against GOES, with flame lengths

The first pools are Latin hypercubes, drawn before anything is scored, so their settings can't have learned from any fire. The
second pools sample about the first's best settings on the fires outside the 19, so the 19 can't have steered them. Each windstorm's
fires are then scored by the setting best on the other windstorms' fires. A windstorm here joins the study's grouping and the
register's, so fires linked by either leave together. Two training sets are compared: all 83 fires, and the study's 23 alone,
because the new fires are much calmer than the fires being scored. The law "any" lets each windstorm's choice of law be made
without it too.

A member's luck moves a setting's mean on the 19 by about 0.01, as much as the best settings differ by. So the pick is made in two
steps, both without the windstorm: the pool's few members name the finalists, and 8 members on fresh seeds choose among them.

This fits spread and holding together, so its rates can rise now something stops a fire. An earlier fit, without holding, kept its
results in fire-engine/fit/. Each fit keeps its own files in fire-engine/<fit>/ under the data root.

FLAMELENGTH_FIT names the fit: fit3 (the default) is the first fit with holding, which town_fit.py reads. fit4 is the same search
with thin strips of non-fuel as gaps a front crosses (core.gap_codes), and one more number, GAP, their share of the neighbouring
fuel's rate: without them, more wind could give a smaller fire (docs/experiments.md, "Thin fuel breaks").
fit5 is fit4's search with the flank fix: FBP's shape curves and a flank that never slows as the wind rises, both fixed on, and one
more number, back, a switch for backing at the no-wind rate (docs/experiments.md, "Flank spread").
Every fit after fit5 holds back on rather than drawing it.

`final` and `timing` take name=value overrides on the chosen settings, written to files tagged with them, so a pick can be
rescored with one number changed without touching the fit's own results.

The ELMFIRE numbers printed beside the fit's are stored results, read from the packaged benchmark or written here as the study
found them (settings.ELMFIRE says which ELMFIRE). Nothing here runs ELMFIRE.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import qmc

from .common import BENCHMARK, ENGINE, REGISTER, S
from .core import Loaded, full
from .graph import town_fires
from .inputs import everything, load, study_fires
from .scoring import flame_length, gain_interval, per_fire, score_maps

FIT = os.environ.get("FLAMELENGTH_FIT", "fit3")
OUT = ENGINE / FIT
GAPS = FIT != "fit3"  # every fit after fit3 crosses thin gaps
FLANK = FIT not in ("fit3", "fit4")  # and every fit after the gap refit has the flank fix
BACK = FLANK and FIT != "fit5"  # and every one after that holds backing to the no-wind rate, which fit5 drew
POOL = OUT / "pool.csv"
SECOND = OUT / "second.json"
SETTLED = OUT / "settled.csv"
POOL_MEMBERS = 4  # a median, like the 8 it stands in for: with holding, one member can be caught whole where the median isn't
# A setting first runs on this many of the fires outside the 19, and stops there if it's below the median of its law's so far. The 19 play
# no part, so they can't steer which settings survive. Over runs take the longest and can't win.
RACE_FIRES = 24
RACE_AFTER = 8
FINALISTS = 8
MEMBERS = 8
SEED = 20261104
# The settled scores' seeds start here, so a setting's lucky pool members aren't among its 8.
SETTLED_SEED = 1001
EMBERS = {"ember_rate": (0.003, 0.3, True), "ember_dist": (1.0, 30.0, True), "ember_pign": (0.2, 1.0, False)}
# Crews at full strength hold a quiet stretch in about 20 minutes to 20 hours. Hand tools fail at about 1.2 m of flame and machines at 3.4 m (NWCG's hauling chart), which
# the flame limits bracket. Large distance and wind limits are close to ignoring them.
HOLD = {"hold_rate": (0.05, 5.0, True), "hold_t0": (0.0, 18.0, False), "hold_ramp": (0.0, 24.0, False), "hold_l": (0.5, 10.0, True),
        "hold_d": (200.0, 10000.0, True), "hold_w": (2.0, 50.0, True), "hold_sd": (0.0, 2.0, False)}
COMMON = {"lb": (0.3, 2.0, True), "crown_ros": (0.3, 2.0, True), "ORCHARD": (0.05, 1.0, True), **EMBERS, **HOLD}
if GAPS:  # from a gap that barely slows a front to one that holds it to a twentieth of its neighbour's rate; above 1 it would speed it
    COMMON["GAP"] = (0.05, 1.0, True)
if FLANK and not BACK:  # a switch the engine reads as on at 0.5 or more, so the hypercube draws it like any other number
    COMMON["back"] = (0.0, 1.0, False)
SPACES = {
    "rothermel": {"GR": (0.25, 6.0, True), "GS": (0.25, 6.0, True), "SH": (0.25, 6.0, True), "TU": (0.25, 6.0, True), "TL": (0.25, 6.0, True),
                  "wind": (0.6, 1.4, False), "moist": (0.7, 1.4, False), **COMMON},
    "wind": {"lin_GR": (0.04, 1.5, True), "lin_GS": (0.03, 1.2, True), "lin_SH": (0.02, 0.9, True), "lin_TU": (0.01, 0.6, True), "lin_TL": (0.005, 0.45, True),
             "lin_p": (0.6, 2.2, False), "lin_q": (0.02, 0.15, False), "lin_h": (-0.3, 0.5, False), "base": (0.3, 3.0, True), **COMMON},
}
FIRST = ("rothermel", "wind")
SECOND_POOLS = ("rothermel2", "wind2")
SEEDS = {law: k for k, law in enumerate(FIRST + SECOND_POOLS)}
LAW = {"rothermel": "rothermel", "wind": "wind", "rothermel2": "rothermel", "wind2": "wind"}
FIXED = {"rothermel": {"law": 1.0}, "wind": {"law": 0.0}}
FIX = {"shape": 1.0, "flank": 1.0, **({"back": 1.0} if BACK else {})} if FLANK else {}
# The second pools sample about the first pool's best settings on the fires outside the 19, in the first box's units: where those
# settings disagree the spread stays about a uniform's, so nothing narrows by chance. A number may pass its first limits by half the
# box, unless they mark what's physically allowed or a wind or moisture error larger than is plausible.
SECOND_TOP = 12
SHUT = ("wind", "moist", "ember_pign", "ORCHARD", "hold_t0", "hold_ramp", "hold_sd", "GAP", "back")
BASE_GROUPS = ("GR", "GS", "SH", "TU", "TL", "SB")
# In the pool, a run stops at this many times the fire's largest map: its overlap on later maps can't pass 2 / (1 + 6) = 0.29 by then.
RUNAWAY = 6
RUNAWAY_FLOOR = 20000


def second_shapes() -> dict:
    """Each second pool's numbers as [lo, hi, log, mean, spread, least, most], the last four in units of lo to hi. Written once so
    their draws stay put."""
    if SECOND.exists():
        return json.loads(SECOND.read_text())
    d = pd.read_csv(POOL)
    test = study_fires()
    out = {}
    for law in FIRST:
        wide = d[d.law == law].pivot(index="k", columns="fire", values="sorensen").dropna()
        top = pd.DataFrame(draw(law, int(wide.index.max()) + 1)).loc[wide.drop(columns=test).mean(axis=1).nlargest(SECOND_TOP).index]  # racing leaves gaps in k
        shape = {}
        for key, (lo, hi, log) in SPACES[law].items():
            x = (np.log(top[key]) - np.log(lo)) / (np.log(hi) - np.log(lo)) if log else (top[key] - lo) / (hi - lo)
            shape[key] = [lo, hi, log, float(x.mean()), float(x.std()), *((0.0, 1.0) if key in SHUT else (-0.5, 1.5))]
        out[law + "2"] = shape
    SECOND.write_text(json.dumps(out, indent=1))
    return out


def draw(law: str, n: int) -> list[dict]:
    """n settings for this law, the same ones whatever n is run first: a Latin hypercube of the largest size used, read in order."""
    shapes = {k: [*v, None] for k, v in SPACES[law].items()} if law in SPACES else second_shapes()[law]
    u = qmc.LatinHypercube(d=len(shapes), seed=SEED + SEEDS[law]).random(1024)[:n]
    out = []
    for row in u:
        s = {}
        for x, (k, (lo, hi, log, *about)) in zip(row, shapes.items()):
            if about[0] is not None:
                mean, spread, least, most = about
                x = np.clip(mean + spread * ndtri(x), least, most)
            s[k] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))) if log else float(lo + x * (hi - lo))
        out.append(s)
    return out


def complete(law: str, s: dict, seed: float = 1.0) -> dict:
    """A setting from the space, as the engine wants it."""
    s = dict(s)
    base = s.pop("base", None)
    if base is not None:
        s.update({g: base for g in BASE_GROUPS})
    return full(**FIXED[LAW[law]], **FIX, **s, seed=seed)


def score_on(handles: dict, setting: dict, fires: list[str], members: int = 1, runaway: bool = True) -> list[dict]:
    rows = []
    for fire in fires:
        g, maps = handles[fire]
        stop = min(48.0, max(h for h, _ in maps) + 1.0)
        cap = max(RUNAWAY * max(int(m.sum()) for _, m in maps), RUNAWAY_FLOOR) if runaway else 0
        out = g.run([{**setting, "seed": setting["seed"] + k} for k in range(members)], hours=stop, max_cells=cap)
        T = out["T"][0] if members == 1 else np.median(out["T"], axis=0)
        rows.append({"fire": fire, **per_fire(score_maps(T, maps)), "wall": out["wall"]})
    return rows


def open_fires(fires: list[str]) -> dict:
    handles = {}
    for fire in fires:
        f, maps = load(fire)
        assert f.road is not None, f"{fire} has no road grid: inputs.py roads"
        if maps:
            handles[fire] = (Loaded(f, gaps=GAPS), maps)
    return handles


def pool(n: int, laws: tuple[str, ...] = FIRST) -> None:
    """Score the settings, a pool at a time in turn, adding to the file so it can stop and resume."""
    OUT.mkdir(parents=True, exist_ok=True)
    handles = open_fires(everything())
    fires = list(handles)
    print(len(fires), "fires open", flush=True)
    outside = [f for f in fires if f not in study_fires()]
    race = list(np.random.default_rng(SEED).permutation(outside)[:RACE_FIRES])
    rest = [f for f in fires if f not in race]
    done, raced = set(), {}
    if POOL.exists():
        d = pd.read_csv(POOL, usecols=["law", "k", "fire", "sorensen"])
        done = set(zip(d.law, d.k))
        for (law, _), m in d[d.fire.isin(race)].groupby(["law", "k"]).sorensen.mean().items():
            raced.setdefault(law, []).append(m)
    draws = {law: draw(law, n) for law in laws}
    for k in range(n):
        for law in laws:
            if (law, k) in done:
                continue
            t = time.time()
            setting = complete(law, draws[law][k], seed=float(1 + k))
            rows = pd.DataFrame(score_on(handles, setting, race, members=POOL_MEMBERS))
            so_far = raced.setdefault(law, [])
            mean = rows.sorensen.mean()
            dropped = len(so_far) >= RACE_AFTER and mean < np.median(so_far)
            so_far.append(mean)
            if not dropped:
                rows = pd.concat([rows, pd.DataFrame(score_on(handles, setting, rest, members=POOL_MEMBERS))], ignore_index=True)
            rows.insert(0, "k", k)
            rows.insert(0, "law", law)
            rows.to_csv(POOL, mode="a", header=not POOL.exists(), index=False)
            print(law, k, f"{'dropped at ' if dropped else 'mean '}{rows.sorensen.mean():.3f}, area {np.exp(rows.log_area.mean()):.2f}x, {time.time() - t:.0f}s", flush=True)


def groups(fires: list[str]) -> dict[str, str]:
    """Each fire's windstorm group: fires sharing the study's storm or the register's are joined, directly or through another."""
    reg = pd.read_parquet(REGISTER).set_index("fire").storm
    study = pd.read_csv(BENCHMARK).set_index("fire").storm
    parent = {f: f for f in fires}

    def find(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    labels: dict[str, str] = {}
    for f in fires:
        for label in (f"study:{study[f]}" if f in study.index else None, f"reg:{reg[f]}" if f in reg.index else None):
            if label is None:
                continue
            if label in labels:
                parent[find(f)] = find(labels[label])
            else:
                labels[label] = f
    return {f: find(f) for f in fires}


def on_training(scores: pd.DataFrame, train: str, grp: dict[str, str], g: str | None) -> pd.Series:
    """Each setting's mean on the training fires outside windstorm g. `scores` has settings, by pool and number, as rows and fires as columns."""
    return scores[[f for f in scores.columns if (train == "all" or f in S.FIRES or f in S.EXAM) and grp[f] != g]].mean(axis=1)


def pick(scores: pd.DataFrame, train: str, grp: dict[str, str], g: str | None, first: pd.DataFrame | None = None) -> tuple[str, int]:
    """The setting for windstorm g: the one best on the training fires outside it. Given `first`, the pool's scores, it comes from
    that windstorm's finalists on them."""
    means = on_training(scores, train, grp, g)
    if first is not None:
        means = means.reindex(on_training(first, train, grp, g).nlargest(FINALISTS).index).dropna()
    return means.idxmax()


def left_out(scores: pd.DataFrame, train: str, grp: dict[str, str], first: pd.DataFrame | None = None) -> tuple[pd.Series, dict]:
    """The left-out overlap on the study's 19, each windstorm scored by the setting picked without it."""
    test = study_fires()
    out, chosen = pd.Series(index=test, dtype=float), {}
    for g in sorted({grp[f] for f in test}):
        here = [f for f in test if grp[f] == g]
        chosen[g] = pick(scores, train, grp, g, first)
        out[here] = scores.loc[chosen[g], here].to_numpy()
    return out, chosen


def settle() -> None:
    """Score every finalist of every law, training set and windstorm with 8 members, adding to the file so it can stop and resume.
    The one with no windstorm left out is the setting a new fire would use."""
    d = pd.read_csv(POOL)
    grp = groups(sorted(d.fire.unique()))
    keep = set()
    for law in sorted({LAW[p] for p in d.law.unique()}):
        wide = d[d.law.map(LAW) == law].pivot(index=["law", "k"], columns="fire", values="sorensen").dropna()
        for train in ("all", "study"):
            for g in [None, *sorted({grp[f] for f in [*study_fires(), *town_fires()]})]:
                keep |= set(on_training(wide, train, grp, g).nlargest(FINALISTS).index)
    if SETTLED.exists():
        s = pd.read_csv(SETTLED, usecols=["law", "k"]).drop_duplicates()
        keep -= set(zip(s.law, s.k))
    handles = open_fires(everything())
    fires = list(handles)
    print(len(keep), "finalists left", flush=True)
    for p, k in sorted(keep, key=lambda x: (x[1], x[0])):
        t = time.time()
        rows = pd.DataFrame(score_on(handles, complete(p, draw(p, k + 1)[k], seed=float(SETTLED_SEED + k)), fires, members=MEMBERS))
        rows.insert(0, "k", k)
        rows.insert(0, "law", p)
        rows.to_csv(SETTLED, mode="a", header=not SETTLED.exists(), index=False)
        print(p, k, f"mean {rows.sorensen.mean():.3f}, area {np.exp(rows.log_area.mean()):.2f}x, {time.time() - t:.0f}s", flush=True)


def table(d: pd.DataFrame, first: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """The left-out score by law and training set, from scores in `d`, with `first` naming the finalists when `d` is the settled file."""
    bench = pd.read_csv(BENCHMARK).set_index("fire")
    grp = groups(sorted(d.fire.unique()))
    test = study_fires()
    rows, picks = [], {}
    for law in [*sorted({LAW[p] for p in d.law.unique()}), "any"]:
        w = d if law == "any" else d[d.law.map(LAW) == law]
        wide = w.pivot(index=["law", "k"], columns="fire", values="sorensen").dropna()
        early = w.pivot(index=["law", "k"], columns="fire", values="early").reindex(wide.index)
        area = w.pivot(index=["law", "k"], columns="fire", values="log_area").reindex(wide.index)
        one = None
        if first is not None:
            one = (first if law == "any" else first[first.law.map(LAW) == law]).pivot(index=["law", "k"], columns="fire", values="sorensen").dropna()
        for train in ("all", "study"):
            scored, chosen = left_out(wide, train, grp, one)
            gain = scored - bench.overlap_left_out.reindex(test)
            lo, hi = gain_interval(gain, bench.storm.reindex(test))
            picked = pd.Series({f: chosen[grp[f]] for f in test})
            e = pd.Series({f: early.loc[picked[f], f] for f in test})
            a = pd.Series({f: area.loc[picked[f], f] for f in test})
            rows.append({"law": law, "train": train, "settings": len(wide), "left_out": scored.mean(), "early": e.mean(), "area": float(np.exp(a.mean())),
                         "gain": gain.mean(), "gain_lo": lo, "gain_hi": hi, "won": int((gain > 0.01).sum()), "lost_big": int((gain < -0.03).sum()),
                         "best_in_hindsight": wide[test].mean(axis=1).max()})
            # The town's fires outside the 19 need a pick without their windstorm too, and "None", with nothing left out, is what a new fire would use.
            also = {g: pick(wide, train, grp, g, one) for g in [None, *{grp[f] for f in town_fires()} - set(chosen)]}
            picks[f"{law}-{train}"] = {str(g): [p, int(k)] for g, (p, k) in {**chosen, **also}.items()}
            by = pd.DataFrame({"left_out": scored, "elmfire": bench.overlap_left_out.reindex(test), "gain": gain}).round(3)
            by.to_csv(OUT / f"left-out-{law}-{train}.csv")
    return pd.DataFrame(rows).round(3), picks


def report() -> None:
    d = pd.read_csv(POOL)
    grp = groups(sorted(d.fire.unique()))
    print(len({grp[f] for f in study_fires()}), "windstorms among the 19;", len(set(grp.values())), "among all")
    t, picks = table(d)
    print(f"{POOL_MEMBERS} members, as pooled:")
    print(t.to_string(index=False))
    if SETTLED.exists():
        t, picks = table(pd.read_csv(SETTLED), d)
        print("Finalists, by 8 members:")
        print(t.to_string(index=False))
    print("ELMFIRE: left out 0.393, early 0.38, area 2.01x")
    (OUT / "chosen.json").write_text(json.dumps(picks, indent=1))


def tagged(over: dict) -> str:
    """The overrides as a file-name tag, after checking each names a setting."""
    assert set(over) <= set(full()), f"not a setting: {set(over) - set(full())}"
    return "".join(f"-{k}{v:g}" for k, v in over.items())


def final(law: str, train: str, over: dict | None = None) -> None:
    """The picks, rescored without the runaway stop, each windstorm's fires run under the setting chosen without them."""
    over = over or {}
    picks = json.loads((OUT / "chosen.json").read_text())[f"{law}-{train}"]
    d = pd.read_csv(POOL, usecols=["fire"]).fire.unique().tolist()
    grp = groups(sorted(d))
    test = study_fires()
    handles = open_fires(test)
    rows = []
    for fire in test:
        p, k = picks[grp[fire]]
        rows += score_on(handles, {**complete(p, draw(p, k + 1)[k], seed=float(SETTLED_SEED + k)), **over}, [fire], members=MEMBERS, runaway=False)
    t = pd.DataFrame(rows).set_index("fire")
    bench = pd.read_csv(BENCHMARK).set_index("fire")
    gain = t.sorensen - bench.overlap_left_out.reindex(t.index)
    lo, hi = gain_interval(gain, bench.storm.reindex(t.index))
    print(pd.DataFrame({"overlap": t.sorensen, "elmfire": bench.overlap_left_out.reindex(t.index), "area": np.exp(t.log_area), "early": t.early, "wall": t.wall}).round(3).sort_values("overlap").to_string())
    print(f"{law}, {train}{tagged(over)}: left out {t.sorensen.mean():.3f} (ELMFIRE 0.393), early {t.early.mean():.3f}, area {np.exp(t.log_area.mean()):.2f}x, gain {gain.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    t.to_csv(OUT / f"final-{law}-{train}{tagged(over)}.csv")


def timing(law: str, train: str, over: dict | None = None) -> None:
    """The picks against GOES, with flame lengths, each run the full 48 hours. The study's timing function takes a path, so nothing lands in its folder."""
    picks = json.loads((OUT / "chosen.json").read_text())[f"{law}-{train}"]
    grp = groups(sorted(pd.read_csv(POOL, usecols=["fire"]).fire.unique()))
    over = over or {}
    where = OUT / "arrival" / f"{law}-{train}{tagged(over)}"
    where.mkdir(parents=True, exist_ok=True)
    rows = []
    for fire, (g, _) in open_fires(study_fires()).items():
        p, k = picks[grp[fire]]
        s = {**complete(p, draw(p, k + 1)[k], seed=float(SETTLED_SEED + k)), **over}
        out = g.run([{**s, "seed": s["seed"] + j} for j in range(MEMBERS)], hours=S.MAX_HOURS, extra=True)
        T = np.median(out["T"], axis=0)
        np.save(where / f"{fire}.npy", T.astype(np.float32))
        flame = np.median(flame_length(out["ib"]), axis=0)[np.isfinite(T)]
        rows.append({"fire": fire, **(S.goes_timing(fire, str(where / fire)) or {}), "flame_median": np.median(flame) if flame.size else np.nan,
                     "flame_p99": np.percentile(flame, 99) if flame.size else np.nan})
    t = pd.DataFrame(rows).set_index("fire")
    t.to_csv(OUT / f"timing-{law}-{train}{tagged(over)}.csv")
    print(t[["pixels", "reached", "median_h", "within_3h", "flame_median", "flame_p99"]].round(2).to_string())
    print(f"{law}, {train}{tagged(over)}: GOES within 3 h {t.within_3h.median():.0%} (ELMFIRE 44 %, bar 55 %), error {t.median_h.median():+.1f} h (ELMFIRE +1.7, bar within 1), "
          f"on {t.within_3h.notna().sum()} fires; flames {t.flame_median.median():.1f} m median, {t.flame_p99.median():.1f} m at the 99th")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "pool":
        pool(int(a[1]), tuple(a[2:]) or FIRST)
    elif a[0] == "settle":
        settle()
    elif a[0] == "report":
        report()
    elif a[0] == "final":
        final(a[1], a[2], {k: float(v) for k, v in (x.split("=", 1) for x in a[3:])})
    elif a[0] == "timing":
        timing(a[1], a[2], {k: float(v) for k, v in (x.split("=", 1) for x in a[3:])})
