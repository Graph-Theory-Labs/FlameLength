"""The `flamelength` command: download the benchmark's data, run one fire, or re-score the fires that have stored scores.

    flamelength fetch        the data bundle from Zenodo, every file checked against its SHA-256 (bundle.py)
    flamelength run FIRE     one fire from its prepared inputs, under fit5's fitted setting: its arrival grid and a small summary
    flamelength score        the 19 Southern California fires and the blind exam's 4, beside their stored scores

Run and score read prepared inputs from fire-engine/inputs/ under the data root (common.py), and both run on the GPU (core.py says what that
needs). A fire runs as fit5's scores ran it: thin gaps crossed, dry fields left alone, 8 members that differ only in their seed,
and the median of their arrival grids.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, settings

GPU = ("It needs an NVIDIA card of compute capability 8.0 or newer (the RTX 30 series and the A100 onwards), its driver, and the\n"
       "CUDA toolkit's compiler nvcc on the PATH at run time: the engine is compiled the first time it runs. There is no CPU path.")
ROOT = ("It reads a fire's prepared inputs from one data root, the folder named by --data or by the FLAMELENGTH_DATA environment\n"
        "variable (./data if neither is given). A fire's inputs are fire-engine/inputs/<fire>.npz and <fire>.road.npy under it.\n"
        "The compiled engine is kept there too, in fire-engine/build/, unless FLAMELENGTH_BUILD names another folder.")
DESCRIPTION = f"FlameLength: a wildfire-spread engine for NVIDIA GPUs.\n\n{GPU}\n\n{ROOT}"
EPILOG = """examples:
  flamelength --data /path/to/data fetch
  flamelength --data /path/to/data run woolsey-2018
  flamelength --data /path/to/data score

The fitting, scoring and input-building scripts run as modules, `python -m flamelength.<module>`, and each one's docstring gives
its commands."""
RUN = f"""Run one fire from its prepared inputs and write its arrival grid and a small summary.

The fire runs under fit5's fitted setting for the spread law you name: the setting its stored score ran under if it has one, its
own fitted setting if it's one of fit5's other fires, and otherwise the setting fit5 picked with nothing left out, as for any new
fire. The members differ only in their seed, and a cell's arrival is the median of theirs.

{GPU}

{ROOT}"""
RUN_EPILOG = """It writes two files to --out:
  <fire>-<run>.npy    the arrival grid: hours after ignition on the fire's 30 m grid, float32, inf where fire never came
  <fire>-<run>.json   the setting, the area burned, the score against each mapped perimeter, and the stored score if there is one

examples:
  flamelength run woolsey-2018
  flamelength run thomas-2017 --law rothermel --out runs/
  flamelength run canyon2-2017 --hours 48 --set ember_rate=0"""
SCORE = f"""Run the 19 Southern California fires and the blind exam's 4 scored fires again, and print each fire's overlap beside its stored
score and beside ELMFIRE's.

A fire's score is the mean Sorensen overlap of the modelled and mapped burned areas over its mapped perimeters in its first 48
hours. Each fire runs under the setting its stored score ran under: one of the 19 under the setting fit5 picked without that
fire's windstorm, an exam fire under the setting picked with nothing left out.

ELMFIRE's scores are stored results and are not run again. They are from:
{textwrap.fill(settings.ELMFIRE + ".", 120, initial_indent="  ", subsequent_indent="  ")}

{GPU}

{ROOT}"""
SCORE_EPILOG = """examples:
  flamelength score
  flamelength score --law wind --fires exam --out scores.csv"""
FETCH = """Download the data bundle that `run` and `score` read: the prepared inputs of the 19 Southern California fires and the blind
exam's 4, 65 files and 0.68 GB in all. Every file is checked against the size and SHA-256 checksum the package lists for it
before it takes its place, and a file already there intact isn't downloaded again.

The files come from two Zenodo records:
  inputs   each fire's <fire>.npz and <fire>.dry.npz: CC BY 4.0 for the original work, each source's own terms for its layers
  roads    each fire's <fire>.road.npy, distances to the nearest OpenStreetMap road: ODbL 1.0, (c) OpenStreetMap contributors
bench/DATA-CREDITS.md in the repository credits every source and says what its terms allow.

They go to fire-engine/inputs/ under the data root, the folder named by --data or by the FLAMELENGTH_DATA environment variable
(./data if neither is given)."""
FETCH_EPILOG = """examples:
  flamelength fetch
  flamelength fetch woolsey-2018 thomas-2017
  flamelength --data /path/to/data fetch --check"""


def parser() -> argparse.ArgumentParser:
    raw = argparse.RawDescriptionHelpFormatter
    data = "the data root, the folder that holds fire-engine/inputs/ (default: $FLAMELENGTH_DATA, else ./data)"
    p = argparse.ArgumentParser(prog="flamelength", description=DESCRIPTION, epilog=EPILOG, formatter_class=raw)
    p.add_argument("--version", action="version", version=f"flamelength {__version__}")
    p.add_argument("--data", metavar="DIR", help=data)
    sub = p.add_subparsers(dest="command", metavar="{fetch,run,score}", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", metavar="DIR", default=argparse.SUPPRESS, help=data)

    f = sub.add_parser("fetch", parents=[shared], help="download the benchmark's data bundle from Zenodo and check every file", description=FETCH,
                       epilog=FETCH_EPILOG, formatter_class=raw)
    f.add_argument("fires", nargs="*", metavar="FIRE", help="only these fires' files (default: all 23 fires)")
    f.add_argument("--check", action="store_true", help="download nothing: check the files already under the data root")

    r = sub.add_parser("run", parents=[shared], help="run one fire and write its arrival grid and a summary", description=RUN, epilog=RUN_EPILOG,
                       formatter_class=raw)
    r.add_argument("fire", metavar="FIRE", help="the fire's id, which names its inputs: woolsey-2018 reads fire-engine/inputs/woolsey-2018.npz")
    r.add_argument("--law", choices=tuple(settings.RUNS), default="wind",
                   help="the spread law: fit5's wind law, the blind exam's entry (default), or Rothermel's with backing on")
    r.add_argument("--members", type=int, default=settings.MEMBERS, metavar="N", help=f"ensemble members (default {settings.MEMBERS})")
    r.add_argument("--hours", type=float, metavar="H", help="hours to run (default: an hour past the fire's last mapped perimeter, 48 at most)")
    r.add_argument("--seed", type=float, metavar="S", help="the first member's seed, in place of the setting's own")
    r.add_argument("--set", dest="over", action="append", default=[], metavar="NAME=VALUE",
                   help="change one number of the setting, such as hold_rate=0 for no holding; repeat for more (core.py lists the names)")
    r.add_argument("--out", metavar="DIR", default=".", help="where the two files go (default: the working directory)")

    s = sub.add_parser("score", parents=[shared], help="re-score the 19 Southern California fires and the 4 exam fires against their stored scores",
                       description=SCORE, epilog=SCORE_EPILOG, formatter_class=raw)
    s.add_argument("--law", choices=(*settings.RUNS, "both"), default="both", help="which of fit5's two runs to score (default both)")
    s.add_argument("--fires", choices=("study", "exam", "all"), default="all", help="the 19, the exam's 4, or all 23 (default all)")
    s.add_argument("--out", metavar="FILE", help="also write the scores to this CSV file")
    return p


def open_fire(fire: str):
    """A fire on the GPU as fit5 loads it, and its maps. A fire with no inputs, or no road grid, stops the command with the reason."""
    from .common import DATA
    from .core import Loaded
    from .inputs import OUT, load

    if not (OUT / f"{fire}.npz").exists():
        raise SystemExit(f"flamelength: {fire} has no prepared inputs. {OUT / (fire + '.npz')} isn't there.\n"
                         f"The data root is {DATA}: name another with --data or FLAMELENGTH_DATA. "
                         f"`flamelength fetch` downloads the benchmark's 23 fires.")
    f, maps = load(fire, dry_fields=settings.DRY_FIELDS)
    if f.road is None:
        raise SystemExit(f"flamelength: {fire} has no road grid, which holding reads. {OUT / (fire + '.road.npy')} isn't there: "
                         f"`python -m flamelength.inputs road {fire}` builds it.")
    return Loaded(f, gaps=settings.GAPS), maps


def burn(g, maps: list, setting: dict, members: int = settings.MEMBERS, hours: float | None = None) -> tuple[np.ndarray, dict, float]:
    """The members' median arrival, the run's numbers, and the hours run: an hour past the last map unless told, 48 at most."""
    stop = hours if hours is not None else min(48.0, max((h for h, _ in maps), default=47.0) + 1.0)
    out = g.run([{**setting, "seed": setting["seed"] + k} for k in range(members)], hours=stop, max_cells=0)
    return (out["T"][0] if members == 1 else np.median(out["T"], axis=0)), out, stop


def number(x):
    """A number as JSON can hold it."""
    x = float(x)
    return x if math.isfinite(x) else None


def run(args) -> int:
    from .core import DEFAULTS
    from .scoring import per_fire, score_maps

    fire, name = args.fire, settings.RUNS[args.law]
    setting, source = settings.setting(args.law, fire)
    for item in args.over:
        key, _, value = item.partition("=")
        if key not in DEFAULTS:
            raise SystemExit(f"flamelength: {key} isn't a setting. The settings are: {', '.join(DEFAULTS)}")
        try:
            setting[key] = float(value)
        except ValueError:
            raise SystemExit(f"flamelength: --set takes NAME=VALUE with a number, not {item}") from None
    if args.seed is not None:
        setting["seed"] = args.seed
    changed = bool(args.over) or args.seed is not None or args.members != settings.MEMBERS or args.hours is not None
    g, maps = open_fire(fire)
    with g:
        T, out, stop = burn(g, maps, setting, args.members, args.hours)
    ny, nx = T.shape
    cell = g.f.cell
    reached = [(h, m) for h, m in maps if h <= stop]  # a map later than the run has nothing to be scored against
    rows = score_maps(T, reached, cell) if reached else None
    score = per_fire(rows) if reached else None
    was = settings.stored()
    was = was[(was.fire == fire) & (was.run == name)]
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / f"{fire}-{name}.npy", T.astype(np.float32))
    summary = {
        "fire": fire, "run": name, "law": args.law, "setting_from": source, "as_stored": not changed, "members": args.members, "hours": stop,
        "grid": {"rows": ny, "columns": nx, "cell_m": cell}, "burned_ha": float(np.isfinite(T).sum() * cell ** 2 / 1e4),
        "maps": [] if rows is None else [{k: number(v) for k, v in r.items()} for r in rows.to_dict("records")],
        "score": None if score is None else {"overlap": number(score["sorensen"]), "area_ratio": number(np.exp(score["log_area"])),
                                             "log_area": number(score["log_area"]), "maps": score["perims"], "of_maps": len(maps), "first_12_h": number(score["early"]),
                                             "after_12_h": number(score["late"])},
        "stored": None if was.empty else {"overlap": number(was.sorensen.iat[0]), "log_area": number(was.log_area.iat[0])},
        "engine": {"steps": out["steps"], "simulated_s": out["seconds"], "wall_s": out["wall"]},
        "setting": setting,
    }
    (dest / f"{fire}-{name}.json").write_text(json.dumps(summary, indent=1))
    print(f"{fire}, {name}: {source}")
    print(f"{args.members} members for {stop:.1f} hours on {ny} x {nx} cells of {cell:g} m: {out['wall']:.1f} s on the GPU")
    print(f"burned {summary['burned_ha']:,.0f} ha")
    if rows is not None:
        print(rows.rename(columns={"obs_ha": "mapped ha", "model_ha": "model ha", "sorensen": "overlap"}).round({"mapped ha": 0, "model ha": 0, "overlap": 4}).to_string(index=False))
        line = f"overlap {score['sorensen']:.4f} over {score['perims']} of the fire's {len(maps)} maps, area {np.exp(score['log_area']):.2f} times the mapped"
        if not was.empty and not changed:
            line += f"; stored {was.sorensen.iat[0]:.4f}, difference {score['sorensen'] - was.sorensen.iat[0]:+.1e}"
        elif not was.empty:
            line += f"; its stored score, {was.sorensen.iat[0]:.4f}, is for the setting, members and hours as stored"
        print(line)
    elif maps:
        print(f"no score: the fire's first map is at {min(h for h, _ in maps):.1f} hours, after the run stops")
    print(f"wrote {dest / (fire + '-' + name + '.npy')} and {dest / (fire + '-' + name + '.json')}")
    return 0


def score(args) -> int:
    from .inputs import OUT
    from .scoring import per_fire, score_maps

    was = settings.stored()
    laws = tuple(settings.RUNS) if args.law == "both" else (args.law,)
    kinds = ("study", "exam") if args.fires == "all" else (args.fires,)
    theirs = was[was.run == settings.ELMFIRE_RUN].set_index("fire").sorensen
    fires = was[was.run == settings.RUNS["wind"]]
    fires = [(f, k) for k in kinds for f in fires.fire[fires.set == k]]
    print(textwrap.fill("ELMFIRE's scores are stored results, not runs: " + settings.ELMFIRE + ".", 120))
    print()
    rows, missing = [], []
    for fire, kind in fires:
        if not (OUT / f"{fire}.npz").exists():
            missing.append(fire)
            continue
        g, maps = open_fire(fire)
        with g:
            for law in laws:
                name = settings.RUNS[law]
                T, out, stop = burn(g, maps, settings.setting(law, fire)[0])
                s = per_fire(score_maps(T, maps, g.f.cell))
                w = was[(was.fire == fire) & (was.run == name)].iloc[0]
                rows.append({"fire": fire, "set": kind, "run": name, **s, "stored_sorensen": w.sorensen, "stored_log_area": w.log_area,
                             "difference": s["sorensen"] - w.sorensen, "elmfire_stored": theirs.get(fire, np.nan), "hours": stop, "wall": out["wall"]})
                print(f"{fire:18s} {name:21s} {s['sorensen']:.4f}  stored {w.sorensen:.4f}  {out['wall']:5.1f} s", flush=True)
    if missing:
        print(f"no prepared inputs under {OUT} for: {', '.join(missing)}")
    if not rows:
        print("Nothing was scored. Name the data root with --data or FLAMELENGTH_DATA, or download the fires with `flamelength fetch`.")
        return 1
    t = pd.DataFrame(rows)
    if args.out:
        t.to_csv(args.out, index=False)
    print()
    head = f"{'fire':18s} {'set':5s} {'maps':>4s}" + "".join(f"  {settings.RUNS[law]:>21s} {'stored':>7s} {'diff':>8s}" for law in laws) + f"  {'ELMFIRE frozen':>14s}"
    print(head)
    for (fire, kind), d in t.groupby(["fire", "set"], sort=False):
        line = f"{fire:18s} {kind:5s} {int(d.perims.iat[0]):4d}"
        for law in laws:
            r = d[d.run == settings.RUNS[law]].iloc[0]
            line += f"  {r.sorensen:21.4f} {r.stored_sorensen:7.4f} {r.difference:+8.1e}"
        print(line + f"  {d.elmfire_stored.iat[0]:14.4f}")
    print()
    for kind, label, whole in (("study", "the 19", 19), ("exam", "the exam's 4", 4)):
        d = t[t.set == kind]
        if d.empty:
            continue
        line = f"{'mean, ' + label:29s}" if d.fire.nunique() == whole else f"{f'mean of {d.fire.nunique()} of ' + label:29s}"
        for law in laws:
            r = d[d.run == settings.RUNS[law]]
            line += f"  {r.sorensen.mean():21.4f} {r.stored_sorensen.mean():7.4f} {'':8s}"
        print(line + f"  {d.drop_duplicates('fire').elmfire_stored.mean():14.4f}")
    print()
    print(textwrap.fill("ELMFIRE frozen is one setting for every fire. With each fire's windstorm held out of ELMFIRE's setting too, "
                        "the like-for-like comparison, its mean on the 19 is 0.393: see bench/README.md.", 120))
    area = (t.log_area - t.stored_log_area).abs()
    k, j = t.difference.abs().idxmax(), area.idxmax()
    worst = max(abs(float(t.difference[k])), float(area[j]))
    print()
    print("no difference from any stored score" if worst == 0 else
          f"largest difference from a stored score: {abs(t.difference[k]):.1e} in overlap ({t.fire[k]}, {t.run[k]}), "
          f"{area[j]:.1e} in log area ({t.fire[j]}, {t.run[j]})")
    print("reproduces the stored scores" if worst < 1e-9 else "DOES NOT REPRODUCE the stored scores to 1e-9")
    return 0


def fetch(args) -> int:
    from .bundle import fetch as download
    from .common import DATA

    return download(DATA, args.fires, check=args.check)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if getattr(args, "data", None):
        os.environ["FLAMELENGTH_DATA"] = args.data  # before the engine's modules load: they read the data root as they do
    from .core import GpuUnavailable

    try:
        return {"fetch": fetch, "run": run, "score": score}[args.command](args)
    except GpuUnavailable as e:
        print(f"flamelength: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
