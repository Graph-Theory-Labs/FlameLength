"""The engine's scorer: the Southern California study's own measures, so every score compares directly with ELMFIRE's stored ones.

An arrival grid (hours after ignition, inf where fire never got) is scored against a fire's mapped
perimeters in its first 48 hours. A fire counts once: its score is the mean overlap over its maps, its
area the mean log ratio of modelled to mapped, and early and late split them at 12 hours. Fires are left
out with their whole windstorm, since sibling fires share their wind.

    python -m flamelength.scoring benchmark

`benchmark` rescores every stored ELMFIRE arrival grid in the study's folder and exits with an error unless it
reproduces the study's tables and the packaged elmfire-benchmark.csv. The grids are the ones ELMFIRE wrote when
the study ran it (settings.ELMFIRE says which ELMFIRE). Nothing here runs it.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .common import BENCHMARK, STUDY, S, use_study

EARLY_HOURS = 12.0
# The 12 settings the study fitted, and its windstorms, for ELMFIRE's left-out score.
SETTINGS = ("fit-base", "supp-a", "g-a075-s", "g-a050-s", "g-a075-s6", "g-a075-s12", "g-a050-s12", "g-a075-s12-orch",
            "g-a075-s12-orch5", "g-a075-s24-orch", "g-a075-s12-orch-spot03", "g-a065-s12-orch")


def flame_length(intensity: np.ndarray) -> np.ndarray:
    """Byram 1959: metres, from fireline intensity in kW/m."""
    return 0.0775 * np.maximum(intensity, 0.0) ** 0.46


def overlap(model: np.ndarray, observed: np.ndarray) -> float:
    """Sorensen overlap of two burned masks: 1 is perfect, 0 none."""
    return 2 * (model & observed).sum() / (model.sum() + observed.sum())


def score_maps(T: np.ndarray, maps: list[tuple[float, np.ndarray]], cell: float = S.CELL) -> pd.DataFrame:
    """One row per mapped perimeter (hours after ignition, burned mask)."""
    rows = []
    for hours, observed in maps:
        model = T <= hours
        rows.append({"hours": round(hours, 1), "obs_ha": observed.sum() * cell ** 2 / 1e4,
                     "model_ha": model.sum() * cell ** 2 / 1e4, "sorensen": overlap(model, observed)})
    return pd.DataFrame(rows)


def fire_maps(fire: str) -> list[tuple[float, np.ndarray]]:
    """A fire's mapped perimeters on its grid, each with its hours after ignition."""
    fuel, transform = S.grid(fire)
    return [(hours, observed) for hours, _when, observed in S.burned_obs(fire, fuel.shape, transform)]


def per_fire(rows: pd.DataFrame) -> dict:
    """A fire's scores from its maps' rows."""
    early = rows.hours <= EARLY_HOURS
    return {"sorensen": rows.sorensen.mean(), "log_area": np.log(np.maximum(rows.model_ha, 1) / np.maximum(rows.obs_ha, 1)).mean(),
            "perims": len(rows), "early": rows.sorensen[early].mean() if early.any() else np.nan,
            "late": rows.sorensen[~early].mean() if (~early).any() else np.nan}


def summarize(per: pd.DataFrame) -> dict:
    """One model's scores over fires, each fire counting once."""
    return {"fires": len(per), "overlap": per.sorensen.mean(), "median": per.sorensen.median(), "early": per.early.mean(),
            "late": per.late.mean(), "area": float(np.exp(per.log_area.mean()))}


def left_out(scores: pd.DataFrame, storms: pd.Series) -> tuple[pd.Series, dict]:
    """The left-out score: for each windstorm, the setting (column) best on the others, scored on it.
    `scores` has fires as rows and settings as columns."""
    out, chosen = pd.Series(index=scores.index, dtype=float), {}
    for storm in storms.unique():
        chosen[storm] = scores.loc[storms.index[storms != storm]].mean().idxmax()
        out[storms.index[storms == storm]] = scores.loc[storms.index[storms == storm], chosen[storm]]
    return out, chosen


def gain_interval(gain: pd.Series, storms: pd.Series, draws: int = 10000, seed: int = 0) -> tuple[float, float]:
    """90 % interval of a mean gain over fires, resampling whole windstorms."""
    rng = np.random.default_rng(seed)
    names = storms.unique()
    parts = {s: gain[storms == s].to_numpy() for s in names}
    means = [np.concatenate([parts[s] for s in rng.choice(names, len(names))]).mean() for _ in range(draws)]
    return tuple(np.percentile(means, [5, 95]))


def rescore_study() -> pd.DataFrame:
    """Every stored grid on every training fire, as (model, fire) rows."""
    use_study()
    rows = []
    for fire in S.FIRES:
        maps = fire_maps(fire)
        for f in sorted((S.fire_dir(fire) / "models").glob("*.npy")):
            rows.append({"model": f.stem, "fire": fire, **per_fire(score_maps(np.load(f), maps))})
        print(fire, len(maps), "maps", flush=True)
    return pd.DataFrame(rows)


def benchmark() -> int:
    """Reproduce the study's tables and the fixed benchmark. Returns the number of mismatches."""
    mine = rescore_study()
    theirs = pd.read_csv(STUDY / "per-fire.csv")
    both = theirs.merge(mine, on=["model", "fire"], suffixes=("_t", "_m"), how="left")
    bad = 0
    if both.sorensen_m.isna().any():
        missing = both[both.sorensen_m.isna()][["model", "fire"]].values.tolist()
        print("no grid for", len(missing), "stored rows:", missing[:8])
        bad += len(missing)
    both = both.dropna(subset=["sorensen_m"])
    for col in ("sorensen", "log_area", "early", "late"):
        d = (both[f"{col}_t"] - both[f"{col}_m"]).abs()
        nan_differs = (both[f"{col}_t"].isna() != both[f"{col}_m"].isna()).sum()
        worst = d.max()
        print(f"{col:9s} {len(both)} rows, largest difference {worst:.2e}, {nan_differs} differ on missing")
        bad += int((d > 1e-9).sum()) + int(nan_differs)
    print("perims differ:", int((both.perims_t != both.perims_m).sum()))
    bad += int((both.perims_t != both.perims_m).sum())

    fixed = pd.read_csv(BENCHMARK).set_index("fire")
    wide = mine.pivot(index="fire", columns="model", values="sorensen")
    final = mine[mine.model == "final"].set_index("fire")
    d = (final.sorensen.reindex(fixed.index) - fixed.overlap_frozen).abs().max()
    print(f"frozen against the fixed benchmark: largest difference {d:.5f} (the file holds 4 decimals)")
    bad += int(d > 6e-5)
    scored, chosen = left_out(wide.loc[fixed.index, list(SETTINGS)], fixed.storm)
    d = (scored - fixed.overlap_left_out).abs().max()
    print(f"left out against the fixed benchmark: largest difference {d:.5f}")
    bad += int(d > 6e-5)
    s = summarize(final)
    print(f"frozen {s['overlap']:.3f}, median {s['median']:.3f}, early {s['early']:.3f}, late {s['late']:.3f}, area {s['area']:.2f}x")
    print(f"left out {scored.mean():.3f}; settings chosen {pd.Series(chosen).value_counts().to_dict()}")
    if round(s["overlap"], 3) != 0.400 or round(scored.mean(), 3) != 0.393:
        print("the headline scores moved")
        bad += 1
    print("MATCH" if not bad else f"{bad} MISMATCHES")
    return bad


if __name__ == "__main__":
    if sys.argv[1:] == ["benchmark"]:
        sys.exit(1 if benchmark() else 0)
    print(__doc__)
