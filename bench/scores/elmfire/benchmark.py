# SPDX-License-Identifier: MIT
"""ELMFIRE's stored scores as the fixed benchmark: bench/scores/elmfire-benchmark.csv.

Reads the earlier study's own tables, copied beside this script (per-fire.csv, loss-final.csv and exam-goes.csv), and
rewrites the benchmark table from them, or writes it to the path given. This copy is what the plan's bars refer to.
Needs numpy and pandas.

    python bench/scores/elmfire/benchmark.py [out.csv]

Each fire is left out with its whole windstorm: the setting chosen on the other windstorms, from the
12 the study fitted, is the one scored on it.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE
STORMS = {
    "canyon2-2017": "2017-10", "thomas-2017": "2017-12", "creek-2017": "2017-12", "rye-2017": "2017-12",
    "lilac-2017": "2017-12", "woolsey-2018": "2018-11", "hill-2018": "2018-11", "saddleridge-2019": "2019-10-10",
    "tick-2019": "2019-10-24", "easy-2019": "2019-10-30", "maria-2019": "2019-10-30", "cave-2019": "2019-11",
    "silverado-2020": "2020-10", "blueridge-2020": "2020-10", "bond-2020": "2020-12", "mountain-2024": "2024-11",
    "franklin-2024": "2024-12", "hughes-2025": "2025-01-22", "border2-2025": "2025-01-22",
}
SETTINGS = ["fit-base", "supp-a", "g-a075-s", "g-a050-s", "g-a075-s6", "g-a075-s12", "g-a050-s12", "g-a075-s12-orch",
            "g-a075-s12-orch5", "g-a075-s24-orch", "g-a075-s12-orch-spot03", "g-a065-s12-orch"]


def main():
    d = pd.read_csv(DATA / "per-fire.csv")
    wide = {c: d.pivot(index="fire", columns="model", values=c) for c in ("sorensen", "log_area", "early", "late")}
    fires = wide["sorensen"]["final"].dropna().index
    sor, area, early, late = (wide[c].loc[fires] for c in ("sorensen", "log_area", "early", "late"))
    storm = pd.Series(STORMS).reindex(fires)
    chosen = {}
    for s in storm.unique():
        chosen[s] = sor.loc[storm.index[storm != s], SETTINGS].mean().idxmax()
    out = pd.DataFrame({"storm": storm, "setting_left_out": storm.map(chosen)})
    pick = lambda t: pd.Series({f: t.loc[f, out.setting_left_out[f]] for f in fires})
    out["overlap_left_out"] = pick(sor)
    out["early_left_out"] = pick(early)
    out["area_left_out"] = np.exp(pick(area))
    out["overlap_frozen"] = sor["final"]
    out["early_frozen"] = early["final"]
    out["late_frozen"] = late["final"]
    out["area_frozen"] = np.exp(area["final"])
    out["overlap_best_setting"] = sor[SETTINGS].max(axis=1)
    out["ellipse"] = sor["ellipse10"]
    out["ellipse_barred"] = sor["ellipse10-nb"]
    houses = pd.read_csv(DATA / "loss-final.csv").query("model == 'calibrated' and fire != 'all'").set_index("fire")
    out["house_auc"] = houses.auc
    out["house_top5"] = houses.top5_capture
    out["homes_lost"] = houses.lost
    out["homes_expected"] = houses.expected
    goes = pd.read_csv(DATA / "exam-goes.csv").query("not exam").set_index("fire")
    out["goes_reached"] = goes.reached
    out["goes_median_h"] = goes.median_h
    out["goes_within_3h"] = goes.within_3h
    out.round(4).sort_values("overlap_frozen").to_csv(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / "elmfire-benchmark.csv")

    better = out[["ellipse", "ellipse_barred"]].max(axis=1)
    miss = np.abs(np.log(out.homes_expected / out.homes_lost)).dropna()
    print("fires", len(out), "windstorms", storm.nunique())
    print(f"frozen: overlap {out.overlap_frozen.mean():.3f}, early {out.early_frozen.mean():.3f}, late {out.late_frozen.mean():.3f}, "
          f"area {np.exp(np.log(out.area_frozen).mean()):.2f}x")
    print(f"windstorm left out: overlap {out.overlap_left_out.mean():.3f}, early {out.early_left_out.mean():.3f}, "
          f"area {np.exp(np.log(out.area_left_out).mean()):.2f}x")
    print(f"best setting per fire, in hindsight: {out.overlap_best_setting.mean():.3f}")
    print(f"better ellipse: {better.mean():.3f}; frozen beats it on {(out.overlap_frozen > better).sum()} of {len(out)}")
    print(f"homes expected against lost, per fire: typically {np.exp(miss.median()):.1f}x off (median), over {len(miss)} fires")
    print(f"GOES, fires' medians: reached {out.goes_reached.median():.2f}, error {out.goes_median_h.median():+.1f} h, "
          f"within 3 h {out.goes_within_3h.median():.2f}, over {out.goes_reached.notna().sum()} fires")


if __name__ == "__main__":
    main()
