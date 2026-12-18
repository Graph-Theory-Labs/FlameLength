# Score files

Scores as written by the benchmark and exam runs. See the [benchmark README](../README.md) for the method and results.

| Run name | Model |
|---|---|
| `fit5-wind` | FlameLength with the fitted wind law. The blind exam's entry |
| `fit5-rothermel-back1` | FlameLength with Rothermel's wind term and backing held at the no-wind rate |
| `elmfire-frozen` | ELMFIRE's frozen configuration |

## Common columns

| Column | Description |
|---|---|
| `fire` | Fire ID |
| `sorensen` | Mean Sørensen overlap over the fire's perimeters in its first 48 hours |
| `log_area` | Mean natural log of modeled over mapped area |
| `perims` | Number of perimeters scored |
| `early`, `late` | Mean overlap for perimeters up to hour 12, and after it. Empty if there are none |
| `wall` | Run time in seconds for all 8 members on an RTX 3090 |

## `held-out-19/`

FlameLength on the 19 benchmark fires, each scored with parameters chosen without its windstorm.

| File | Contents |
|---|---|
| `final-wind-all.csv` | Wind law. Mean overlap 0.448 |
| `final-rothermel-all-back1.csv` | Rothermel with backing on. Mean overlap 0.450 |
| `final-rothermel-all.csv` | Rothermel with backing as fitted. Mean overlap 0.456, but it failed the wind response check |
| `timing-*.csv` | The same three runs compared with GOES detections, over 48 hours |
| `left-out-<law>-<set>.csv` | Held-out scores reported by the fit, before the final runs |

In the `left-out` files, `<law>` is `wind`, `rothermel` or `any` (law also chosen per windstorm), and `<set>` is the fires
used for selection: `all` 83 or the `study`'s 23. These runs stop once a fire exceeds 6 times its largest mapped area, so
their means differ slightly from the `final` files. Published results use the `final` files.

Columns in the timing files:

| Column | Description |
|---|---|
| `flame_median`, `flame_p99` | Median and 99th-percentile flame length in meters |
| `pixels` | GOES pixels that detected the fire |
| `reached` | Share of those pixels the model reaches |
| `median_h` | Median arrival error in hours |
| `within_3h` | Share of reached pixels within 3 hours of detection |

Thomas, Creek, Rye and Lilac have no GOES data.

## `exam-4/`

The blind exam of 13 November 2026.

| File | Contents |
|---|---|
| `fit5.csv` | FlameLength's scores, written before ELMFIRE ran |
| `scores.csv` | The same scores with ELMFIRE's added |
| `timing.csv` | All runs compared with GOES detections |
| `result.json` | Outcome of the pass rule and supporting figures |

## `elmfire-benchmark.csv`

ELMFIRE on the 19 benchmark fires. The acceptance criteria refer to this table.

| Column | Description |
|---|---|
| `storm` | Windstorm. Fires that share one are held out together |
| `setting_left_out` | Best of the 12 ELMFIRE settings on the other windstorms |
| `overlap_left_out`, `early_left_out`, `area_left_out` | That setting's scores on this fire. Area is a ratio |
| `overlap_frozen`, `early_frozen`, `late_frozen`, `area_frozen` | Scores for the frozen configuration |
| `overlap_best_setting` | Best of the 12 settings on this fire, chosen in hindsight |
| `ellipse`, `ellipse_barred` | Overlap of the two wind-ellipse baselines |
| `house_auc`, `house_top5`, `homes_lost`, `homes_expected` | House-loss scores from an earlier study, for the 11 fires with damage inspections |
| `goes_reached`, `goes_median_h`, `goes_within_3h` | The frozen configuration compared with GOES detections |

## `elmfire/`

Source tables for `elmfire-benchmark.csv`.

| File | Contents |
|---|---|
| `per-fire.csv` | Every ELMFIRE setting on every fire. `final` is the frozen configuration, and `ellipse10` and `ellipse10-nb` are the wind-ellipse baselines |
| `loss-final.csv` | House-loss scores. The benchmark uses the `calibrated` rows. `lost` counts buildings destroyed according to CAL FIRE inspections, which aren't included |
| `exam-goes.csv` | The frozen configuration compared with GOES detections. Rows marked `exam` belong to the earlier study and aren't used here |
| `benchmark.py` | Rebuilds `elmfire-benchmark.csv` from the tables above |
| `x86-build-check.csv` | The frozen configuration from the arm64 (`frozen`) and x86 (`new`) builds |
