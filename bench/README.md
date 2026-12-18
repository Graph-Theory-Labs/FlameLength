# Benchmark

Scores for FlameLength and [ELMFIRE](https://github.com/lautenberger/elmfire) on 23 Southern California wildfires: 19 in
a held-out benchmark and 4 in a blind exam.

| Test | Fires | FlameLength | ELMFIRE | Outcome |
|---|---|---|---|---|
| Held-out benchmark | 19 | 0.448 | 0.393 | Below the 0.46 target |
| Blind exam | 4 | 0.137 | 0.097 | Failed: won 2 fires, needed 3 |

## Contents

| Path | Contents |
|---|---|
| [scores/](scores/README.md) | Score files for both models |
| [exam/](exam/README.md) | Blind exam records and the fitted parameters |
| [data-manifest.csv](data-manifest.csv) | Data bundle files, with checksums, sources and terms |
| [DATA-CREDITS.md](DATA-CREDITS.md) | Data sources and required credits |

## Reproducing the scores

With the [package installed](../README.md#installation) and an NVIDIA GPU available:

```bash
uv run flamelength fetch
uv run flamelength score
```

`score` reruns FlameLength on all 23 fires and compares the results with the stored scores. ELMFIRE's scores are stored
and not rerun, since neither ELMFIRE nor its runner is included here. To rebuild ELMFIRE's summary table from its
per-fire results:

```bash
uv run python bench/scores/elmfire/benchmark.py out.csv
```

The data bundle has 65 files (0.68 GB) in two Zenodo records: [fire inputs](https://doi.org/10.5281/zenodo.25400409) and
[road grids](https://doi.org/10.5281/zenodo.25400411).

## Method

### Scoring

| Measure | Definition |
|---|---|
| Overlap | Sørensen overlap of the modeled and mapped burned areas at the time of each perimeter, averaged over the fire's perimeters in its first 48 hours |
| First 12 hours | The same, for perimeters at or before hour 12 |
| Area ratio | Modeled over mapped area, as a geometric mean over the fire's perimeters |
| GOES timing | Modeled arrival compared with the first GOES satellite detection, over the pixels the model reaches |

Each run has 8 members that differ only in random seed. A cell counts as burned once most members have burned it. Both
models are scored by the same code, `src/flamelength/scoring.py`.

### Fires

- **Benchmark:** 19 wind-driven fires from 2017 to 2025, in 12 windstorms.
- **Fit set:** 83 California fires in 55 windstorms. These are the 19, four fires from January 2025 (Palisades, Eaton,
  Hurst and Kenneth) and 60 more that reached 300 acres, had 90th-percentile winds of at least 8 m/s in their first 12
  hours, and have at least two usable perimeters in their first 48 hours.
- **Blind exam:** 6 fires in 5 windstorms, drawn with a fixed seed from 13 eligible fires in 10 windstorms. None shares a
  windstorm with the 19.

Perimeters come from NIFC's GeoMAC archive (2017 to 2019), NASA's FEDS (2018 to 2021) and NIFC's Operational Data Archive
(2022 to 2025). A perimeter is dropped if it contradicts GOES detections on more than a quarter of their pixels.

Fires start at their reported point and time, or at the first GOES detection if that came more than 15 minutes earlier.
A start outside any connected fuel area of at least 50 ha moves to the nearest one.

### Held-out fitting

Fires in the same windstorm share their weather, so whole windstorms are held out together:

1. Draw 96 candidate settings for each spread law from a Latin hypercube, then 64 more around the best of them on the
   fit fires outside the 19.
2. For each windstorm, take the 8 best settings on the fit fires outside it.
3. Rerun those with 8 members on new seeds and keep the best.
4. Score the windstorm's fires with that setting.

ELMFIRE's setting is chosen the same way, from 12 candidates, using the 19 benchmark fires alone.

### ELMFIRE configuration

ELMFIRE 1.1 at commit `f4927b7`, with unmodified source. The configuration was chosen for this benchmark and isn't
CloudFire's operational setup.

| Setting | Value |
|---|---|
| Inputs | LANDFIRE fuels, canopy and terrain at 30 m; Cropland Data Layer crops; hourly HRRR wind on a 300 m grid |
| Dead fuel moisture | 1-hour and 10-hour from hourly weather, 100-hour from gridMET |
| Live fuel moisture | 30% herbaceous, 60% woody, 90% foliar |
| Crown fire | Model 1 |
| Spotting | On, with the user guide's sample settings: lognormal, mean distance 5.0, intensity exponent 0.3, wind exponent 0.7, normalized variance 250, critical fireline intensity 2,000, one ember, ignition probability 100, spotting percentage 1.0 |
| Time step | 1 to 30 s, target CFL 0.9 |

The 12 candidates vary the spread rate, containment and orchards. Containment is ELMFIRE's area-growth model (extended
attack model 0).

| Setting | Spread factor on grass, grass-shrub and shrub | Containment | Orchards |
|---|---|---|---|
| `fit-base` | 1 | Off | Unburnable |
| `supp-a` | 1 | Hourly | Unburnable |
| `g-a075-s` | 0.75 | Hourly | Unburnable |
| `g-a050-s` | 0.5 | Hourly | Unburnable |
| `g-a075-s6` | 0.75 | Every 6 hours | Unburnable |
| `g-a075-s12` | 0.75 | Every 12 hours | Unburnable |
| `g-a050-s12` | 0.5 | Every 12 hours | Unburnable |
| `g-a075-s12-orch` | 0.75 | Every 12 hours | 0.3 of fuel's rate |
| `g-a075-s12-orch5` | 0.75 | Every 12 hours | 0.5 of fuel's rate |
| `g-a075-s24-orch` | 0.75 | Every 24 hours | 0.3 of fuel's rate |
| `g-a075-s12-orch-spot03` | 0.75 | Every 12 hours | 0.3 of fuel's rate, spotting percentage 0.3 |
| `g-a065-s12-orch` | 0.65 | Every 12 hours | 0.3 of fuel's rate |

Held-out selection picked `g-a075-s12-orch5` for 9 windstorms, `g-a075-s12-orch` for 2 and `g-a065-s12-orch` for 1. Those
runs used 4 seeds each and stopped an hour after the fire's last perimeter.

The blind exam used a single frozen configuration, `g-a075-s12-orch` with 8 seeds for the full 48 hours, which scores
0.400 on the 19. The benchmark runs came from an arm64 build and the exam runs from an x86 build. On the 19 fires the two
builds differ by 0.0004 on average and by at most 0.026 on one fire
([x86-build-check.csv](scores/elmfire/x86-build-check.csv)).

## Results

### Held-out benchmark

FlameLength's `fit5` parameters come with two spread laws: a fitted wind law, and Rothermel's wind term with backing
spread held at the no-wind rate.

| Fire | ID | Windstorm | Perimeters | ELMFIRE | Wind law | Rothermel |
|---|---|---|---|---|---|---|
| Thomas | `thomas-2017` | 2017-12 | 2 | 0.582 | 0.734 | 0.439 |
| Creek | `creek-2017` | 2017-12 | 4 | 0.699 | 0.820 | 0.812 |
| Rye | `rye-2017` | 2017-12 | 2 | 0.258 | 0.251 | 0.304 |
| Lilac | `lilac-2017` | 2017-12 | 4 | 0.322 | 0.449 | 0.582 |
| Canyon 2 | `canyon2-2017` | 2017-10 | 3 | 0.331 | 0.627 | 0.692 |
| Woolsey | `woolsey-2018` | 2018-11 | 6 | 0.696 | 0.461 | 0.422 |
| Hill | `hill-2018` | 2018-11 | 3 | 0.386 | 0.371 | 0.405 |
| Saddleridge | `saddleridge-2019` | 2019-10-10 | 6 | 0.517 | 0.333 | 0.368 |
| Tick | `tick-2019` | 2019-10-24 | 4 | 0.159 | 0.209 | 0.224 |
| Easy | `easy-2019` | 2019-10-30 | 4 | 0.258 | 0.231 | 0.283 |
| Maria | `maria-2019` | 2019-10-30 | 6 | 0.446 | 0.506 | 0.552 |
| Cave | `cave-2019` | 2019-11 | 5 | 0.275 | 0.409 | 0.399 |
| Silverado | `silverado-2020` | 2020-10 | 4 | 0.518 | 0.576 | 0.606 |
| Blue Ridge | `blueridge-2020` | 2020-10 | 4 | 0.467 | 0.609 | 0.633 |
| Bond | `bond-2020` | 2020-12 | 4 | 0.321 | 0.369 | 0.434 |
| Mountain | `mountain-2024` | 2024-11 | 5 | 0.354 | 0.395 | 0.133 |
| Franklin | `franklin-2024` | 2024-12 | 8 | 0.395 | 0.466 | 0.601 |
| Hughes | `hughes-2025` | 2025-01-22 | 6 | 0.254 | 0.414 | 0.382 |
| Border 2 | `border2-2025` | 2025-01-22 | 3 | 0.233 | 0.285 | 0.277 |
| **Mean** | | | | **0.393** | **0.448** | **0.450** |

The acceptance criteria were set on 3 November 2026, before the engine's first score ([plan.md](../docs/plan.md)). The
wind law meets 3 of the 8 and Rothermel meets 1.

| Criterion | Target | ELMFIRE | Wind law | Rothermel |
|---|---|---|---|---|
| Mean overlap | > 0.46 | 0.393 | 0.448, fail | 0.450, fail |
| Gain over ELMFIRE (90% interval) | Excludes 0 | | +0.055 (+0.003 to +0.100), pass | +0.057 (−0.002 to +0.113), fail |
| First 12 hours (14 fires) | > 0.44 | 0.38 | 0.462, pass | 0.396, fail |
| Area ratio | 0.67 to 1.5 | 2.01 | 1.52, fail | 1.03, pass |
| Fires won by > 0.01 / lost by > 0.03 | ≥ 15 / 0 | | 14 / 2, fail | 15 / 4, fail |
| Fires above the wind-ellipse baseline | ≥ 17 | 14 | 18, pass | 16, fail |
| GOES pixels within 3 hours (median) | ≥ 55% | 44% | 54.5%, fail | 40%, fail |
| GOES arrival error (median) | ≤ 1 h | +1.7 h | +1.6 h, fail | +5.2 h, fail |

Intervals come from resampling whole windstorms 10,000 times. The wind-ellipse baseline moves the fire's head at 10% of
the wind speed on Alexander's (1985) ellipse, with and without unburnable ground as a barrier; the better of the two
counts. ELMFIRE's GOES figures are for its frozen configuration on the 15 fires with GOES data.

### Blind exam

Six fires were opened on 13 November 2026. Two of them, Manzanita and Placerita (June 2017), fall in a gap in NOAA's HRRR
archive and were dropped for both models under a rule set beforehand. Passing required a higher mean than ELMFIRE and
wins on at least 3 of the remaining 4. The wind law was chosen as the entry before the fires were opened; Rothermel was
run for comparison only.

Each cell gives overlap and modeled area at the last perimeter.

| Fire | Mapped area | Wind law (entry) | ELMFIRE | Rothermel (comparison) |
|---|---|---|---|---|
| Felicia, October 2024 | 159 ha at hour 28 | 0.001, 2,668 ha | 0.023, 13,360 ha | 0.032, 4,557 ha |
| Ranch, June 2025 | 1,698 ha at hour 18 | 0.290, 15,258 ha | 0.095, 27,111 ha | 0.455, 9,048 ha |
| Rosa, August 2025 | 671 ha at hour 28 | 0.084, 14,591 ha | 0.064, 21,473 ha | 0.085, 16,653 ha |
| South, December 2023 | 1,097 ha at hour 28 | 0.172, 6,935 ha | 0.205, 8,399 ha | 0.334, 6,312 ha |
| **Mean overlap** | | **0.137** | **0.097** | 0.226 |
| Area ratio | | 10.4 | 18.3 | 5.5 |
| First 12 hours | | 0.146 | 0.101 | 0.252 |
| GOES arrival error | | +1.2 h | +0.2 h | +2.2 h |
| GOES pixels within 3 hours | | 56% | 65% | 63% |

The entry failed. Its mean was 0.040 above ELMFIRE's (90% interval −0.025 to +0.138), but it won only Ranch and Rosa. All
four fires were contained within a day, and every model burned far too much. Rothermel beat ELMFIRE on all four fires but
wasn't the entry, so that result doesn't count. The exam can't be repeated on these fires.

## Limitations

- The 19-fire comparison isn't blind. Each fire's parameters were chosen without its windstorm, but the model's design
  was developed over at least three rounds of scoring on the same fires.
- The samples are small and cover one region and fire type, using weather known after the fact.
- Mapped perimeters have errors. Some are satellite outlines, and some fires have only two.
- The exam's lock files weren't published or timestamped by a third party before the exam.
- Early on, a batch job began downloading perimeters for two sealed fires. It was stopped and the files were deleted
  before anyone viewed them ([details](../docs/experiments.md#fit-set-and-sealed-fires)).

## License

[CC BY 4.0](LICENSE.md) for the scores, fire lists and exam records. Third-party data keeps its own terms.
