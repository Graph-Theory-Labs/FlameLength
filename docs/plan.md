# Project plan

Written on 3 November 2026, before the engine's first score, and updated during development. It sets out the goals, the
acceptance criteria and the design of the blind test. Results are in [experiments.md](experiments.md) and
[exam.md](exam.md).

> **Edited for release.** Conversation, internal details and references to unreleased work were removed, and some wording was
> simplified. The acceptance criteria, benchmark figures and blind test design are unchanged.

## Status (13 November 2026)

Development is paused.

- The released model is `fit5`. On the 19 fires, with windstorms left out, its wind law scores 0.448 and Rothermel with backing on
  scores 0.450. ELMFIRE scores 0.393, and the target was 0.46.
- The wildland blind exam failed. The wind law scored 0.137 against ELMFIRE's 0.097, but won 2 of 4 fires where 3 were needed.
  Those six fires are now training data.
- The town exam (the North Bay storm with Tubbs, and Marshall) is still sealed.
- Three later experiments didn't improve on `fit5`.

The model isn't suitable for forecasting where a real fire will end up, because nothing in it predicts which fires are contained.
It also isn't ready to show potential spread: it overruns even in the first hours, the two spread laws disagree, and it hasn't been
tested on forecast weather. It can be used as a labeled demonstration on past fires.

## Goal

A fire simulator that runs offline on one RTX 3090 and is more accurate than ELMFIRE: a physics core with a few learned
parts, run as a small ensemble, with every shared number fitted on many fires. It doesn't depend on WindNinja or ELMFIRE.

## Approach

The work goes where an earlier ELMFIRE study of the same fires measured the error, not into higher resolution.

| What the study found | What it cost | Where it's fixed |
|---|---|---|
| Town can't burn | 1 % and 3 % of lost structures reached at Palisades and Eaton; Eaton ran the wrong way | Stage 3 |
| Nothing says which fires get caught | The eight worst overruns average 0.26 overlap at 3.8–7.7× the real area; Palisades stopped at 1,934 ha by hour 24 | Stage 3 |
| Fuel map errors | Correcting crops took Mountain from 0.51 to 0.78 at its last map | Stage 4 |
| Whole-fire wind error | Small: the best speed per fire, with hindsight, only reached about 0.42 | Stage 5 tests local wind |
| Grid size | Not measured, and no 1 m fuel map exists | Stage 6 tests 10 m |

Alternatives ruled out:

- **A pure neural model.** There are 19 training fires and two deep burns into town, too few to learn the days that matter
  most.
- **A 1 m fire grid.** Estimated at hours to days per run on a 24 km window, too slow for ensembles.
  Rothermel describes fire across a uniform fuel bed, not across 1 m cells. The 1 m tiles are bare
  earth, with no fuel in them. They feed the building graph and sub-cell statistics instead.
- **Coupled fire and atmosphere.** Too slow for ensembles, and thinly validated in the field.

## Out of scope

- Movable fire starts, and anything they would need (a run service, region-wide inputs)
- Front-end work
- A GPU large-eddy simulation of wind, unless stage 5 justifies it

## Rules

1. **Bars before results.** The bars below can change only before the first core score is seen, with a
   dated note saying why. After that they stand, whatever the result.
2. **The same scorer.** Overlap, area, and GOES timing come from the study's own functions. On day one
   the scorer must reproduce every frozen ELMFIRE row from its stored arrival grids.
3. **Whole windstorms left out.** This model has more parameters than ELMFIRE's 12-setting fit, so a win
   on fires it was fitted to would prove little. Each fire is scored by a fit that never saw its storm.
4. **Sealed fires stay sealed.** No run, map, or plot of a sealed fire until the exam. The exam runs
   once.
5. **Shared numbers only.** Nothing is fitted to one fire or one place. A per-fire knob can't predict
   the next fire.
6. **Inputs from before the fire.** Imagery, lidar, and building records after a fire teach the model
   the answer. The study's ghost-building rule for Microsoft's outlines still applies.
7. **Written from published work.** The core comes from papers, not from ELMFIRE's source, which is AGPL
   with the Commons Clause. ELMFIRE's source isn't opened while writing it. ELMFIRE
   appears only as stored scores and one comparison run at the exam.
8. **The study's files are read-only.** They are checked against a stored list of checksums.
9. *Withdrawn on 14 November 2026. This rule kept the code and fitted numbers private.*

## The benchmark

[elmfire-benchmark.csv](../bench/scores/elmfire-benchmark.csv) is a fixed copy, written by
[benchmark.py](../bench/scores/elmfire/benchmark.py)
from the study's tables, because a later `summary` call can overwrite `per-fire.csv`.

"Left out" is the setting chosen on the other 11 windstorms, scored on this one. "Best setting" is the
best of the 12 fitted settings for each fire, picked with hindsight. The windstorm grouping is by date
and is in the CSV.

| Fire | Windstorm | Left out | Frozen | Best setting, hindsight | Better ellipse | Area, frozen | House AUC |
|---|---|---|---|---|---|---|---|
| tick-2019 | 2019-10-24 | 0.16 | 0.16 | 0.16 | 0.18 | 4.8× | 0.95 |
| border2-2025 | 2025-01-22 | 0.23 | 0.23 | 0.32 | 0.20 | 7.7× | |
| hughes-2025 | 2025-01-22 | 0.25 | 0.25 | 0.33 | 0.33 | 5.1× | |
| easy-2019 | 2019-10-30 | 0.26 | 0.25 | 0.29 | 0.12 | 5.2× | |
| rye-2017 | 2017-12 | 0.26 | 0.25 | 0.32 | 0.16 | 5.7× | |
| cave-2019 | 2019-11 | 0.28 | 0.27 | 0.31 | 0.18 | 5.8× | |
| bond-2020 | 2020-12 | 0.32 | 0.32 | 0.34 | 0.34 | 3.9× | 0.99 |
| lilac-2017 | 2017-12 | 0.32 | 0.33 | 0.45 | 0.15 | 3.8× | 0.78 |
| canyon2-2017 | 2017-10 | 0.33 | 0.45 | 0.48 | 0.38 | 0.3× | 0.81 |
| mountain-2024 | 2024-11 | 0.35 | 0.36 | 0.36 | 0.31 | 1.0× | 0.97 |
| hill-2018 | 2018-11 | 0.39 | 0.38 | 0.43 | 0.21 | 3.7× | |
| franklin-2024 | 2024-12 | 0.39 | 0.40 | 0.61 | 0.18 | 3.4× | 0.79 |
| maria-2019 | 2019-10-30 | 0.45 | 0.46 | 0.54 | 0.31 | 0.2× | |
| blueridge-2020 | 2020-10 | 0.47 | 0.46 | 0.53 | 0.46 | 1.7× | |
| saddleridge-2019 | 2019-10-10 | 0.52 | 0.54 | 0.53 | 0.24 | 0.9× | 0.93 |
| silverado-2020 | 2020-10 | 0.52 | 0.52 | 0.53 | 0.37 | 1.6× | 0.95 |
| thomas-2017 | 2017-12 | 0.58 | 0.58 | 0.66 | 0.67 | 2.0× | 0.90 |
| woolsey-2018 | 2018-11 | 0.70 | 0.67 | 0.73 | 0.52 | 1.0× | 0.90 |
| creek-2017 | 2017-12 | 0.70 | 0.70 | 0.70 | 0.66 | 0.8× | 0.97 |
| **mean** | 12 storms | **0.393** | **0.400** | **0.454** | **0.315** | **2.07×** | **0.91** (all buildings) |

## The bars

Each fire is scored with its whole windstorm left out.

**Spread on the 19 fires, at 30 m:**

| Measure | ELMFIRE | Bar |
|---|---|---|
| Mean overlap | 0.393 | above 0.46 |
| Gain on ELMFIRE, resampling whole windstorms | | 90 % interval clear of zero |
| First 12 hours (the 14 fires with an early map) | 0.38 | above 0.44 |
| Modelled area against real, geometric mean | 2.01× | between 0.67× and 1.5× |
| Fires won by more than 0.01 | | at least 15 of 19, aiming for all, none lost by over 0.03 |
| Fires above the better wind ellipse | 15 of 19 | at least 17 |
| GOES pixels within 3 h, fires' median | 44 % | at least 55 % |
| GOES arrival error, fires' median | +1.7 h | within ±1 h |

**Why 0.46:** it's above 0.454, the most ELMFIRE's 12 settings reach even when the best is picked per
fire with hindsight. Beating it takes something those settings can't do. A gain that size is resolvable:
the study's own fit gained 0.055, with a 90 % interval of 0.034 to 0.076 resampling whole windstorms.

**Houses on the 11 training fires with inspections:**

| Measure | ELMFIRE's house layer | Bar |
|---|---|---|
| Ranking AUC, all buildings | 0.91 | above 0.91 |
| Share of losses in the riskiest 5 % | 44 % | at least 55 % |
| Homes expected against lost, median miss per fire | 2.7× off | under 1.7× off |

**Town, Palisades and Eaton** (no longer blind, so these are development bars):

| Measure | ELMFIRE | Bar, each fire |
|---|---|---|
| House AUC | 0.51, 0.70 | at least 0.85 |
| Expected lost against really lost | 137 of 6,619; 848 of 8,692 | within 0.5–2× |
| Lost structures reached | 1 %, 3 % | at least 60 % |
| Outlines burned per structure lost | 0.01, 0.2 frozen; 1.2, 13 with ELMFIRE's building spread | at most 3 |
| Overlap | 0.40, 0.39 | above the plain ellipse's 0.53 and the barred ellipse's 0.48 |

**The town must also stop.** On Mountain, at most 3 outlines burned per structure lost. ELMFIRE's runs
scored 3.3 with no building spread, 57 with heat-flux spread, and 199 with Hamada, which burned
Camarillo.

**The blind exam:**
- **Wildland:** mean overlap above ELMFIRE's frozen model on the same sealed fires, winning at least
  two thirds of them. Sealed fires may be easier or harder than the 19, so the head-to-head decides it.
  0.46 is the target.
- **Town:** the town bars above, on Tubbs, and above ELMFIRE's frozen model on every one.
- **Forecast wind, reported beside it:** the same runs on archived HRRR forecasts from 12–24 hours
  before, in place of analyses. Not part of the pass, because the size of the gap is the open question. Step 1
  found observed weather flatters a model.

## The blind test

**Town: the North Bay storm of 8 October 2017, sealed whole.** Tubbs is the scored fire: 5,656 structures
destroyed in CAL FIRE's inspections, and a run into Santa Rosa's streets. It has 26 GeoMAC maps, but only
one in its first 48 hours, at about hour 43, so its overlap rests on a single map, as Palisades' did. Nuns,
Atlas, Redwood, Sulphur, and Cascade start the same night and are sealed with it, so nothing is tuned on
that wind. Tubbs has never been run in this project.

**Marshall (Colorado, 30 December 2021) joins, scored on Louisville's parcels only.** Boulder County reports
1,084 homes destroyed, and the only per-building layer found is Louisville's public assessment: 3,499 parcels, 550
of them destroyed, about half the fire's losses. Only its shapes and damage field are used, never its owner fields. FEDS
has 3 steps there. Superior and the unincorporated areas stay out unless a layer appears. **Lahaina is out:** the
pipeline reads HRRR's CONUS files, which don't cover Hawaii.

**Wildland: fixed by rule, not by hand.** Southern California fires of 300 acres or more since 2017, from
step 1's table (203 records, 27 matching names already used; some blank names are known fires, so
stage 1 matches on date and place as well). A candidate must:
- not share a windstorm with the 19 or the January 2025 fires (this removes Skirball and Liberty, for
  example);
- have HRRR's 90th-percentile wind reach 8 m/s in its first 12 hours (the lowest of the study's 23 fires is
  Maria, at 8.4);
- have at least 2 maps in its first 48 hours that pass the GOES check, reported as a count only.

Half the qualifying windstorms are then drawn with NumPy seed 20261103 and sealed, the rest going to the
fit. The draw must seal at least 6 fires from 4 windstorms; if it can't, the pool widens to the rest of
California.

**Sealed on 3 November 2026, seed 20261103, by `scripts/fire_engine/seal.py`.** 13 fires in 10 windstorms qualified, and
half the windstorms were drawn. Nobody has seen these fires' scores or maps, and their logs stay unread until the exam.

| Windstorm | Fires |
|---|---|
| June 2017 | Manzanita, Placerita |
| December 2023 | South |
| October 2024 | Felicia |
| June 2025 | Ranch |
| August 2025 | Rosa |

The town test's sealed storm is every California fire north of 37.5° N discovered from 8 to 11 October 2017, listed in
`data/fire-engine/sealed.json` with Marshall.

**ELMFIRE's comparison run:** the frozen model runs once on the sealed fires, with the same inputs, after
this model is locked. It's a benchmark, not a dependency.

## Stage 1: test and data

- Seal the fires above.
- Build the scorer and reproduce the benchmark: every frozen row, 0.400, and 0.393.
- Take the pipeline past Southern California. It hard-codes UTM zone 11 and Pacific time,
  California's crop files, and GeoMAC's Pacific-time quirk. Tubbs is in
  zone 10, and Marshall in zone 13 and Mountain time.
- Count and fetch the fit set, statewide:
  - **Maps:** GeoMAC 2017–2019, FEDS 2018–2021 (the API returned nothing for California in 2017 or 2022–25),
    and NIFC's archive 2022–25, all through the GOES check.
  - **The count, 3 November:** 83 fires in 55 windstorms: the study's 23 and 60 new. 81 register records met the map and
    wind rules. Taking out the 6 in the North Bay storm left 75, of which 66 passed the GOES check, and 6 of those
    were sealed. 32 of the 83 are in Southern California, and 36 of the 60 new fires have only FEDS maps.
  - **Town fit:** 35 fires listed: CAL FIRE's single-start fires since 2017 with 100 or more destroyed, outside
    the sealed storm, such as Camp (18,804 destroyed), Palisades, Eaton, Woolsey, Glass, and Thomas, plus the
    study's smaller fires with inspections. A fire counts only if its town burned within the run. 25 have half
    their losses on a map by hour 48, and all 25 have inputs. 7 more reach it by hour 96 and would need longer runs.
  - **Containment:** ICS-209-PLUS daily reports (1999–2020, large fires only). 39 of the 60 new fires link to them.

**Gate:** the scorer reproduces the benchmark exactly, the sealed list is written, and the fit set is
counted. Passed on 3 November ([results](experiments.md#fit-set-and-sealed-fires)).

## Stage 2: the core at 30 m

- **Language:** CUDA C++ kernels, with a thin Python driver. The core uses no framework.
- **Front:** a narrow-band level set updating only active tiles, stepping through hourly HRRR.
- **Physics, from the published work:** Rothermel 1972 with Albini 1976 and Andrews 2018 (RMRS-GTR-371),
  Scott and Burgan 2005 fuels, Alexander 1985 ellipses, wind reduction, Simard and NFDRS dead moisture,
  Cruz 2005 crown fire, and ember particles carried on the wind.
- **The wind's part of the spread is a contest, added on 3 November.** No published law is shown to beat it across fuels at wildfire scale, so Rothermel's wind term, a
  wind law fitted to the fit set, and Rothermel with a fitted power of the wind each get a fit, and the score
  with windstorms left out picks. Rothermel's no-wind rate, slope and intensity stay until something beats them.
  No law clearly won on 4 November, so Rothermel goes forward and the contest runs again once containment exists.
- **Ensemble:** 8 members, with a cell burned once most have burned it. This is the study's own rule, so
  the scores compare directly.
- **Tests:** Rothermel against published values; a circle on flat calm ground; an ellipse in steady wind;
  slope; no spread across non-fuel without embers.
- **Fitting:** at most 20 shared parameters to start, because the fit set is under 100 fires: spread by fuel
  group, wind reduction, moisture, embers, and crown fire.
  - A cell's arrival is the travel time along the path that reached it, so each cell can inherit its
    parent's sensitivity to every parameter and add its own, at an estimated twice a run's cost.
  - A gradient-free search (CMA-ES) then checks the answer from other starting points.
  - **What ran instead:** a Latin hypercube and one CMA-style step, 384 settings in all. One member's luck moved a setting's
    score as much as the best settings differ by, so one member names the finalists and 8 members choose among them.
- **Outputs:** the study's layout under `data/fire-engine/<fire>/models/`: arrival hours in `<run>.npy`, flame
  and ember flux in `extra/<run>.npz`, and building arrival in `buildings/<run>.npy`.

**Checkpoint, not a goal:** unfitted, at least ELMFIRE's unfitted 0.346, which shows the physics is right.

**Gate:** above 0.37 with windstorms left out, before any containment. At most 30 s per member on Woolsey
(estimated at about 10 s; ELMFIRE took 15–40 minutes a run there). Passed on 4 November, at 0.400 left out, tying ELMFIRE
([results](experiments.md#spread-only)).

## Stage 3: town and containment

- **Town graph:** a node per building outline, with edges to neighbours within about 100 m. A building's
  chance of igniting each step rises with flames nearby, embers landing, burning neighbours (by gap and
  wind), and vegetation between them.
  - 1 m first-return lidar gives roof and tree heights, only where a survey predates the fire. Bare-earth
    tiles give slope and ground shape.
  - Fitted on final losses across town fires and on survivors, 499,152 buildings in the 11 training fires
    alone. It must learn from places that didn't burn, or it burns Camarillo again.
- **Stopping and containment:** a chance that each stretch of perimeter is held, from flame length, road
  access, time since ignition, and how overwhelmed the day is. Step 1's risk model supplies the day's
  rank. It stays as it is: it passed, and it doesn't depend on ELMFIRE. Members draw caught or not caught,
  which is what lets the median shrink on fires likely to be caught.

**Gate:** above 0.42 on the 19 fires, the town bars on Palisades and Eaton, and Mountain's stop bar.

**The hard part:** this is research, and no operational tool does it well. There's published work on
building-to-building spread (SWUIFT, FSRI's experiments), but no graph model was found that has been validated against real
building losses.

## Stage 4: fuels

In order, each kept only if it raises the left-out score:
1. Orchards that burn in a gale and not in a breeze, which neither single fuel choice captured.
2. Recent burn scars, from the perimeter history, since LANDFIRE's editions lag.
3. Developed cells that are really yards and hedges, from canopy and imagery taken before the fire.
4. Live fuel moisture from Sentinel-2, which step 1 lists as missing.
5. A small learned correction from imagery and canopy, if the rest leave a clear pattern.

**Gate:** all the spread bars, including above 0.46.

## Stage 5: does local wind matter?

Run the core on HRRR and on an earlier wind solver's WindNinja-style variant from
the LA backtest (`10m-ratio`), everything else equal.

**Gate:** a gain of at least 0.02 with the 90 % interval clear of zero earns a separate plan for a GPU LES
and a network trained to reproduce it, with a bar of beating HRRR's 2.32 m/s error at the 49 LA stations.
Otherwise wind stays on HRRR. A null result doesn't prove local wind is irrelevant, since this solver has
limits, but it puts that large build behind everything else, at an estimated weeks of GPU time per region.

## Stage 6: 10 m, then the exam

- **10 m:** 3DEP terrain with fuels downscaled by canopy. Kept only if it beats 30 m by at least 0.01 with
  the interval clear of zero. Otherwise 30 m ships: resolution isn't the goal.
- **Lock:** tag the code and fitted numbers, and write down the run command.
- **Exam:** fetch the sealed inputs, run this model and ELMFIRE's frozen model once each, score, and publish the result
  whichever way it goes.

## Running it

- **Machine:** one workstation with an RTX 3090 (24 GB).
- **GPU budget, measured in stage 2:** one set of numbers on the fit set's 83 fires takes about 1.2 minutes with one
  member and 5.7 with 8, so fits run on every fire.

## If it falls short

- **A stage misses its gate:** diagnose and retry. After two tries, stop and review rather than
  move the bar.
- **0.46 isn't reached:** the likely cause is the caught-early fires. Tick's best ELMFIRE setting is 0.16, and
  the study found overruns track final size, not weather (rank correlation −0.76 against about −0.2 for wind).
  If nothing predicts which fires get caught, a single median can't score well on them. That would be reported,
  with caught and not caught shown as a range.
- **The exam fails:** no retake on those fires. As with Palisades and Eaton, they become training data, and a
  new attempt needs new sealed fires. Whatever passed is kept, and what didn't is reported.
- **In all cases:** no accuracy claim beyond what the exam scored.

## Design decisions

1. **The bars** can change until the first core score is seen.
2. **Tubbs is sealed**, not used for training. It's the best blind town fire
   with damage data known to be available. The cost is one fewer deep-town fire in the fit.
3. **ELMFIRE runs once at the exam** as the comparison. It's a benchmark only.
4. **The fit set is wind-driven California fires,** decided on 3 November. It uses the blind test's wind
   rule: 83 fires rather than roughly 270, because fires that weren't wind-driven could pull the shared
   numbers away from the fires being scored. Other western states are the next place to look if the fit proves
   too thin.
