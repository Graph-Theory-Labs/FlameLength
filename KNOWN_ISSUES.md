# Known issues

Known defects, limitations and unverified parts of FlameLength 0.1.0. Scores and methods are in [bench/](bench/README.md),
and the experiments cited here are summarized in [docs/experiments.md](docs/experiments.md).

- [Accuracy](#accuracy)
- [Running the model](#running-the-model)
- [Ensembles](#ensembles)
- [Physics](#physics)
- [CUDA engine](#cuda-engine)
- [WebGPU engine and demo](#webgpu-engine-and-demo)
- [Benchmark](#benchmark)
- [Not yet verified](#not-yet-verified)

## Accuracy

### The model failed its blind exam

On four fires kept sealed until the model was final, FlameLength's mean overlap was 0.137 and ELMFIRE's was 0.097. It won
two of the four fires and needed three. The gain of 0.040 has a 90% interval of −0.025 to +0.138, so the exam doesn't
show that FlameLength is better than ELMFIRE. See the [exam results](bench/README.md#blind-exam).

### Contained fires run far too large

Nothing in the model predicts which fires crews will contain, and most fires are contained. All four exam fires were
contained within a day, and the model burned 6 to 22 times their mapped area.

The CUDA engine has a holding term: a chance that crews hold each stretch of the perimeter, which falls with flame
length, wind and distance from a road. It is an empirical rule fitted on fires, not a published model. It was on during
the exam. Making it depend on the day's conditions didn't help ([details](docs/experiments.md#holding-by-day)).

### Towns don't burn

A fire front stops at the edge of a town unless embers carry it across. The CUDA engine has an experimental model that
spreads fire between buildings, but it doesn't work: it missed every acceptance criterion except one, which it met by
burning almost nothing ([details](docs/experiments.md#holding-and-towns)). Its inputs aren't in the data bundle, because they are built from
CAL FIRE damage inspections whose terms are unconfirmed. Its blind test hasn't been run.

### Scores are lower outside California

On 84 windy fires in ten other western states, mean overlap was 0.23 with the wind law and 0.22 with Rothermel, compared
with 0.37 on California's windy fires. The wind law burned 2.6 times too much area. Refitting on both regions found no
single set of parameters that worked for both ([details](docs/experiments.md#refit-with-western-states)).

### Forecast skill is unknown

Every run uses HRRR analyses, which describe the weather after the fact. The model has never been run on a forecast.

## Running the model

- **Custom fires aren't supported.** Inputs exist only for the fires already prepared. There is no tool to build them for
  an arbitrary place and date.
- **The grid depends on the known outcome.** Each fire's window is its mapped perimeters plus 6 km. A run that reaches
  the edge stops there without a warning.
- **Fires start from a single point.** A run can't start from a mapped perimeter.
- **NVIDIA GPUs only.** The engine needs compute capability 8.0 or newer, and `nvcc` at run time. There is no CPU
  fallback.

## Ensembles

The spread between members is not a measure of forecast uncertainty. All members share the same ignition point, start
time, weather and fuel moisture. They differ only in random seed, which decides where embers land and which stretches of
perimeter are held.

Members in a batch also share a time step, the shortest that any of them needs. Arrival times can therefore differ
slightly between a member run alone and the same member in a batch. The tests allow 0.02 hours.

## Physics

### Spread

- The wind law isn't a published model. It replaces Rothermel's wind term with a share of the 10 m wind, starting from
  Cruz and Alexander's (2019) 10% rule of thumb, with a fitted share for each fuel group, a wind exponent and a decay with
  moisture.
- The two spread laws disagree on some fires. Their means on the 19 benchmark fires are close (0.448 and 0.450), but on
  Mountain they score 0.39 and 0.13. Their median arrival errors against GOES are 1.6 and 5.2 hours.
- The slope factor has no cap. Eaton's inputs include burnable cells as steep as 67°, where the slope term multiplies the
  no-wind rate a hundredfold or more.
- Backing at the no-wind rate changes the fire ellipse, so the ignition cell is no longer at its rear focus as in
  Richards' geometry.
- The flank guard, which keeps flanks from slowing as wind rises, is an empirical rule. See
  [flank spread](docs/experiments.md#flank-spread).
- Strips of non-fuel up to two cells (60 m) wide are crossed at 0.05 to 0.12 of the neighboring fuel's rate. This is a
  fitted rule based on Wilson's (1988) firebreak experiments, which may not cover breaks that wide.
- Fires start at full speed, with no build-up phase.

### Crown fire and embers

- Crown fire is decided from the head's intensity for every direction of spread, and a fixed half or all of the canopy
  burns.
- The ember distance coefficients, from Sardoy et al. (2008), were entered from memory and haven't been checked against
  the paper.

### Fuel and weather

- Live fuel moisture is constant for every fire and season: 30% herbaceous, 60% woody and 90% foliar.
- Dead fuel moisture has no memory. The 1-hour and 10-hour values are fixed multiples of the current hour's equilibrium
  moisture, with no time lag and no effect of sun, shade or aspect.
- Wind is HRRR's 3 km grid interpolated to 300 m, with no terrain channeling or gusts.
- Missing HRRR analysis hours are filled with the previous hour's 1-hour forecast.
- Fuel maps lag behind conditions. LANDFIRE's 2016 edition is used for every fire from 2017 through 2022, and recent burn
  scars are missing.
- Missing elevation is filled with the window's median, which creates false cliffs at the coast.
- Road distances use OpenStreetMap as of November 2026, so a fire can be held at a road built after it burned.

## CUDA engine

- **Tiles stay active after burning out.** A tile's `wake` time is lowered when an ember will land in it and is never
  reset, so the tile stays active for the rest of the run. This costs time but doesn't affect results. The WebGPU engine
  does the same.
- **One time step covers the whole grid.** The fastest cell sets the step for every tile and member. A NaN or runaway
  rate in one cell stalls the run, and nothing guards against it.
- **The level set is never reinitialized** to a distance function.
- **Failed CUDA calls leak GPU memory.** Error paths return without freeing the run's allocations.
- **Burned cells are recomputed.** Each refresh recalculates rates for every cell in an active tile. With the flank guard
  on, that is 22 evaluations of the head per cell.
- **Weather uses more memory than it needs.** HRRR's 3 km fields are stored on a 300 m grid, about 100 times the data.
- **Test tolerances are loose.** The tests accept head distance within 6%, breadth within 12% and a no-wind radius within
  5%.
- **Rothermel's model is only checked against Anderson's 13 fuel models.** Eleven are within 11%. Models 5 and 7 are off
  by −19% and +30%. The 13 models were entered from memory, and the 40 Scott and Burgan models haven't been checked
  against published rates.
- **The fitting scripts read their configuration from environment variables at import,** so each process can work on only
  one fit.

## WebGPU engine and demo

The [live demo](https://flamelength.com/demo/) runs the [WebGPU engine](web/README.md), which differs from the model that
was benchmarked.

- **No holding term or town model.** The fitted parameters assume holding, so fires spread further without it. On windy
  fires, the wind law burns 4.51 times the mapped area without holding and 2.56 times with it. Rothermel burns 1.17 times
  without and 0.80 times with ([details](docs/experiments.md#conditioning-on-wind-and-moisture)).
- **The stock ember rate is very high.** It is 5.0, compared with fitted values of 0.0032 to 0.0355, and has no documented
  source. At 1.6 MW/m or more, every igniting cell throws the maximum number of embers.
- **The stock settings cross thin fuel breaks at full speed.** The fitted factor is 0.05 to 0.12. These strips are 8 to
  12% of burnable cells in the demo's three fires.
- **The stock settings haven't been benchmarked** against the fitted parameters.
- **Agreement with the CUDA engine is untested.** There are no automated tests and no stored comparison. Exact agreement
  isn't possible, because the browser uses half-precision inputs and a rounded fuel table.
- **Results can vary between devices.** GPUs round `pow`, `exp`, `log` and `cos` differently, and a small difference can
  move where an ember lands.
- **Each run has one member,** so its score isn't comparable with the benchmark's 8-member scores.
- **GPU errors aren't handled,** including lost devices, failed allocations and rejected shaders.
- **Grid size is limited** to 3.36 million cells, about 55 km square, by WebGPU's default buffer size. Work is always
  dispatched in 1,024 workgroups, whatever the GPU.

## Benchmark

- **The 19-fire comparison isn't blind.** Parameters were chosen without each fire's windstorm, but the model's design was
  developed over at least three rounds of scoring on the same fires.
- **The samples are small.** The 90% interval on the gain over ELMFIRE is about 0.1 wide, and the random seed alone can
  move a setting's mean by about 0.01.
- **Mapped perimeters have errors.** Some are satellite outlines that NASA describes as experimental. Thomas and Rye have
  only two perimeters in their first 48 hours. Two exam fires, Felicia and South, have reported start points 2.2 km and
  1.8 km from their first perimeters.
- **ELMFIRE's configuration was chosen for this benchmark** and isn't its developers' operational setup. See
  [ELMFIRE configuration](bench/README.md#elmfire-configuration).
- **The exam records weren't independently timestamped,** so their dates can't be verified.
- **Recomputing the fitted parameters depends on SciPy.** The records store row numbers in a seeded Latin hypercube, not
  values. This works with SciPy 1.18.1, and other versions haven't been checked.
- **The test machine had memory errors.** Single-bit errors with no known cause were found during development
  ([details](docs/experiments.md#memory-errors)). The chosen settings from that stage were rerun and matched, and the final benchmark
  scores were reproduced exactly, but not every score from the parameter searches was rechecked.
- **Run times were measured on one GPU,** an RTX 3090.

## Not yet verified

- Coefficients from Sardoy et al., the FBP System and Wilson against the original papers
- The WebGPU engine in Safari and Firefox, on phones and on integrated GPUs
- Which license, if any, covers the NIFC and NASA perimeters. [DATA-CREDITS.md](bench/DATA-CREDITS.md) records what each
  source says
