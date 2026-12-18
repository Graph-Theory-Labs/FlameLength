# Blind exam: wildland fires

13 November 2026. The entry, the pass rule and the procedure were written before any sealed fire was opened, and the result was
added afterwards. The exam runs once ([plan.md](plan.md), rule 4).

> **Edited for release.** Conversation and internal details were removed, and some wording was simplified. The pass rule, the
> procedure and the results are unchanged.

## What's examined

- **The wildland part only.** That's the six sealed fires in five windstorms that [plan.md](plan.md) lists: Manzanita and
  Placerita (June 2017), South (December 2023), Felicia (October 2024), Ranch (June 2025) and Rosa (August 2025).
- **The town part stays sealed:** the North Bay storm of October 2017, with Tubbs, and Marshall. The town model isn't ready, and
  this exam doesn't open them.

## The entry, chosen before opening

**`fit5`'s wind law,** with the pick made with nothing left out, which is the one a new fire would get: `wind2` 53 in
`fit5/chosen.json`. It runs as `fit.final` runs the 19: 8 members on the settled seeds (1054 to 1061), holding on and no runaway
stop, to the last map plus an hour or 48 hours, whichever comes first.

**Why the wind law and not Rothermel.** The two tie on overlap, so they were compared on the plan's spread bars, left out by
windstorm on the 19:

| Bar | Wind law | Rothermel, backing on |
|---|---|---|
| Mean overlap, above 0.46 | 0.448 | 0.450 |
| Gain on ELMFIRE, 90 % interval clear of zero | +0.055 (+0.003 to +0.100), passes | +0.057 (−0.002 to +0.113) |
| First 12 hours, above 0.44 | 0.462, passes | 0.396 |
| Area, 0.67–1.5× | 1.52× | 1.03×, passes |
| Fires won by more than 0.01, at least 15, none lost by over 0.03 | 14 won, 2 lost | 15 won, 4 lost |
| Above the better wind ellipse, at least 17 | 18, passes | 16 |
| GOES pixels within 3 hours, at least 55 % | 54.5 % | 40 % |
| GOES arrival, within ±1 h | +1.6 h | +5.2 h |

The wind law passes three of these and Rothermel one, and the wind law's timing is far closer. **Rothermel with backing on**
(`rothermel2` 2 with backing held on, as re-gated) also runs. It's reported beside the entry and isn't part of the pass.

## The comparison

ELMFIRE's frozen model, as the plan sets: the study's `final` setting (`g-a075-s12-orch`, spotting, crops, its containment), 8
seeds, 48 hours. It runs once on the same fires with the same inputs, after `fit5` has run and its scores are on disk. It runs
through the study's own function.

## The pass, set now

Each fire is scored with the study's scorer (`scoring.score_maps` and `per_fire`), at 30 m, on its maps in the first 48 hours
that pass the GOES check. Each fire counts once.

**`fit5` passes** if its mean overlap is above ELMFIRE's frozen model on the same fires, **and** it wins at least two thirds of
them. A win is a higher overlap. 0.46 is the target, reported.

**If a fire can't be scored,** because its inputs can't be built or no map passes the GOES check, it's dropped for both models and
reported. The pass then reads on the fires left, two thirds of them rounded up.

**Reported beside it, not part of the pass:**
- each fire's overlap, area, first 12 hours and maps for both models;
- the gain's interval from resampling the five windstorms, though five storms make it wide;
- GOES arrival for both models;
- Rothermel with backing on;
- any fit fire that could share a storm with a sealed one (within 3 days and 800 km). Sealing took whole windstorms, but the fit
  added fires from across California.
- **Forecast wind** follows the scored exam: the same runs on HRRR forecasts from 12 to 24 hours before. HRRR's archive keeps 48
  hours of forecast only at some hours and only since 2018 to 2020, so the 2017 fires may not be covered. Whatever can run is
  reported, and none of it is part of the pass.

## Procedure

1. **Lock.** Write a SHA-256 list of the code and `fit5`'s fitted files ([exam-lock.sha256](../bench/exam/exam-lock.sha256)). The runner must
   reproduce `fit5`'s stored scores on the 19 for both laws exactly before any sealed fire is opened.
2. **Check ELMFIRE's run.** The frozen model, run from a scratch copy of one study fire's inputs, must reproduce its stored
   arrival grid.
3. **Unseal the six wildland fires only:** move their folders back from `sealed/`, then build their inputs as the fit fires' were
   built.
4. **Run `fit5`,** both laws, and save the scores. Then run ELMFIRE, then score.
5. **Write it up whichever way it goes.**

**Before opening (13 November):**
- **`fit5` reproduces.** The runner matches `fit5`'s stored scores on the 19 for both laws exactly; the largest difference is 0.
- **ELMFIRE reproduces on this machine, though not the stored grid.** The frozen runs were made on an arm64 Mac, and this
  machine runs ELMFIRE built for x86.
  - On 3 November that build was compared across the 19 ([x86-build-check.csv](../bench/scores/elmfire/x86-build-check.csv)): a mean overlap shift of +0.0004,
    spread 0.008, at most 0.026 on any fire, with no bias.
  - Maria, run from a scratch copy of its inputs, has inputs and decks identical to the frozen run, and every member matches the
    x86 run of 3 November exactly.
  - So the comparison is the x86 build, the only one that runs here. Step 2's check now means this.
- **A dry run on two fit fires** (East and Fay) went through `run`, `elmfire` and `score` end to end. Its outputs are deleted.
- **The lock is written last,** just before opening, so it covers the code that runs.

**After opening, before any run (13 November, 7:55 am onward):** the six fires were opened at 7:55 am, with the town storm and
Marshall left sealed.
- **Manzanita and Placerita can't be built.** HRRR's archive has an outage in late June 2017.
  - Manzanita is missing both the analysis and the previous hour's 1-hour forecast for 34 of its hours, from 07:00 UTC on 27 June
    to 16:00 on 28 June. 23 of them have no forecast at all.
  - Placerita is missing 15 hours, which only forecasts 2 to 15 or more hours old could fill.
  - The pipeline's fallback, used for every fit fire, is the previous hour's 1-hour forecast.
- **As the rule above sets, both are dropped for both models.** A deeper fallback would put forecasts up to half a day old into
  the scored runs, which is the forecast-wind question this exam reports separately.
- **The exam is therefore four fires in four windstorms:** South, Felicia, Ranch and Rosa. `fit5` passes with a mean above
  ELMFIRE's and at least 3 of the 4 won.
- Manzanita and Placerita become training data like the rest, and no score of theirs is seen here.

## What follows

- **If it passes,** the model has earned confidence on fires nobody tuned on.
- **If it fails,** there's no retake on these fires. They become training data, and a new attempt needs new sealed fires. Either
  way, no accuracy claim goes beyond what the exam scored.

## Result (13 November): `fit5` fails the exam

`fit5` ran at 8:49 am, and its scores were written before ELMFIRE ran (8:50 to 9:07 am). No fit fire could share a storm with an
exam fire.

| Fire | Real area at last map | `fit5` wind law (entry) | ELMFIRE frozen | Rothermel, backing on (beside) |
|---|---|---|---|---|
| Felicia (October 2024) | 159 ha, hour 28 | **0.001**, 2,668 ha | 0.023, 13,360 ha | 0.032, 4,557 ha |
| Ranch (June 2025) | 1,698 ha, hour 18 | **0.290**, 15,258 ha | 0.095, 27,111 ha | 0.455, 9,048 ha |
| Rosa (August 2025) | 671 ha, hour 28 | **0.084**, 14,591 ha | 0.064, 21,473 ha | 0.085, 16,653 ha |
| South (December 2023) | 1,097 ha, hour 28 | **0.172**, 6,935 ha | 0.205, 8,399 ha | 0.334, 6,312 ha |
| **Mean overlap** | | **0.137** | **0.097** | 0.226 |
| Area, geometric mean × real | | 10.4× | 18.3× | 5.5× |
| First 12 hours | | 0.146 | 0.101 | 0.252 |
| GOES arrival, median error; share within 3 h | | +1.2 h; 56 % | +0.2 h; 65 % | +2.2 h; 63 % |

- **The pass: fails.** The mean is above ELMFIRE's (0.137 against 0.097, gain +0.040, 90 % interval −0.025 to +0.138). But the
  wind law wins only 2 of the 4 fires (Ranch and Rosa), where the pass needs 3. It loses Felicia and South. The target of 0.46 is far
  off.
- **Rothermel with backing on, which wasn't entered, beats ELMFIRE on all four** (0.226). It was set aside before opening, on the
  19's bars, so it doesn't count. With four fires it's a pointer, not a result.

**What happened.** All four fires stopped small: 159 to 1,698 hectares, caught within a day. Every model ran 5 to 80 times larger.
This is the miss the error check found most common (fires that stop small), and the one [plan.md](plan.md) named as the likely
obstacle to 0.46: "If nothing predicts which fires get caught, a single median can't score well on them." The 19 are mostly
destructive fires that ran, so they flattered every model on this. Two starts are also off: Felicia's recorded start is 2.2 km
from its first map, and South's 1.8 km. That's why the wind law has no overlap at all on Felicia's early maps.

**What follows, as set:** no retake on these fires. They become training data with Manzanita and Placerita, and a new attempt
needs new sealed fires. No accuracy claim goes beyond what this exam scored. The town part stays sealed.
