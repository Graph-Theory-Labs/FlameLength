# Experiments

A summary of the experiments behind FlameLength, run from 3 to 13 November 2026. The goals and acceptance criteria are in
[plan.md](plan.md), and the blind exam is in [exam.md](exam.md).

Unless noted, scores are the mean Sørensen overlap on the 19 benchmark fires, with each fire's windstorm held out of the
fit. ELMFIRE scores 0.393 on the same basis. See the [benchmark](../bench/README.md#method) for the method.

| Fit | Change | Wind law | Rothermel | Outcome |
|---|---|---|---|---|
| `fit` | Spread only | 0.379 | 0.400 | Tied with ELMFIRE |
| `fit3` | Holding and a town model | 0.378 | 0.381 | Missed its target of 0.42 |
| `fit4` | Fire crosses thin fuel breaks | 0.387 | 0.398 | Missed its target of 0.42 |
| `fit5` | New fire shape, flanks don't slow in wind | 0.448 | 0.450 | **Released model** |
| `fit6` | Refit with ten more western states | 0.399 | 0.406 | Not adopted |

Two further experiments, on [holding](#holding-by-day) and [spread](#conditioning-on-wind-and-moisture), were stopped
before a refit because their inputs didn't explain the model's errors.

## Fit set and sealed fires

The fit set has 83 California fires in 55 windstorms: 23 from an earlier ELMFIRE study and 60 new ones. The new fires are
calmer, with a median 90th-percentile wind of 9.4 m/s in their first 12 hours, compared with 15.9 m/s for the original 23.

Six fires in five windstorms were sealed for the blind exam, drawn from 13 eligible fires in 10 windstorms. A second set,
for a future test of the town model, is the North Bay storm of October 2017 and the Marshall Fire.

There was one lapse. After the draw, a batch job began re-downloading perimeter files for two sealed fires, Manzanita and
Placerita, because their folders had moved. It was stopped and the files were deleted. Nobody viewed a map, score or log
from them, and the download script now skips sealed fires.

## Spread only

The first engine combined Rothermel surface spread, crown fire and embers, with nothing to stop a fire. Three versions of
the wind's effect on spread were fitted:

| Spread law | Overlap | Area ratio | Gain over ELMFIRE (90% interval) |
|---|---|---|---|
| Rothermel | 0.400 | 0.70 | +0.007 (−0.049 to +0.067) |
| Fitted wind law | 0.379 | 1.00 | −0.014 (−0.064 to +0.031) |
| Rothermel with a fitted wind exponent | 0.376 | 0.57 | −0.017 (−0.070 to +0.039) |

The engine was much faster than ELMFIRE, at 3.0 s for 8 members over 48 hours of the Woolsey Fire, but no more accurate.
It was weaker in the first 12 hours (0.274, compared with 0.38). Small fires ran too large and large fires too small.

## Holding and towns

`fit3` added the holding term, which lets crews stop stretches of the perimeter, and a model that spreads fire between
buildings.

- **Holding** stopped windstorm fires that crews couldn't hold in reality. Switching it off raised Creek from 0.368 to 0.515
  and Woolsey from 0.344 to 0.432. The first-12-hour score was 0.384 for the wind law, compared with 0.274 for the previous
  fit's Rothermel model.
- **The town model failed.** It expected 54 of the 6,619 structures lost at Palisades and 138 of the 8,692 at Eaton. Its
  AUC for ranking which buildings burn was 0.49, no better than chance, compared with 0.91 for the earlier study's
  house-loss model. Parameters that burned enough of Palisades burned far too much in fires that lost few buildings.

## Thin fuel breaks

In some fires, more wind produced a smaller modeled fire. With holding and embers off, this happened in all 40 comparisons
for Saddleridge and 37 of 40 for Thomas. One cause was roads and other thin strips of unburnable cells, which stalled a
long, narrow fire.

`fit4` lets fire cross strips up to two cells (60 m) wide at a fitted share of the neighboring fuel's rate. Fires that had
stalled gained, others overran, and the mean barely moved.

A wind response check was added to measure the original problem. It runs 31 windy fires from five start points each at 0.8,
1, 1.25 and 1.5 times the recorded wind, and counts comparisons where more wind burns at least 2% less area. Stops at the
sea, the edge of the grid, rock or green crops are not counted as failures.

| Failures out of 1,860 | Wind law | Rothermel |
|---|---|---|
| `fit4` | 157 | 319 |
| `fit5` | 12 | 46 |
| `fit5`, excluding fires stopped by towns | 0 | 2 |

## Flank spread

Most of the remaining failures had a single cause: the modeled flanks slowed as wind rose. Alexander's (1985) length-to-breadth
curve climbs faster with wind than the head's spread rate does, so the flank rate falls. Once a town or the sea stopped the
head, more wind meant less growth.

Published evidence doesn't support this behavior:

- No experiment or wildfire in the literature reviewed shows the absolute flank rate falling with wind on flat ground. In
  Fons's wind tunnel fires, analyzed by Anderson (1983), it rose from 0.43 to 0.93 ft/min between 2 and 10 mph.
- Alexander limited his curve to winds of 50 km/h. The Canadian FBP System replaced it in 1992 with one that levels off.
- With its head blocked for an hour, the 2009 Kilmore East fire still burned 9,752 ha, compared with 10,068 ha the hour
  before (Cruz et al. 2012).

Flank rates were also measured from isochrone maps of CSIRO's 1986 Annaburroo grass fires, using 73 unobstructed flanks on
48 fires. They showed no clear trend with wind between 3 and 11 m/s: the fitted exponent was −0.28, with a 95% range of
−1.0 to +0.37. Every fire shape rule tested overpredicted sideways growth in these small, short fires, by 3 to 12 times.

`fit5` made three changes:

- FBP's length-to-breadth curves replace Alexander's.
- A guard keeps the flank rate from falling as wind rises, or below the no-wind rate.
- Backing fire can spread at the no-wind rate. The fit chose this for the wind law but not for Rothermel, which scored
  0.456 without it. It was then turned on for Rothermel as well, at a cost of 0.006, because 22 wind response failures in
  open ground remained without it and 2 with it.

Both spread laws scored higher on the benchmark than any earlier fit, though still below the 0.46 target. Canyon 2
contributed the largest gain. Without it, both improved by about 0.036.

## Holding by day

Holding treats every day alike, so this experiment asked whether conditions on the day explain which fires the model
overburns. Inputs included Red Flag Warnings, HRRR wind, gust and boundary-layer depth, and national and regional
preparedness levels.

On 62 fires outside the benchmark's windstorms, no input had the required correlation with the model's area error (a
Spearman ρ of −0.25 or stronger). Most pointed the wrong way. The strongest was boundary-layer depth under Rothermel, at
+0.32. The same conditions do predict how large real fires become, but the model already burns more on those days.

A follow-up delayed holding until daylight for fires that started at night. It changed the best score by 0.001 for the wind
law and not at all for Rothermel. Holding was left as fitted in `fit5`.

## Conditioning on wind and moisture

This experiment asked whether the spread rate should vary with wind and fuel moisture beyond what the spread laws already
include. It used 115 windy fires: 31 in California and 84 in ten other western states.

Neither wind nor moisture explained the area error. The strongest correlation was 0.11, and the search required 0.25, so no
refit was run. The two spread laws missed the same fires in the same way (ρ 0.85 to 0.88), which points to their shared
inputs or to missing processes such as suppression.

The runs also measured the effect of holding, and the model's performance outside California:

| Spread law | Holding | Overlap, California | Overlap, other states | Area ratio |
|---|---|---|---|---|
| Wind law | On | 0.373 | 0.228 | 2.56 |
| Wind law | Off | 0.336 | 0.196 | 4.51 |
| Rothermel | On | 0.374 | 0.218 | 0.80 |
| Rothermel | Off | 0.356 | 0.219 | 1.17 |

## Error analysis

The 30 lowest-scoring of the 115 windy fires were reviewed individually and compared with the 10 highest. Of the 30, 27
were outside California.

- **Fires that stopped small (12 of 30).** The real fires stopped at 123 to 917 ha in grass and shrub, while the model
  usually burned 8 to 70 times as much. None of the 10 best-scoring fires were of this kind.
- **Wrong start point or wind (13 of 30).** Six fires burned 1.9 to 3.2 km from their recorded start. Six grew against
  HRRR's wind direction, and in one HRRR's wind was far too light.
- **Fuel maps.** Two fires burned through wheat country that the fuel map treats as unburnable. Rothermel barely spreads in
  timber litter. Fuel problems were as common among the best-scoring fires, so they don't explain the misses.

Each fire was assigned a main cause using rules written beforehand. Those rules were overridden for 10 of the 30 fires
after their maps were reviewed, so the counts of main causes are a judgment and not a measurement.

## Refit with western states

`fit6` refitted the model on 337 fires, 63 in California and 274 in other western states, after removing fires with
unreliable start points or perimeters. It also let dry farm fields burn. To replace `fit5`, it had to gain at least 0.02 on
windy fires, with a 90% interval above zero.

| Fires | Wind law, `fit6` | Wind law, `fit5` | Rothermel, `fit6` | Rothermel, `fit5` |
|---|---|---|---|---|
| Windy, all (75) | 0.309 | 0.302 | 0.314 | 0.303 |
| Windy, California (27) | 0.390 | 0.412 | 0.369 | 0.410 |
| Windy, other states (48) | 0.264 | 0.240 | 0.283 | 0.242 |
| The 19 benchmark fires | 0.399 | 0.448 | 0.406 | 0.450 |

The gains were +0.007 (−0.022 to +0.030) for the wind law and +0.011 (−0.028 to +0.042) for Rothermel, so neither was
adopted. Scores improved in other states and fell in California. No single set of parameters worked for both.

## Memory errors

After the first fit, 2 of 8,875 stored files failed a checksum. Each had a single flipped bit in memory, and the copies on
disk were intact. The cause wasn't found. The 10 settings chosen in that fit were rerun in fresh processes on all 83 fires
and matched exactly (830 of 830 scores), as did a sample of 5 other settings (415 of 415). Not every score from the
parameter searches was rechecked.

## References

- Alexander (1985), [length-to-breadth ratios of elliptical fires](https://ostrnrcan-dostrncan.canada.ca/handle/1845/236428)
- Anderson (1983), [USDA Forest Service INT-305](https://archive.org/details/predictingwinddr305ande)
- Cruz et al. (2012), *Forest Ecology and Management* 284: 269 to 285
- Forestry Canada Fire Danger Group (1992), FBP System, [report ST-X-3](https://ostrnrcan-dostrncan.canada.ca/handle/1845/235421)
- Gould, Cruz and Sullivan (2023), *1986 Annaburroo Experimental Grassland Fire Data*, CSIRO, doi:10.25919/ycd3-w209
  (CC BY 4.0)
