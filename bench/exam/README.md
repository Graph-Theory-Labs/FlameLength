# Blind exam records

Files that fixed the model and the exam's rules before the sealed fires were opened on 13 November 2026. The exam is
described in [docs/exam.md](../../docs/exam.md), and its results are in the [benchmark README](../README.md#blind-exam).

## Files

| File | Written (Pacific) | Contents |
|---|---|---|
| `fit5/second.json` | 7 Nov, 4:44 pm | Parameter ranges for the fit's second round of candidates |
| `fit5/chosen.json` | 7 Nov, 11:59 pm | The setting chosen for each held-out windstorm, and with nothing held out |
| `fit5/code-snapshot/` | 10 Nov, 12:46 pm | Checksum, base commit and changed files for a snapshot of the fitting code |
| `exam-lock.sha256` | 13 Nov, 7:54 am | SHA-256 checksums of the two fit files and the 28 code files the exam could read |
| `exam-opened.json` | 13 Nov, 7:55 am | The fires opened, the time, and the lock file's checksum |

## Timeline

| Date | Event |
|---|---|
| 3 Nov | Acceptance criteria set and sealed fires drawn |
| 7 to 8 Nov | Model fitted, then scored on the 19 benchmark fires |
| 13 Nov | Entry and pass rule written. Stored benchmark scores reproduced exactly |
| 13 Nov, 7:54 am | Lock file written |
| 13 Nov, 7:55 am | Sealed fires opened |
| 13 Nov, 8:49 am | FlameLength run, with scores saved at 8:50 am |
| 13 Nov, 8:50 to 9:07 am | ELMFIRE run |
| 13 Nov, 9:09 am | Result written |

The entry was the wind law's setting with nothing held out: `wind2` row 53, with 8 members on seeds 1054 to 1061.

## Verification

The fit files match the first two entries of `exam-lock.sha256`:

```bash
sha256sum fit5/chosen.json fit5/second.json
```

Some records can't be verified from this repository:

- **Lock file checksum.** Two paths in `exam-lock.sha256` were shortened for release, so the file no longer matches the
  `lock` value in `exam-opened.json`. The checksums inside it are unchanged.
- **Code checksums.** They cover the private development code on the morning of the exam. The code was reorganized for
  release, so the files here don't match.
- **Code snapshot.** The archive behind `fit5/code-snapshot/sha256.txt` includes unreleased code and isn't published.
- **ELMFIRE's stored runs.** A checksum list of their 8,875 files was made on 3 November. Neither is published. The
  list's SHA-256 is `8fdb8d92101b7c1f24e7eed9f51196da771588350fef5d7259b0be052d47186d`. Two files later failed the check
  because of memory errors on the test machine, not changes on disk ([details](../../docs/experiments.md#memory-errors)).
- **Dates.** The records weren't published or timestamped by a third party before the exam.

## Fitted parameters

`chosen.json` identifies each setting by candidate pool and row number. Three settings are used:

| Setting | Used for |
|---|---|
| `wind2` 53 | Wind law, for every windstorm except Mountain's, and with nothing held out |
| `wind2` 6 | Wind law, with Mountain's windstorm held out |
| `rothermel2` 2 | Rothermel, throughout. The benchmark runs it with `back` forced on |

| Parameter | Description | `wind2` 53 | `wind2` 6 | `rothermel2` 2 |
|---|---|---|---|---|
| `lin_GR` | Wind law: share of a 10 m/s wind, grass | 0.0280 | 0.0576 | |
| `lin_GS` | Wind law: share, grass-shrub | 0.1045 | 0.1437 | |
| `lin_SH` | Wind law: share, shrub | 0.0388 | 0.0254 | |
| `lin_TU` | Wind law: share, timber understory | 0.0248 | 0.0456 | |
| `lin_TL` | Wind law: share, timber litter | 0.0046 | 0.0170 | |
| `lin_p` | Wind law: wind exponent | 1.7714 | 1.7725 | |
| `lin_q` | Wind law: decay per percent of fine dead moisture | 0.0980 | 0.0676 | |
| `lin_h` | Wind law: fuel bed depth exponent | −0.2161 | 0.1225 | |
| `base` | Factor on the no-wind rate, all fuels | 1.8036 | 2.2985 | |
| `GR` | Factor on Rothermel's rate, grass | | | 0.7198 |
| `GS` | Factor on Rothermel's rate, grass-shrub | | | 3.1893 |
| `SH` | Factor on Rothermel's rate, shrub | | | 0.9493 |
| `TU` | Factor on Rothermel's rate, timber understory | | | 7.5304 |
| `TL` | Factor on Rothermel's rate, timber litter | | | 0.7815 |
| `wind` | Factor on the 10 m wind | | | 0.8019 |
| `moist` | Factor on dead fuel moisture | | | 1.2479 |
| `lb` | Factor on length-to-breadth ratio minus one | 0.4442 | 0.8100 | 0.6610 |
| `crown_ros` | Factor on crown fire spread rate | 0.7417 | 0.5613 | 0.4940 |
| `ORCHARD` | Orchards' share of their fuel's rate | 0.1212 | 0.6195 | 0.1248 |
| `ember_rate` | Embers per igniting cell, per MW/m | 0.0032 | 0.0108 | 0.0355 |
| `ember_dist` | Factor on ember landing distance | 2.7841 | 1.5265 | 0.7763 |
| `ember_pign` | Factor on ember ignition probability | 0.7598 | 0.6420 | 0.4208 |
| `hold_rate` | Holding chance per hour at a road, with no flames or wind | 0.9473 | 0.3940 | 2.5721 |
| `hold_t0` | Hours from ignition until holding starts | 8.52 | 8.40 | 17.58 |
| `hold_ramp` | Further hours until holding reaches full strength | 5.71 | 0.00 | 13.35 |
| `hold_l` | Flame length (m) over which holding falls by 1/e | 1.98 | 7.18 | 8.95 |
| `hold_d` | Distance from a road (m) over which holding falls by 1/e | 1,885 | 1,244 | 3,206 |
| `hold_w` | 10 m wind (m/s) over which holding falls by 1/e | 10.6 | 11.9 | 5.5 |
| `hold_sd` | Spread of the per-member factor on `hold_rate` | 2.00 | 0.44 | 0.89 |
| `GAP` | Spread rate across thin fuel breaks, as a share of the neighboring fuel's | 0.1217 | 0.0836 | 0.0500 |
| `back` | Backing at the no-wind rate, on at 0.5 or more | 0.98 | 0.18 | 0.29 |

All three settings also use the FBP shape curves and the flank guard, which were fixed and not fitted.

### Deriving the values

To recompute the values from `chosen.json` and `second.json`:

1. Draw 1,024 rows from `scipy.stats.qmc.LatinHypercube(d, seed)`, where `d` is the pool's number of parameters and
   `seed` is 20261106 for `rothermel2` or 20261107 for `wind2`. Take the row given in `chosen.json`, counting from 0. Its
   columns follow the order of `second.json`.
2. Each entry in `second.json` is `[low, high, log, mean, spread, min, max]`. For a row value `u`, compute
   `x = mean + spread × Φ⁻¹(u)` and clamp it to `[min, max]`.
3. The parameter is `low × (high / low)^x` if `log` is true, and `low + x × (high − low)` otherwise.

This was checked with SciPy 1.18.1. Other versions may draw different samples.
