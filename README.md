# FlameLength

FlameLength is a wildfire spread model that runs on the GPU. It simulates 48 hours of a large fire on a 30 m grid, as an
ensemble of eight runs, in seconds: 2.3 s for the 2018 Woolsey Fire on an RTX 3090.

This repository contains the CUDA engine and its Python package, a WebGPU port that runs in the browser, and the
benchmark used to score the model against mapped fire perimeters.

[Live demo](https://flamelength.com/demo/) | [Benchmark](bench/README.md) | [Known issues](KNOWN_ISSUES.md)

> [!WARNING]
> FlameLength is research code. It failed its blind test and can't predict which fires will be contained. Don't use it
> for evacuation or any other operational decision.

## Results

Scores are the mean Sørensen overlap between modeled and mapped burned area, where 1 is a perfect match.
[ELMFIRE](https://github.com/lautenberger/elmfire), an established open fire model, is the baseline.

| Test | Fires | FlameLength | ELMFIRE |
|---|---|---|---|
| Held-out benchmark | 19 | 0.448 | 0.393 |
| Blind exam | 4 | 0.137 | 0.097 |

In the held-out benchmark, each fire is scored with parameters chosen without any fire from the same windstorm. The
target, set before scoring, was 0.46.

The blind exam used fires kept sealed until the model was final. To pass, FlameLength had to beat ELMFIRE's mean and win
at least three of the four fires. It won two.

See [bench/](bench/README.md) for the method, per-fire scores and ELMFIRE's configuration.

## Requirements

- Linux
- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- An NVIDIA GPU with compute capability 8.0 or newer (RTX 30 series, A100 or later) and its driver
- The CUDA toolkit, with `nvcc` on your `PATH`

The engine is compiled the first time it runs. There is no CPU fallback.

## Installation

```bash
git clone https://github.com/Graph-Theory-Labs/FlameLength.git
cd FlameLength
uv sync --locked
```

## Usage

### Download the data

```bash
uv run flamelength fetch
```

This downloads the inputs for the 23 benchmark fires (65 files, 0.68 GB) from Zenodo into `./data` and verifies their
checksums. To fetch only some fires, name them: `uv run flamelength fetch woolsey-2018 thomas-2017`. To keep the data
elsewhere, set `FLAMELENGTH_DATA` or pass `--data DIR` to any command.

### Run a fire

```bash
uv run flamelength run woolsey-2018
```

```
woolsey-2018, fit5-wind: fit5's pick wind2 53, made with the windstorm of hill-2018 left out, on its stored score's seed
8 members for 48.0 hours on 1272 x 1614 cells of 30 m: 2.3 s on the GPU
burned 12,822 ha
 hours  mapped ha  model ha  overlap
  11.0     8652.0   12073.0   0.7081
  23.0    25204.0   12822.0   0.4270
  31.4    36276.0   12822.0   0.4074
  35.0    37860.0   12822.0   0.3870
  37.7    28834.0   12822.0   0.4588
  47.0    38762.0   12822.0   0.3802
overlap 0.4614 over 6 of the fire's 6 maps, area 0.48 times the mapped; stored 0.4614, difference +0.0e+00
```

Each run writes two files:

- `woolsey-2018-fit5-wind.npy`: arrival time in hours after ignition for each cell, `inf` where the fire never arrived
- `woolsey-2018-fit5-wind.json`: the parameters, burned area and scores

Common options:

| Option | Description |
|---|---|
| `--law {wind,rothermel}` | Spread law (default `wind`) |
| `--members N` | Ensemble size (default 8) |
| `--hours H` | Hours to simulate (default: one hour past the last perimeter, at most 48) |
| `--set NAME=VALUE` | Override a model parameter, such as `ember_rate=0` |
| `--out DIR` | Output directory |

### Reproduce the benchmark

```bash
uv run flamelength score
```

This runs all 23 fires under both spread laws and compares each score with the stored one. It takes about 90 seconds on
an RTX 3090.

## How it works

The model combines published fire behavior models on a narrow-band level-set front:

| Component | Source |
|---|---|
| Surface spread | Rothermel, with Albini's corrections and the Scott and Burgan fuel models |
| Fire shape | Canadian Forest Fire Behavior Prediction (FBP) System |
| Crown fire | Van Wagner; Cruz et al. |
| Embers | Sardoy et al.; Schroeder |
| Front tracking | Level set, after Rehm and McDermott |

It also has an empirical holding term, which gives crews a chance of stopping each stretch of the perimeter.

Inputs are public US data: LANDFIRE fuels, canopy and terrain, hourly HRRR weather, gridMET fuel moisture, and NIFC and
NASA fire perimeters. [bench/DATA-CREDITS.md](bench/DATA-CREDITS.md) lists each source and its terms.

The parameters, named `fit5`, were fitted to 83 California fires. Two spread laws are included: `wind`, which replaces
Rothermel's wind term with a fitted one, and `rothermel`, which keeps the original.

## Limitations

- The holding term doesn't predict which fires crews will contain. Fires that were caught early run far too large: 6 to
  22 times the real area in the blind exam.
- Fire doesn't spread from building to building, so towns don't burn.
- The benchmark covers wind-driven fires in Southern California. Scores on fires in other western states are lower.
- Runs use analyzed weather, not forecasts.
- Inputs are only available for the benchmark fires. There is no tool yet to build them for an arbitrary place and date.

[KNOWN_ISSUES.md](KNOWN_ISSUES.md) has the full list.

## Repository layout

| Path | Contents |
|---|---|
| `src/flamelength/` | CUDA engine (`engine.cu`), Python driver, scorer, and the fitting and data scripts |
| `src/flamelength/data/` | Fitted parameters, stored scores and the data bundle's checksums |
| `tests/` | Test suite |
| `bench/` | Benchmark method, scores, blind exam records and data credits |
| `docs/` | Project plan, blind exam record and experiment summary |
| `web/firecore/` | WebGPU port of the engine |

## Development

Run the tests that need no GPU or data:

```bash
uv run pytest -m "not gpu and not data"
```

`uv run pytest` runs the full suite and skips whatever the machine can't support.

The fitting, scoring and data scripts run as modules, for example `uv run python -m flamelength.fit`. Usage is in each
module's docstring.

FlameLength was developed with an AI coding assistant, Claude, which wrote much of the code and documentation.

## Contributing

Bug reports and corrections are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first: accuracy claims need scorer
output, and some fires are off limits because they are reserved for future blind tests.

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff). The benchmark data is archived on Zenodo:

- Fire inputs: [10.5281/zenodo.24355196](https://doi.org/10.5281/zenodo.24355196)
- Road grids: [10.5281/zenodo.24355198](https://doi.org/10.5281/zenodo.24355198)

## License

- Code, and the data files in `src/flamelength/data/`: [MIT](LICENSE)
- Benchmark records in `bench/` and documents in `docs/`: [CC BY 4.0](bench/LICENSE.md)
- Data bundle on Zenodo: CC BY 4.0 for the fire inputs and ODbL 1.0 for the road grids. Third-party layers keep their
  own terms.

Third-party code is credited in [NOTICE](NOTICE).
