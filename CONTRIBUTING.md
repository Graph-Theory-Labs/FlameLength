# Contributing

Bug reports, corrections and pull requests are welcome. FlameLength is a research model with known problems, so check
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) before starting.

## Reporting issues

[Open an issue](https://github.com/Graph-Theory-Labs/FlameLength/issues) and include:

- The command you ran, and the version or commit
- Your GPU, driver and CUDA toolkit versions, or your browser and GPU for the WebGPU engine
- What you expected, what happened, and the full output

For errors in the physics, data or documentation, give the file and line, and a paper or other source that shows the
correct value.

## Development setup

Follow the [installation steps](README.md#installation), then run the tests:

```bash
uv run pytest
```

Tests that need a GPU or the benchmark data are skipped if those aren't available. CI runs only the tests that need
neither, so run the full suite on a machine with an NVIDIA GPU if you change the engine.

## Pull requests

### Accuracy changes

A pull request that claims to change accuracy must include the output of this command from before and after the change, on
the same fires:

```bash
uv run flamelength score
```

The 19 benchmark fires have been scored many times, so a gain on them alone is weak evidence. The exam fires (South,
Felicia, Ranch and Rosa, plus Manzanita and Placerita, which weren't scored) are no longer blind.

### Third-party code

State the source and license of any code you didn't write, and add its notice to [NOTICE](NOTICE). Code must be compatible
with release under the MIT License. In particular, don't copy or translate code from ELMFIRE, which is licensed under the
AGPL with the Commons Clause, or use shader snippets published without a license.

### Data

Don't add data files to the repository. [bench/DATA-CREDITS.md](bench/DATA-CREDITS.md) lists the data sources and their
terms. CAL FIRE perimeters and damage inspection points can't be included until CAL FIRE confirms their terms.

## Reserved fires

Two sets of fires are reserved for future blind tests:

- California fires north of 37.5° N discovered from 8 to 11 October 2017, including Tubbs
- The Marshall Fire in Colorado, 30 December 2021

Don't run the model on these fires or use them for fitting, tuning or design decisions. Don't post their inputs,
perimeters, damage records, scores, maps or plots in issues or pull requests. Changes that depend on them have to wait
until the tests are run.

## License

By contributing, you agree to license code and changes to `src/flamelength/data/` under the [MIT License](LICENSE), and
changes to `bench/` and `docs/` under [CC BY 4.0](bench/LICENSE.md).
