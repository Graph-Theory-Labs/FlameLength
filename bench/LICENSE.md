# Benchmark license

Copyright 2026 Graph Theory Labs.

| Material | License |
|---|---|
| Scores, fire lists, exam records and documentation in this folder | [CC BY 4.0](#cc-by-40) |
| Original contributions to the data bundle | [CC BY 4.0](#cc-by-40) |
| `scores/elmfire/benchmark.py` | [MIT](#mit) |
| Road grids in the data bundle | [ODbL 1.0](#third-party-data) |
| Other third-party data in the data bundle | [Each source's own terms](#third-party-data) |

## CC BY 4.0

The following are licensed under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/legalcode):

- FlameLength's scores, and the scores computed from ELMFIRE's runs
- The fire lists: which fires are in the benchmark, the exam and each windstorm
- The fitted parameter selections and the lock records in `exam/`
- Original contributions to the data bundle: the choice of fires, the checked start and perimeter times, and the way each
  layer is put on a fire's grid
- The text of the documentation in this folder

To give credit, name Graph Theory Labs and FlameLength, link to
<https://github.com/Graph-Theory-Labs/FlameLength>, and say if you made changes.

## MIT

`scores/elmfire/benchmark.py` is under the [MIT License](../LICENSE), like the rest of the code in this repository.

Six of the score files in this folder are also included in the Python package, in `src/flamelength/data/fires/`. Those
copies are part of the package and are under the MIT License.

## Third-party data

The data bundle listed in [data-manifest.csv](data-manifest.csv) is built from third-party data. CC BY 4.0 doesn't apply
to those layers, and no rights are claimed in them. Each file keeps the terms of its sources, which are listed by file in
the manifest and described in [DATA-CREDITS.md](DATA-CREDITS.md). In particular:

- The road grids are derived from OpenStreetMap and are available only under the Open Database License (ODbL) 1.0.
- The NIFC and NASA perimeters have no named license.

ELMFIRE belongs to CloudFire and is licensed under the AGPL v3 with the Commons Clause. This repository doesn't include
any part of it.
