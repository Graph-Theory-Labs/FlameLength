# WebGPU engine

A port of the FlameLength CUDA engine to WebGPU compute shaders. It runs in the browser and powers the
[live demo](https://flamelength.com/demo/).

| File | Contents |
|---|---|
| `firecore/firecore.wgsl` | Compute shaders for surface spread, crown fire, embers, active-tile tracking and scoring |
| `firecore/firecore.ts` | Driver that loads inputs, creates buffers and pipelines, steps the simulation and reads results |

## Requirements

- A browser with WebGPU
- A bundler that can import text files. The driver loads its shader with Vite's `?raw` suffix
- `@webgpu/types`, for type checking

There are no runtime dependencies.

## Preparing inputs

Export a fire's inputs with the Python package:

```bash
uv run python -m flamelength.demo woolsey-2018
```

This writes `sim.json` and `sim.bin` to `fire-engine/demo/ui/sim/woolsey-2018/` in the data directory. Serve that folder
with your page.

## Usage

```ts
import { createFireSim, fetchSim, STOCK_SETTINGS } from "./firecore/firecore";

const adapter = await navigator.gpu.requestAdapter();
const device = await adapter!.requestDevice();

const { meta, bin } = await fetchSim("/sim/woolsey-2018/");
const sim = await createFireSim(device, meta, bin, null, null);

sim.start(meta.i0, meta.j0, STOCK_SETTINGS, 48);
while (sim.running) {
  const encoder = device.createCommandEncoder();
  sim.encode(encoder, 8);
  const readStatus = sim.poll(encoder);
  device.queue.submit([encoder.finish()]);
  await readStatus?.();
}

const arrival = await sim.readArrival(); // seconds after ignition, Infinity where unburned
const scores = await sim.scoreRun(); // overlap with each mapped perimeter
```

The last two arguments of `createFireSim` are an output texture and observed arrival times, for pages that draw the
fire. Pass `null` for both to run without rendering.

### Methods

| Method | Description |
|---|---|
| `start(row, col, settings, hours)` | Start a run from a cell |
| `encode(encoder, cycles)` | Add simulation cycles of 16 time steps each |
| `poll(encoder)` | Copy the run's status. Call the function it returns after submitting the encoder |
| `setBreaks(cells, hours)` | Remove fuel from cells at a given hour, for runs started afterwards |
| `clearBreaks()` | Remove all fuel breaks, for runs started afterwards |
| `readArrival()` | Read the arrival time of every cell |
| `scoreRun()` | Score the run against the mapped perimeters it has reached |
| `destroy()` | Release the GPU buffers |

### Settings

| Field | Default | Description |
|---|---|---|
| `model` | `"stock"` | `"stock"` for published values, or the name of a fitted model in `sim.json` |
| `wind` | `1` | Wind speed factor |
| `turn` | `0` | Wind rotation in degrees, clockwise |
| `moist` | `1` | Dead fuel moisture factor |
| `embers` | `true` | Enable embers |
| `seed` | `1` | Random seed |

## Input format

`sim.json` holds the grid and weather dimensions, the ignition cell, the fuel table, the parameter names and stock
values, the hour of each mapped perimeter, and any fitted models.

`sim.bin` is gzipped, little-endian and planar, in this order:

| Data | Type | Layout |
|---|---|---|
| Fuel table row, 0 if unburnable | `uint8` | Per cell |
| Slope east, slope north, wind factor, canopy base height, canopy bulk density, canopy height | `float16` | Per cell |
| Wind east, wind north, 1-hour, 10-hour and 100-hour dead moisture, air temperature | `float16` | Per hour and weather cell |
| Mapped perimeters | 1 bit | Per cell, for each perimeter |

## Differences from the CUDA engine

- No holding term or town model. The fitted models were fitted with holding on, so they spread further here than in
  their benchmark scores.
- One ensemble member per run.
- Fuel breaks, which the CUDA engine doesn't have.
- No automated tests, and no stored comparison with the CUDA engine.
- With WebGPU's default buffer limits, grids are limited to 3.36 million cells.

The demo's 3D terrain and fire rendering is not open source. See [KNOWN_ISSUES.md](../KNOWN_ISSUES.md) for other
limitations.

## License

[MIT](../LICENSE). The shader's random number generator is derived from PCG, credited in [NOTICE](../NOTICE).
