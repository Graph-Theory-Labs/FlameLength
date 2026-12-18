// SPDX-License-Identifier: MIT
import coreWgsl from "./firecore.wgsl?raw";
// The FlameLength fire core on the page's GPU (firecore.wgsl): the browser port of the core, with stock published physics or a fitted
// model a fire's inputs carry. It runs from a fire's inputs packed as sim.json and sim.bin. The host encodes whole cycles without waiting on the GPU: the cycle's counts
// and clock stay on the GPU, and the status comes back a frame or two late through a small readback.

const TILE = 8;
const CYCLE = 16; // steps a cycle (firecore.wgsl CYCLE)
const SPAN = 65535;
const GROUPS = 1024; // workgroups for the kernels that step through the active tiles (firecore.wgsl)
// firecore.wgsl's Params, in its order: the Python driver's PARAMS up to holding, then the flank fix's switches. Each is read from
// sim.json by name, and one a fire's file lacks is 0, so older files run as they did, with the switches off.
const PARAMS = [
  "wind", "turn", "moist", "ulim", "lb", "lb_max", "crown_ros", "crown_init", "foliar", "ember_rate", "ember_dist", "ember_lat",
  "ember_delay", "ember_pign", "seed", "law", "lin_q", "lin_p", "wind_p", "shape", "flank", "back",
] as const;
const PARAM_FLOATS = PARAMS.length;
const FUEL_FLOATS = 36;
const BINS = 49;
const FAR = 65535;

export interface SimMeta {
  fire: string;
  ny: number;
  nx: number;
  cell: number;
  wcell: number;
  wh: number;
  wy: number;
  wx: number;
  offset_s: number;
  i0: number;
  j0: number;
  codes: number[];
  fuels: number[][];
  params: string[];
  stock: number[];
  /** the mapped perimeters' hours after ignition, each's burned cells packed at the end of sim.bin */
  maps: number[];
  /** fitted models a run can take in place of the stock fuels and settings above, by name (demo.py's `models`) */
  models?: Record<string, SimModel>;
}

/** a fitted model: its fuel table, row for row with `fuels`; its settings, in `params`' order; and the fitted pick they came from */
export interface SimModel {
  pick: string;
  fuels: number[][];
  stock: number[];
}

/** a run against one mapped perimeter, as the scorer scores it (score_maps) */
export interface MapScore {
  hours: number;
  sorensen: number;
  model_ha: number;
  obs_ha: number;
}

/** what a visitor can change: the model ("stock", or one of sim.json's `models`, which the others then scale), factors on the wind and
 *  the dead fuel's moisture, a turn of the wind (degrees, clockwise), and embers */
export interface SimSettings {
  model: string;
  wind: number;
  turn: number;
  moist: number;
  embers: boolean;
  seed: number;
}

export const STOCK_SETTINGS: SimSettings = { model: "stock", wind: 1, turn: 0, moist: 1, embers: true, seed: 1 };

export interface SimStatus {
  /** seconds simulated since ignition */
  t: number;
  done: boolean;
  steps: number;
  cycles: number;
  burned: number;
  active: number;
}

export interface SimBins {
  /** per hour, cells first reached in it */
  count: Int32Array;
  /** per hour, the box of those cells: min column, min row, max column, max row (NaN with none) */
  box: Float32Array;
}

export interface FireSim {
  meta: SimMeta;
  /** per cell, the fuel's row: 0 where nothing burns */
  fuel: Uint8Array;
  /** the run against each mapped perimeter it has reached, counted on the GPU */
  scoreRun(): Promise<MapScore[]>;
  /** the same from an arrival grid (seconds) read back, for checks */
  score(T: Float32Array): MapScore[];
  /** a fresh run from this cell (row, column), for this many hours */
  start(i0: number, j0: number, s: SimSettings, hours?: number): void;
  /** fire breaks: from `hours` after ignition these cells (row * columns + column) have no fuel, so the front stops at them, though
   *  embers can still fly over. A cell given twice keeps its earlier hour. Runs started after this have them */
  setBreaks(cells: ArrayLike<number>, hours: number): void;
  /** every break taken away, for runs started after this */
  clearBreaks(): void;
  /** this many cycles into the encoder's own compute pass; nothing once the run is done */
  encode(enc: GPUCommandEncoder, cycles: number): void;
  /** the run's arrival, flame and embers into the page's field texture (fourth channel: obs): the active tiles' cells, or with `full`
   *  every cell and the hourly bins that readBins reads */
  encodeField(enc: GPUCommandEncoder, full: boolean): void;
  /** a copy of the run's status into this encoder; call what it returns once the encoder is submitted (null while every readback is
   *  in flight). A status from before the latest start doesn't replace the new run's */
  poll(enc: GPUCommandEncoder): (() => Promise<SimStatus>) | null;
  readBins(): Promise<SimBins>;
  /** arrival seconds per cell (for checks), Infinity where none */
  readArrival(): Promise<Float32Array>;
  status: SimStatus;
  running: boolean;
  destroy(): void;
}

/** a table of half floats' values, for unpacking the inputs */
let halves: Float32Array | null = null;
function halfTable(): Float32Array {
  if (halves) return halves;
  halves = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1,
      e = (h >> 10) & 31,
      m = h & 1023;
    halves[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return halves;
}

async function gunzip(r: Response): Promise<ArrayBuffer> {
  return new Response(r.body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

/** a fire's inputs, from <url>sim.json and sim.bin, telling `progress` the bytes of sim.bin come so far and how many there are (0 when
 *  the host doesn't say) */
export async function fetchSim(
  url: string,
  progress?: (loaded: number, total: number) => void,
): Promise<{ meta: SimMeta; bin: ArrayBuffer }> {
  const get = (name: string) =>
    fetch(url + name).then((r) => {
      if (!r.ok) throw new Error(name + " " + r.status);
      return r;
    });
  const [meta, bin] = await Promise.all([
    get("sim.json").then((r) => r.json() as Promise<SimMeta>),
    get("sim.bin").then(async (r) => {
      if (!progress || !r.body) return gunzip(r);
      const total = Number(r.headers.get("content-length")) || 0,
        reader = r.body.getReader(),
        parts: Uint8Array<ArrayBuffer>[] = [];
      let loaded = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        loaded += value.length;
        progress(loaded, total);
      }
      return new Response(new Blob(parts).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    }),
  ]);
  return { meta, bin };
}

/** the observed arrival the page already holds, from field.bin's fourth channel (half floats, four to a cell) */
export function obsOf(field: Uint16Array): Float32Array<ArrayBuffer> {
  const h = halfTable(),
    n = field.length / 4,
    out = new Float32Array(n);
  for (let c = 0; c < n; c++) out[c] = h[field[c * 4 + 3]];
  return out;
}

export async function createFireSim(
  dev: GPUDevice,
  meta: SimMeta,
  bin: ArrayBuffer,
  fieldTex: GPUTexture | null,
  obs: Float32Array<ArrayBuffer> | null,
): Promise<FireSim> {
  const members = 1,
    { ny, nx, wh, wy, wx } = meta,
    ncell = ny * nx,
    tny = Math.ceil(ny / TILE),
    tnx = Math.ceil(nx / TILE),
    ntile = tny * tnx,
    n = ncell * members,
    nt = ntile * members,
    nw = wh * wy * wx,
    nfuel = meta.fuels.length;
  // the inputs: the fuel's row per cell, six half-float planes per cell, six per hour and weather cell
  const fuel = new Uint8Array(bin.slice(0, ncell)),
    planes = new Uint16Array(bin.slice(ncell, ncell + 12 * ncell + 12 * nw)),
    plane = (k: number) => planes.subarray(k * ncell, (k + 1) * ncell),
    cellsA = new Uint32Array(ncell * 4),
    [sx, sy, waf, cbh, cbd, ch] = [0, 1, 2, 3, 4, 5].map(plane);
  for (let c = 0; c < ncell; c++) {
    cellsA[c * 4] = fuel[c];
    cellsA[c * 4 + 1] = sx[c] | (sy[c] << 16);
    cellsA[c * 4 + 2] = waf[c] | (cbh[c] << 16);
    cellsA[c * 4 + 3] = cbd[c] | (ch[c] << 16);
  }
  const ht = halfTable(),
    wxA = new Float32Array(6 * nw),
    wxH = planes.subarray(6 * ncell, 6 * ncell + 6 * nw);
  for (let k = 0; k < wxA.length; k++) wxA[k] = ht[wxH[k]];
  const mapBytes = Math.ceil(ncell / 8),
    mapsAt = ncell + 12 * ncell + 12 * nw,
    maps = (meta.maps ?? []).map((hours, k) => ({ hours, bits: new Uint8Array(bin, mapsAt + k * mapBytes, mapBytes) }));
  const mapsA = new Uint8Array(Math.ceil((maps.length * mapBytes) / 4) * 4); // whole words, as writeBuffer and scoreCs want
  mapsA.set(new Uint8Array(bin, mapsAt, maps.length * mapBytes));

  const S = GPUBufferUsage.STORAGE,
    CD = GPUBufferUsage.COPY_DST,
    CS = GPUBufferUsage.COPY_SRC,
    buf = (size: number, usage: number) => dev.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage }),
    put = (data: ArrayBufferView<ArrayBuffer>, usage: number) => {
      const b = buf(data.byteLength, usage | CD);
      dev.queue.writeBuffer(b, 0, data);
      return b;
    };
  const dims = buf(96, GPUBufferUsage.UNIFORM | CD),
    cellsB = put(cellsA, S),
    wxB = put(wxA, S),
    fuelsB = buf(nfuel * FUEL_FLOATS * 4 * members, S | CD),
    paramsB = buf(PARAM_FLOATS * 4 * members, S | CD),
    FB = buf(10 * n * 4, S | CS),
    IB = buf(2 * n * 4, S | CS),
    GB = buf(6 * nt * 4, S),
    stB = buf(64, S | CS | CD),
    obsB = obs ? put(obs, S) : buf(ncell * 4, S),
    binsB = buf(BINS * 5 * 4, S | CS | CD),
    // the maps' bits as packed, padded to whole words, for scoreCs
    mapsB = put(mapsA, S),
    scoreUb = buf(16, GPUBufferUsage.UNIFORM | CD),
    countsB = buf(16, S | CS | CD),
    reads = Array.from({ length: 3 }, () => dev.createBuffer({ size: 64, usage: GPUBufferUsage.MAP_READ | CD })),
    busy = reads.map(() => false);

  const mod = dev.createShaderModule({ code: coreWgsl }),
    ro = { type: "read-only-storage" } as const,
    rw = { type: "storage" } as const,
    C = GPUShaderStage.COMPUTE,
    layout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: {} },
        ...[1, 2, 3, 4].map((binding) => ({ binding, visibility: C, buffer: ro })),
        ...[5, 6, 7, 8].map((binding) => ({ binding, visibility: C, buffer: rw })),
      ],
    }),
    plLayout = dev.createPipelineLayout({ bindGroupLayouts: [layout] }),
    names = [
      "beginCs",
      "clearKeepCs",
      "scanCs",
      "listCs",
      "countCs",
      "copyCs",
      "physicsCs",
      "stepCs",
      "advect1Cs",
      "advect2Cs",
      "tickCs",
      "emberCs",
      "initCs",
      "initTilesCs",
    ] as const,
    made = await Promise.all(
      names.map((entryPoint) =>
        dev.createComputePipelineAsync({ layout: plLayout, compute: { module: mod, entryPoint } }),
      ),
    ),
    P = Object.fromEntries(names.map((k, i) => [k, made[i]])) as Record<(typeof names)[number], GPUComputePipeline>,
    [fieldPipe, tilesPipe, scorePipe] = await Promise.all(
      ["fieldCs", "fieldTilesCs", "scoreCs"].map((entryPoint) =>
        dev.createComputePipelineAsync({ layout: "auto", compute: { module: mod, entryPoint } }),
      ),
    );
  const main = dev.createBindGroup({
      layout,
      entries: [dims, cellsB, wxB, fuelsB, paramsB, FB, IB, GB, stB].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    }),
    fieldG0 = dev.createBindGroup({
      layout: fieldPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dims } },
        { binding: 5, resource: { buffer: FB } },
        { binding: 6, resource: { buffer: IB } },
      ],
    }),
    fieldG1 = fieldTex
      ? dev.createBindGroup({
          layout: fieldPipe.getBindGroupLayout(1),
          entries: [
            { binding: 1, resource: { buffer: obsB } },
            { binding: 2, resource: fieldTex.createView() },
            { binding: 3, resource: { buffer: binsB } },
          ],
        })
      : null,
    tilesG0 = dev.createBindGroup({
      layout: tilesPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dims } },
        { binding: 5, resource: { buffer: FB } },
        { binding: 6, resource: { buffer: IB } },
        { binding: 7, resource: { buffer: GB } },
        { binding: 8, resource: { buffer: stB } },
      ],
    }),
    tilesG1 = fieldTex
      ? dev.createBindGroup({
          layout: tilesPipe.getBindGroupLayout(1),
          entries: [
            { binding: 1, resource: { buffer: obsB } },
            { binding: 2, resource: fieldTex.createView() },
          ],
        })
      : null,
    scoreG0 = dev.createBindGroup({
      layout: scorePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dims } },
        { binding: 5, resource: { buffer: FB } },
      ],
    }),
    scoreG1 = dev.createBindGroup({
      layout: scorePipe.getBindGroupLayout(1),
      entries: [
        { binding: 4, resource: { buffer: mapsB } },
        { binding: 5, resource: { buffer: countsB } },
        { binding: 6, resource: { buffer: scoreUb } },
      ],
    });

  const listGroups = Math.ceil(nt / 256),
    initGroups = Math.ceil(n / 256),
    fieldGroups = Math.ceil(ncell / 256),
    grid = (g: number): [number, number] => [Math.min(g, SPAN), Math.ceil(g / SPAN)];
  let gen = 0; // runs started, so a late status can't land on a newer run
  // per cell, the second a fire break goes in, plus 1 (0: none), kept in the cell's fuel word above its row (firecore.wgsl fuel_at)
  const cut = new Uint32Array(ncell),
    word = new Uint32Array(1),
    putCell = (c: number) => {
      cellsA[c * 4] = (fuel[c] | (cut[c] << 8)) >>> 0;
      word[0] = cellsA[c * 4];
      dev.queue.writeBuffer(cellsB, c * 16, word);
    };
  const sim: FireSim = {
    meta,
    fuel,
    setBreaks(cells, hours) {
      const s = Math.max(0, Math.round(hours * 3600)) + 1;
      for (let k = 0; k < cells.length; k++) {
        const c = cells[k];
        if (!(c >= 0 && c < ncell) || (cut[c] && cut[c] <= s)) continue;
        cut[c] = s;
        putCell(c);
      }
    },
    clearBreaks() {
      for (let c = 0; c < ncell; c++)
        if (cut[c]) {
          cut[c] = 0;
          putCell(c);
        }
    },
    async scoreRun() {
      const ha = (meta.cell * meta.cell) / 1e4,
        due = maps.map((m, k) => ({ ...m, k })).filter((m) => m.hours * 3600 <= sim.status.t),
        reads = due.map(({ k, hours }) => {
          dev.queue.writeBuffer(scoreUb, 0, new Uint32Array([k, mapBytes, new Uint32Array(new Float32Array([hours]).buffer)[0], 0]));
          const r = dev.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | CD }),
            enc = dev.createCommandEncoder();
          enc.clearBuffer(countsB);
          const c = enc.beginComputePass();
          c.setPipeline(scorePipe);
          c.setBindGroup(0, scoreG0);
          c.setBindGroup(1, scoreG1);
          c.dispatchWorkgroups(...grid(fieldGroups));
          c.end();
          enc.copyBufferToBuffer(countsB, 0, r, 0, 16);
          dev.queue.submit([enc.finish()]);
          return r;
        });
      return Promise.all(
        reads.map(async (r, n) => {
          await r.mapAsync(GPUMapMode.READ);
          const [both, model, obs] = new Uint32Array(r.getMappedRange().slice(0));
          r.destroy();
          return { hours: due[n].hours, sorensen: (2 * both) / Math.max(1, model + obs), model_ha: model * ha, obs_ha: obs * ha };
        }),
      );
    },
    score(T) {
      const ha = (meta.cell * meta.cell) / 1e4;
      return maps
        .filter((m) => m.hours * 3600 <= sim.status.t)
        .map(({ hours, bits }) => {
          const lim = hours * 3600;
          let both = 0,
            model = 0,
            obs = 0;
          for (let c = 0; c < ncell; c++) {
            const o = (bits[c >> 3] >> (7 - (c & 7))) & 1,
              m = T[c] <= lim ? 1 : 0;
            obs += o;
            model += m;
            both += o & m;
          }
          return { hours, sorensen: (2 * both) / Math.max(1, model + obs), model_ha: model * ha, obs_ha: obs * ha };
        });
    },
    status: { t: 0, done: true, steps: 0, cycles: 0, burned: 0, active: 0 },
    running: false,
    start(i0, j0, s, hours = 48) {
      const d = new ArrayBuffer(96),
        I = new Int32Array(d),
        Fl = new Float32Array(d);
      I.set([ny, nx, tny, tnx, members, ncell, ntile, nfuel, wy, wx, wh, i0, j0, nw, n, nt]);
      Fl.set([meta.cell, meta.wcell / meta.cell, 3 * meta.cell, meta.offset_s, hours * 3600], 16);
      dev.queue.writeBuffer(dims, 0, d);
      // the model's fuel table and settings: a fitted one's, or with none named, the stock ones
      const model = (s.model !== "stock" && meta.models?.[s.model]) || meta,
        table = new Float32Array(nfuel * FUEL_FLOATS * members);
      if (model.fuels.length !== nfuel) throw new Error(`model ${s.model} has ${model.fuels.length} fuels, not ${nfuel}`);
      model.fuels.forEach((row, k) => table.set(row, k * FUEL_FLOATS));
      dev.queue.writeBuffer(fuelsB, 0, table);
      const p = new Float32Array(PARAM_FLOATS * members),
        at = (name: (typeof PARAMS)[number]) => PARAMS.indexOf(name);
      PARAMS.forEach((name, k) => (p[k] = model.stock[meta.params.indexOf(name)] ?? 0));
      p[at("wind")] *= s.wind;
      p[at("turn")] = (-s.turn * Math.PI) / 180; // the core turns anticlockwise
      p[at("moist")] *= s.moist;
      if (!s.embers) p[at("ember_rate")] = 0;
      p[at("seed")] = s.seed;
      dev.queue.writeBuffer(paramsB, 0, p);
      // the clock: t, dt (1 s, as the CUDA core starts), step, t0, next refresh, rid, cycles, active, phys, done, steps, scan
      const st = new ArrayBuffer(64);
      new Float32Array(st).set([0, 1, 0, 0, 0], 4);
      dev.queue.writeBuffer(stB, 0, st);
      const enc = dev.createCommandEncoder(),
        c = enc.beginComputePass();
      c.setBindGroup(0, main);
      c.setPipeline(P.initCs);
      c.dispatchWorkgroups(...grid(initGroups));
      c.setPipeline(P.initTilesCs);
      c.dispatchWorkgroups(listGroups);
      c.end();
      dev.queue.submit([enc.finish()]);
      gen++;
      sim.status = { t: 0, done: false, steps: 0, cycles: 0, burned: 0, active: 0 };
      sim.running = true;
    },
    encode(enc, cycles) {
      if (!sim.running || cycles <= 0) return;
      const c = enc.beginComputePass(),
        one = (p: GPUComputePipeline) => {
          c.setPipeline(p);
          c.dispatchWorkgroups(1);
        },
        tiles = (p: GPUComputePipeline) => {
          c.setPipeline(p);
          c.dispatchWorkgroups(GROUPS);
        };
      c.setBindGroup(0, main);
      for (let k = 0; k < cycles; k++) {
        one(P.beginCs);
        c.setPipeline(P.clearKeepCs);
        c.dispatchWorkgroups(listGroups);
        tiles(P.scanCs);
        c.setPipeline(P.listCs);
        c.dispatchWorkgroups(listGroups);
        one(P.countCs);
        tiles(P.copyCs);
        tiles(P.physicsCs);
        one(P.stepCs);
        for (let s = 0; s < CYCLE; s++) {
          tiles(P.advect1Cs);
          tiles(P.advect2Cs);
          one(P.tickCs);
        }
        tiles(P.emberCs);
      }
      c.end();
    },
    encodeField(enc, full) {
      if (!fieldG1 || !tilesG1) return;
      if (full) enc.clearBuffer(binsB);
      const c = enc.beginComputePass();
      if (full) {
        c.setPipeline(fieldPipe);
        c.setBindGroup(0, fieldG0);
        c.setBindGroup(1, fieldG1);
        c.dispatchWorkgroups(...grid(fieldGroups));
      } else {
        c.setPipeline(tilesPipe);
        c.setBindGroup(0, tilesG0);
        c.setBindGroup(1, tilesG1);
        c.dispatchWorkgroups(GROUPS);
      }
      c.end();
    },
    poll(enc) {
      const k = busy.indexOf(false);
      if (k < 0) return null;
      busy[k] = true;
      const r = reads[k],
        run = gen;
      enc.copyBufferToBuffer(stB, 0, r, 0, 64);
      // the copy is in the encoder the caller submits: map it only once that has gone
      return () =>
        r.mapAsync(GPUMapMode.READ).then(
          () => {
            const u = new Uint32Array(r.getMappedRange().slice(0)),
              f = new Float32Array(u.buffer),
              i = new Int32Array(u.buffer);
            r.unmap();
            busy[k] = false;
            const s: SimStatus = {
              t: f[4],
              done: i[13] !== 0,
              steps: i[14],
              cycles: i[10],
              burned: u[3],
              active: i[11],
            };
            if (run === gen) {
              sim.status = s;
              if (s.done) sim.running = false;
            }
            return s;
          },
          (e) => {
            busy[k] = false;
            throw e;
          },
        );
    },
    async readBins() {
      const r = dev.createBuffer({ size: BINS * 5 * 4, usage: GPUBufferUsage.MAP_READ | CD }),
        enc = dev.createCommandEncoder();
      enc.copyBufferToBuffer(binsB, 0, r, 0, BINS * 5 * 4);
      dev.queue.submit([enc.finish()]);
      await r.mapAsync(GPUMapMode.READ);
      const a = new Int32Array(r.getMappedRange().slice(0));
      r.destroy();
      const count = new Int32Array(BINS),
        box = new Float32Array(BINS * 4).fill(NaN);
      for (let b = 0; b < BINS; b++) {
        count[b] = a[b * 5];
        if (!count[b]) continue;
        box.set([FAR - a[b * 5 + 3], FAR - a[b * 5 + 4], a[b * 5 + 1], a[b * 5 + 2]], b * 4);
      }
      return { count, box };
    },
    async readArrival() {
      const r = dev.createBuffer({ size: ncell * 4, usage: GPUBufferUsage.MAP_READ | CD }),
        enc = dev.createCommandEncoder();
      enc.copyBufferToBuffer(FB, 2 * n * 4, r, 0, ncell * 4);
      dev.queue.submit([enc.finish()]);
      await r.mapAsync(GPUMapMode.READ);
      const T = new Float32Array(r.getMappedRange().slice(0));
      r.destroy();
      for (let k = 0; k < T.length; k++) if (T[k] > 1e38) T[k] = Infinity;
      return T;
    },
    destroy() {
      sim.running = false;
      for (const b of [dims, cellsB, wxB, fuelsB, paramsB, FB, IB, GB, stB, obsB, binsB, mapsB, scoreUb, countsB, ...reads])
        b.destroy();
    },
  };
  return sim;
}
