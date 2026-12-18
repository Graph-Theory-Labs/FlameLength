// SPDX-License-Identifier: MIT
//
// The FlameLength fire core in the browser: the CUDA core ported to WebGPU compute, kernel for kernel. It runs published
// physics or a fitted model, as the driver's settings say (firecore.ts). This port has the spread, crown fire and ember kernels; it has no holding and no town.
//
//   Front:   level set with a superbee-limited upwind scheme and second-order Runge-Kutta (Rehm and McDermott 2009), moved by the
//            Huygens velocity of an ellipse with its rear focus on the cell (Richards 1990; Mallet et al. 2009).
//   Surface: Rothermel (1972) with Albini (1976), capped at the midflame wind as Andrews, Cruz and Rothermel (2013) recommend.
//            Thin strips of non-fuel (a road, a rock outcrop much narrower than a cell) are crossed at the nearest fuel's rate; the
//            demo's data marks them (the Python driver's gap_codes), so the shader sees only fuel.
//   Shape:   Alexander (1985), or FBP's curves (Forestry Canada 1992; Wotton et al. 2009), with the flank guarded so it never slows as
//            the wind rises, and backing at the no-wind rate. Head direction: wind and slope added as vectors (Rothermel 1983).
//   Crown:   Van Wagner (1977) to start, Cruz, Alexander and Wakimoto (2005) to spread.
//   Embers:  thrown when a cell ignites, Sardoy et al. (2008) for distance, Schroeder (1969) for ignition.
//
// The host never waits on the GPU: each cycle's counts, its time step and the clock live in `st`. The kernels over the active tiles
// launch a fixed number of workgroups that step through the list, one tile of 8 x 8 cells at a time, because an indirect launch costs
// a hundred times a direct one in Chrome. Only tiles near a front are touched.

const TILE: i32 = 8;
const CYCLE: f32 = 16.0;
const CFL: f32 = 0.5;
const BAND_CELLS: f32 = 3.0;
const REFRESH_S: f32 = 300.0;
const MAX_DT_S: f32 = 30.0;
const MAX_RATE: f32 = 8.0;
const NEVER: i32 = 2147483647;
const NOT: f32 = 3.0e38; // a cell's arrival before it burns (the CUDA core's INFINITY)
const SPAN: u32 = 65535u; // workgroups along x before a launch wraps onto y

struct Dims {
  ny: i32, nx: i32, tny: i32, tnx: i32,
  members: i32, ncell: i32, ntile: i32, nfuel: i32,
  wy: i32, wx: i32, wh: i32, i0: i32,
  j0: i32, nw: i32, n: i32, nt: i32,
  cell: f32, wr: f32, band: f32, offset: f32,
  tstop: f32, _a: f32, _b: f32, _c: f32,
}

// One row of the fuel table, in its order (the CUDA core's Fuel).
struct Fuel {
  fd: vec4f, wfd: vec4f, ed: vec4f, fl: vec2f, el: vec2f,
  fid: f32, fil: f32, wnd: f32, wnl: f32, gh: f32, xi: f32, rhob: f32, mxd: f32, w: f32, kw: f32, bw: f32, ks: f32, tr: f32, adj: f32,
  mh: f32, mw: f32, sigma: f32, group: f32, code: f32, lin: f32,
}

// One member's settings, in the order of the Python driver's PARAMS up to holding, then the flank fix's three switches
// (firecore.ts PARAMS).
struct Params {
  wind: f32, turn: f32, moist: f32, ulim: f32, lb: f32, lb_max: f32, crown_ros: f32, crown_init: f32, foliar: f32,
  ember_rate: f32, ember_dist: f32, ember_lat: f32, ember_delay: f32, ember_pign: f32, seed: f32, law: f32, lin_q: f32, lin_p: f32,
  wind_p: f32,
  shape: f32, // the ellipse's length to breadth: 0 Alexander (1985), 1 FBP's curves for grass and the rest
  flank: f32, // 1 keeps a flank from running slower than with no wind, or than in a weaker wind
  back: f32, // 1 holds backing to the no-wind rate; 0 is the ellipse's back. Each of these three is on at 0.5 or more
}

// The run's clock and counts. The scalars are written by one thread at a time, between launches.
struct State {
  counts: array<atomic<u32>, 2>, // tiles listed, tiles new to this refresh
  rmax: atomic<u32>, // fastest head since the refresh, mm/s
  burned: atomic<u32>,
  t: f32, dt: f32, step: f32, t0: f32,
  next_refresh: f32, rid: i32, cycles: i32, live: i32,
  phys: i32, done: i32, steps: i32, scan: i32,
}

@group(0) @binding(0) var<uniform> D: Dims;
// per cell: the fuel's row, then (sx, sy), (waf, cbh), (cbd, ch) as half-float pairs
@group(0) @binding(1) var<storage, read> cells: array<vec4u>;
// u, v, m1, m10, m100, t2, each hours x wy x wx
@group(0) @binding(2) var<storage, read> wxs: array<f32>;
@group(0) @binding(3) var<storage, read> fuels: array<Fuel>;
@group(0) @binding(4) var<storage, read> params: array<Params>;
// per member and cell, each n long: phi, phi2, T, ib, a, b, c, hx, hy, iq
@group(0) @binding(5) var<storage, read_write> F: array<f32>;
// per member and cell: spot, landed
@group(0) @binding(6) var<storage, read_write> I: array<atomic<i32>>;
// per member and tile, each nt long: keep, tile_q, wake, stamp, list, physlist
@group(0) @binding(7) var<storage, read_write> G: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read_write> st: State;

fn PHI() -> i32 { return 0; }
fn PHI2() -> i32 { return D.n; }
fn TT() -> i32 { return 2 * D.n; }
fn IB() -> i32 { return 3 * D.n; }
fn EA() -> i32 { return 4 * D.n; }
fn EB() -> i32 { return 5 * D.n; }
fn EC() -> i32 { return 6 * D.n; }
fn HX() -> i32 { return 7 * D.n; }
fn HY() -> i32 { return 8 * D.n; }
fn IQ() -> i32 { return 9 * D.n; }
fn SPOT() -> i32 { return 0; }
fn LANDED() -> i32 { return D.n; }
fn KEEP() -> i32 { return 0; }
fn TILEQ() -> i32 { return D.nt; }
fn WAKE() -> i32 { return 2 * D.nt; }
fn STAMP() -> i32 { return 3 * D.nt; }
fn LIST() -> i32 { return 4 * D.nt; }
fn PLIST() -> i32 { return 5 * D.nt; }

// x^y as C's powf has it at x = 0, where WGSL's pow is undefined
fn powz(x: f32, y: f32) -> f32 {
  if (x > 0.0) { return pow(x, y); }
  return select(0.0, 1.0, y == 0.0);
}

fn damping(m: f32, mx: f32) -> f32 {
  let r = min(m / mx, 1.0);
  return 1.0 + r * (-2.59 + r * (5.11 - 3.52 * r));
}

// Spread with no wind or slope (feet per minute) and reaction intensity (BTU per square foot per minute). Moisture in fractions.
fn rothermel(f: Fuel, m1: f32, m10: f32, m100: f32) -> vec2f {
  let md = vec4f(m1, m10, m100, m1);
  let dead = dot(f.fd, md);
  let fine = dot(f.wfd, md);
  let qd = dot(f.fd * f.ed, vec4f(250.0) + 1116.0 * md);
  let live = f.fl.x * f.mh + f.fl.y * f.mw;
  let mxl = max(f.mxd, 2.9 * f.w * (1.0 - fine / f.mxd) - 0.226);
  let ir = f.gh * (f.wnd * damping(dead, f.mxd) + f.wnl * damping(live, mxl));
  let ql = f.fl.x * f.el.x * (250.0 + 1116.0 * f.mh) + f.fl.y * f.el.y * (250.0 + 1116.0 * f.mw);
  return vec2f(ir * f.xi / (f.rhob * (f.fid * qd + f.fil * ql)), ir);
}

// A field at an hour and a fractional place on the weather grid, linear in time and space.
struct Wx { h0: i32, h1: i32, i0: i32, i1: i32, j0: i32, j1: i32, fh: f32, fi: f32, fj: f32 }

fn wx_at(i: i32, j: i32, t: f32) -> Wx {
  var w: Wx;
  let h = clamp((t + D.offset) / 3600.0, 0.0, f32(D.wh - 1));
  w.h0 = i32(h);
  w.h1 = select(w.h0, w.h0 + 1, w.h0 + 1 < D.wh);
  w.fh = h - f32(w.h0);
  let gi = clamp((f32(i) + 0.5) / D.wr - 0.5, 0.0, f32(D.wy - 1));
  let gj = clamp((f32(j) + 0.5) / D.wr - 0.5, 0.0, f32(D.wx - 1));
  w.i0 = i32(gi);
  w.i1 = select(w.i0, w.i0 + 1, w.i0 + 1 < D.wy);
  w.fi = gi - f32(w.i0);
  w.j0 = i32(gj);
  w.j1 = select(w.j0, w.j0 + 1, w.j0 + 1 < D.wx);
  w.fj = gj - f32(w.j0);
  return w;
}

fn sample(k: i32, w: Wx) -> f32 {
  let s = D.wy * D.wx;
  let p0 = k * D.nw + w.h0 * s;
  let p1 = k * D.nw + w.h1 * s;
  let a0 = (1.0 - w.fj) * wxs[p0 + w.i0 * D.wx + w.j0] + w.fj * wxs[p0 + w.i0 * D.wx + w.j1];
  let b0 = (1.0 - w.fj) * wxs[p0 + w.i1 * D.wx + w.j0] + w.fj * wxs[p0 + w.i1 * D.wx + w.j1];
  let a1 = (1.0 - w.fj) * wxs[p1 + w.i0 * D.wx + w.j0] + w.fj * wxs[p1 + w.i0 * D.wx + w.j1];
  let b1 = (1.0 - w.fj) * wxs[p1 + w.i1 * D.wx + w.j0] + w.fj * wxs[p1 + w.i1 * D.wx + w.j1];
  return (1.0 - w.fh) * ((1.0 - w.fi) * a0 + w.fi * b0) + w.fh * ((1.0 - w.fi) * a1 + w.fi * b1);
}

fn member_wind(p: Params, w: Wx) -> vec2f {
  let u0 = sample(0, w) * p.wind;
  let v0 = sample(1, w) * p.wind;
  let cs = cos(p.turn);
  let sn = sin(p.turn);
  return vec2f(cs * u0 - sn * v0, sn * u0 + cs * v0);
}

// a tile's cell: its member, row and column
fn cell_of(tile: i32, q: i32) -> vec3i {
  let t = tile % D.ntile;
  return vec3i(tile / D.ntile, (t / D.tnx) * TILE + q / TILE, (t % D.tnx) * TILE + q % TILE);
}

// A cell's fuel row, 0 where nothing burns. A fire break (firecore.ts setBreaks) is kept in the word's upper 24 bits as the second it
// goes in, plus 1: from then on the cell has no fuel, so the front stops at it, though embers can still fly over.
fn fuel_at(cs: i32) -> i32 {
  let w = cells[cs].x;
  let cut = w >> 8u;
  if (cut != 0u && st.t >= f32(cut - 1u)) { return 0; }
  return i32(w & 255u);
}

// What a cell's head needs besides the wind.
struct Cell {
  r0: f32, r0m: f32, // spread with no wind or slope, feet per minute and metres per second
  iq0: f32, // the surface fire's heat per area, kJ per square metre
  m1: f32, waf: f32, sx: f32, sy: f32, cbd: f32, cbh: f32,
}

// The head in a wind: its rate after crown fire and the cap, metres per second; the push of wind and slope as a vector; the open
// 10 m wind that would give that push, km/h, which sets the ellipse's shape; and the share of the canopy that burns, 0 if none.
struct Head { rh: f32, vx: f32, vy: f32, vmag: f32, kmh: f32, crown: f32 }

fn head_at(f: Fuel, p: Params, k: Cell, u: f32, v: f32) -> Head {
  var h: Head;
  let speed = sqrt(u * u + v * v);
  // Midflame wind, feet per minute, from the 10 m wind through the 20 ft wind (Lawson and Armitage 2008).
  let um = speed / 1.15 * k.waf * 196.85;
  var part = 0.0;
  if (k.r0 > 1e-6) {
    var wr = select(0.0, k.r0m * f.kw * powz(um, f.bw), um > 0.0);
    if (p.wind_p != 0.0 && um > 0.0) { wr *= powz(speed / 10.0, p.wind_p); }
    if (p.ulim > 0.0) { wr = min(wr, p.ulim * um * 0.00508); }
    let wl = f.lin * 10.0 * powz(speed / 10.0, p.lin_p) * exp(-p.lin_q * (k.m1 * 100.0 - 6.0));
    if (p.law >= 1.0) {
      part = wr;
    } else if (p.law <= 0.0) {
      part = wl;
    } else {
      part = powz(wr, p.law) * powz(wl, 1.0 - p.law);
    }
  }
  let tan2 = k.sx * k.sx + k.sy * k.sy;
  let tanv = sqrt(tan2);
  let phis = f.ks * tan2;
  let sl = k.r0m * phis;
  let wx_ = select(0.0, u / speed, speed > 1e-3);
  let wy_ = select(0.0, v / speed, speed > 1e-3);
  let sx_ = select(0.0, k.sx / tanv, tanv > 1e-5);
  let sy_ = select(0.0, k.sy / tanv, tanv > 1e-5);
  h.vx = part * wx_ + sl * sx_;
  h.vy = part * wy_ + sl * sy_;
  h.vmag = sqrt(h.vx * h.vx + h.vy * h.vy);
  var rh = k.r0m + h.vmag;

  // The open 10 m wind that would give this effect, in km/h, for the ellipse's shape: the wind itself, plus the slope's equal.
  let us = select(0.0, powz(phis / f.kw, 1.0 / f.bw) / max(k.waf, 0.2) * 1.15 * 0.00508 * 3.6, phis > 0.0);
  let kw_ = speed * 3.6;
  let kx = kw_ * wx_ + us * sx_;
  let ky = kw_ * wy_ + us * sy_;
  h.kmh = sqrt(kx * kx + ky * ky);

  h.crown = 0.0;
  if (p.crown_ros > 0.0 && k.cbd > 0.0) {
    let cbh = max(k.cbh, 0.1);
    let i0 = pow(0.01 * cbh * (460.0 + 25.9 * p.foliar), 1.5) * p.crown_init;
    if (k.iq0 * rh >= i0) {
      let wind_kmh = speed * 3.6;
      let act = p.crown_ros * 11.02 * powz(wind_kmh, 0.90) * pow(k.cbd, 0.19) * exp(-0.17 * k.m1 * 100.0) / 60.0;
      let cac = act / (3.0 / k.cbd / 60.0);
      let rc = select(act * exp(-cac), act, cac >= 1.0);
      if (rc > rh) { rh = rc; }
      h.crown = select(0.5, 1.0, cac >= 1.0);
    }
  }
  h.rh = min(rh, MAX_RATE);
  return h;
}

// The ellipse's length to breadth at this open wind plus the slope's equal, km/h. With shape on, shrub, timber and crown cells
// take FBP's curve, which levels off at 9.7 (Forestry Canada Fire Danger Group 1992, Eq. 79), and grass takes McArthur's
// (Cheney 1981), as corrected in Wotton, Alexander and Taylor (2009, Eq. 80a). Alexander's (1985) power law climbs as the wind to
// the power 2.15 until its cap, faster than most heads grow, so a flank slows as the wind rises.
fn length_to_breadth(f: Fuel, p: Params, kmh: f32) -> f32 {
  if (p.shape < 0.5) { return min(1.0 + p.lb * 0.0012 * powz(kmh, 2.154), p.lb_max); }
  let grass = f.code > 100.5 && f.code < 109.5; // Scott and Burgan's GR1 to GR9
  var rise: f32;
  if (grass) {
    rise = select(0.0, 1.1 * powz(kmh, 0.464) - 1.0, kmh >= 1.0);
  } else {
    rise = 8.729 * powz(1.0 - exp(-0.030 * kmh), 2.155);
  }
  return min(1.0 + p.lb * rise, p.lb_max);
}

// The ellipse from its head rate and length to breadth: its half-length a, half-breadth b and centre's offset c from the cell.
// Backing runs at the ellipse's own rate, or, with back on, at the cell's no-wind rate, as backing fires do in every study of them.
fn ellipse(p: Params, rh: f32, lb: f32, r0m: f32) -> vec3f {
  var rb: f32;
  if (p.back >= 0.5) {
    rb = min(r0m, rh);
  } else {
    let e = sqrt(max(1.0 - 1.0 / (lb * lb), 0.0));
    rb = rh * (1.0 - e) / (1.0 + e);
  }
  let a = 0.5 * (rh + rb);
  return vec3f(a, a / lb, 0.5 * (rh - rb));
}

// With flank on, a flank is checked against the same cell on flat ground in weaker winds from the same direction: the wind times
// 0.9, 0.81 and so on for this many rungs, and then none. It takes the fastest, so more wind never means a slower flank, whatever
// the head and shape laws do between them. The ladder leaves the slope out: in a weak wind the slope runs the head upslope, and
// nothing measured says that flank should carry over to a head the wind sends another way.
const FLANK_RUNGS: i32 = 20;
const FLANK_STEP: f32 = 0.9;

// Each cell's Huygens ellipse for the coming few minutes.
@compute @workgroup_size(64)
fn physicsCs(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) ng: vec3u, @builtin(local_invocation_index) q: u32) {
  for (var g = i32(wid.x); g < st.phys; g += i32(ng.x)) { physics(g, q); }
}

fn physics(g: i32, q: u32) {
  let tile = atomicLoad(&G[PLIST() + g]);
  let mij = cell_of(tile, i32(q));
  let m = mij.x;
  let i = mij.y;
  let j = mij.z;
  if (i >= D.ny || j >= D.nx) { return; }
  let cs = i * D.nx + j;
  let cm = m * D.ncell + cs;
  let cl = cells[cs];
  let fi = fuel_at(cs);
  if (fi == 0) {
    F[EA() + cm] = 0.0;
    F[EB() + cm] = 0.0;
    F[EC() + cm] = 0.0;
    return;
  }
  let f = fuels[m * D.nfuel + fi];
  let p = params[m];
  let t = st.t;
  let slope = unpack2x16float(cl.y);
  let wafcbh = unpack2x16float(cl.z);
  let cbdch = unpack2x16float(cl.w);

  let w = wx_at(i, j, t);
  let uv = member_wind(p, w);
  let m1 = sample(2, w) * p.moist;
  let m10 = sample(3, w) * p.moist;
  let m100 = sample(4, w) * p.moist;
  let rr = rothermel(f, m1, m10, m100);

  var k: Cell;
  k.r0 = rr.x * f.adj;
  k.r0m = k.r0 * 0.00508; // metres per second, as is all that follows
  k.iq0 = rr.y * f.tr * 11.3565; // kJ per square metre, so intensity in kW/m is iq x rate in m/s
  k.m1 = m1;
  k.waf = wafcbh.x;
  k.sx = slope.x;
  k.sy = slope.y;
  k.cbd = cbdch.x;
  k.cbh = wafcbh.y;
  let h = head_at(f, p, k, uv.x, uv.y);
  let el = ellipse(p, h.rh, length_to_breadth(f, p, h.kmh), k.r0m);
  var b = el.y;
  if (p.flank >= 0.5) {
    var level = k;
    level.sx = 0.0;
    level.sy = 0.0;
    var most = b;
    var s = 1.0;
    for (var n = 0; n <= FLANK_RUNGS; n++) {
      s = select(0.0, s * FLANK_STEP, n < FLANK_RUNGS);
      let g = head_at(f, p, level, uv.x * s, uv.y * s);
      most = max(most, ellipse(p, g.rh, length_to_breadth(f, p, g.kmh), k.r0m).y);
    }
    b = min(max(most, k.r0m), el.x); // never below the no-wind rate, and never wider than long
  }
  F[EA() + cm] = el.x;
  F[EB() + cm] = b;
  F[EC() + cm] = el.z;
  if (h.vmag > 1e-7) {
    F[HX() + cm] = h.vx / h.vmag;
    F[HY() + cm] = h.vy / h.vmag;
  } else {
    F[HX() + cm] = 1.0;
    F[HY() + cm] = 0.0;
  }
  F[IQ() + cm] = k.iq0 + select(0.0, k.cbd * max(cbdch.y - wafcbh.y, 0.0) * 18000.0 * h.crown, h.crown > 0.0);
  atomicMax(&st.rmax, u32(h.rh * 1000.0));
}

// The value at a face, from its upwind cell, downwind cell and the cell upwind of that, with the superbee limiter.
fn face(up: f32, down: f32, far: f32) -> f32 {
  let d = down - up;
  if (abs(d) < 1e-5) { return up; }
  let r = (up - far) / d;
  let psi = max(0.0, max(min(2.0 * r, 1.0), min(r, 2.0)));
  return up + 0.5 * psi * d;
}

fn upwind(v: f32, m2: f32, m1: f32, p0: f32, p1: f32, p2: f32) -> f32 {
  if (v > 0.0) { return face(p0, p1, m1) - face(m1, p0, m2); }
  return face(p1, p0, p2) - face(p0, m1, p1);
}

// One Runge-Kutta stage. The first: phi2 = phi + dt L(phi). The last: phi = (phi + phi2 + dt L(phi2)) / 2, recording arrivals and
// taking ember ignitions.
fn advect(g: i32, q: u32, last: bool) {
  let dt = st.step;
  if (dt <= 0.0) { return; }
  let t = st.t;
  let tile = atomicLoad(&G[LIST() + g]);
  let mij = cell_of(tile, i32(q));
  let m = mij.x;
  let i = mij.y;
  let j = mij.z;
  if (i >= D.ny || j >= D.nx) { return; }
  let src = select(PHI(), PHI2(), last);
  let top = src + m * D.ncell;
  let c = m * D.ncell + i * D.nx + j;
  let p0 = F[top + i * D.nx + j];
  var next = p0;
  var rate = 0.0;
  let a = F[EA() + c];
  if (a > 0.0) {
    let im1 = select(i, i - 1, i > 0);
    let im2 = select(im1, i - 2, i > 1);
    let ip1 = select(i, i + 1, i + 1 < D.ny);
    let ip2 = select(ip1, i + 2, i + 2 < D.ny);
    let jm1 = select(j, j - 1, j > 0);
    let jm2 = select(jm1, j - 2, j > 1);
    let jp1 = select(j, j + 1, j + 1 < D.nx);
    let jp2 = select(jp1, j + 2, j + 2 < D.nx);
    let e1 = F[top + i * D.nx + jp1];
    let e2 = F[top + i * D.nx + jp2];
    let w1 = F[top + i * D.nx + jm1];
    let w2 = F[top + i * D.nx + jm2];
    let n1 = F[top + im1 * D.nx + j];
    let n2 = F[top + im2 * D.nx + j];
    let s1 = F[top + ip1 * D.nx + j];
    let s2 = F[top + ip2 * D.nx + j];
    // The normal, into the unburned side: central differences, or one-sided where the cell sits in a valley between fronts.
    var gx = 0.5 * (e1 - w1);
    var gy = 0.5 * (n1 - s1);
    let dw = p0 - w1;
    let de = e1 - p0;
    let ds = p0 - s1;
    let dn = n1 - p0;
    let big = max(max(abs(dw), abs(de)), max(abs(ds), abs(dn)));
    if (gx * gx + gy * gy < 0.0625 * big * big) {
      gx = select(min(de, 0.0), max(dw, 0.0), max(dw, 0.0) > max(-de, 0.0));
      gy = select(min(dn, 0.0), max(ds, 0.0), max(ds, 0.0) > max(-dn, 0.0));
    }
    let gm = sqrt(gx * gx + gy * gy);
    if (gm > 1e-5) {
      let nx = gx / gm;
      let ny = gy / gm;
      let hx = F[HX() + c];
      let hy = F[HY() + c];
      let b = F[EB() + c];
      let ce = F[EC() + c];
      let nh = nx * hx + ny * hy;
      let nt = -nx * hy + ny * hx;
      let s = sqrt(a * a * nh * nh + b * b * nt * nt);
      let vh = ce + select(0.0, a * a * nh / s, s > 1e-7);
      let vt = select(0.0, b * b * nt / s, s > 1e-7);
      let vx = vh * hx - vt * hy;
      let vy = vh * hy + vt * hx;
      let dcol = upwind(vx, w2, w1, p0, e1, e2);
      let vrow = -vy;
      let drow = upwind(vrow, n2, n1, p0, s1, s2);
      rate = ce * nh + s;
      next = p0 - dt * (vx * dcol + vrow * drow) / D.cell;
    }
  }
  if (!last) {
    F[PHI2() + c] = max(next, -D.band);
    return;
  }
  let old = F[PHI() + c];
  var out = 0.5 * old + 0.5 * next;
  out = clamp(min(out, old), -D.band, D.band);
  if (old > 0.0) {
    let sp = atomicLoad(&I[SPOT() + c]);
    if (sp != NEVER && f32(sp) <= t + dt && out > 0.0) {
      out = -0.25 * D.cell;
      F[TT() + c] = max(f32(sp), t);
      F[IB() + c] = 0.0;
      atomicAdd(&st.burned, 1u);
    } else if (out <= 0.0) {
      F[TT() + c] = t + dt * old / (old - out);
      let ib = F[IQ() + c] * rate;
      F[IB() + c] = ib;
      atomicMax(&G[TILEQ() + tile], i32(ib));
      atomicAdd(&st.burned, 1u);
    }
  }
  F[PHI() + c] = out;
}

@compute @workgroup_size(64)
fn advect1Cs(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) ng: vec3u, @builtin(local_invocation_index) q: u32) {
  for (var g = i32(wid.x); g < st.live; g += i32(ng.x)) { advect(g, q, false); }
}

@compute @workgroup_size(64)
fn advect2Cs(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) ng: vec3u, @builtin(local_invocation_index) q: u32) {
  for (var g = i32(wid.x); g < st.live; g += i32(ng.x)) { advect(g, q, true); }
}

@compute @workgroup_size(64)
fn copyCs(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) ng: vec3u, @builtin(local_invocation_index) q: u32) {
  for (var g = i32(wid.x); g < st.live; g += i32(ng.x)) { copyTile(g, q); }
}

fn copyTile(g: i32, q: u32) {
  let mij = cell_of(atomicLoad(&G[LIST() + g]), i32(q));
  if (mij.y >= D.ny || mij.z >= D.nx) { return; }
  let c = mij.x * D.ncell + mij.y * D.nx + mij.z;
  F[PHI2() + c] = F[PHI() + c];
}

// Which of the last cycle's tiles still hold a front. Runs before the list is rebuilt, so it reads the last cycle's list.
@compute @workgroup_size(64)
fn scanCs(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) ng: vec3u, @builtin(local_invocation_index) q: u32) {
  if (st.done != 0 || st.scan == 0) { return; }
  for (var g = i32(wid.x); g < st.live; g += i32(ng.x)) { scanTile(g, q); }
}

fn scanTile(g: i32, q: u32) {
  let tile = atomicLoad(&G[LIST() + g]);
  let mij = cell_of(tile, i32(q));
  if (mij.y >= D.ny || mij.z >= D.nx) { return; }
  if (abs(F[PHI() + mij.x * D.ncell + mij.y * D.nx + mij.z]) < D.band * 0.999) { atomicStore(&G[KEEP() + tile], 1); }
}

@compute @workgroup_size(256)
fn clearKeepCs(@builtin(global_invocation_id) gid: vec3u) {
  let k = i32(gid.x);
  if (k >= D.nt || st.done != 0 || st.scan == 0) { return; }
  atomicStore(&G[KEEP() + k], 0);
}

// The active tiles: those holding a front, their neighbours, and those an ember is about to light.
@compute @workgroup_size(256)
fn listCs(@builtin(global_invocation_id) gid: vec3u) {
  let tile = i32(gid.x);
  if (tile >= D.nt || st.done != 0) { return; }
  let m = tile / D.ntile;
  let t = tile % D.ntile;
  let ty = t / D.tnx;
  let tx = t % D.tnx;
  var on = false;
  for (var dy = -1; dy <= 1 && !on; dy++) {
    for (var dx = -1; dx <= 1 && !on; dx++) {
      let a = ty + dy;
      let b = tx + dx;
      if (a >= 0 && b >= 0 && a < D.tny && b < D.tnx && atomicLoad(&G[KEEP() + m * D.ntile + a * D.tnx + b]) != 0) { on = true; }
    }
  }
  let until = i32(st.t + CYCLE * st.dt) + 1;
  if (atomicLoad(&G[WAKE() + tile]) <= until) { on = true; }
  if (!on) { return; }
  atomicStore(&G[LIST() + i32(atomicAdd(&st.counts[0], 1u))], tile);
  if (atomicLoad(&G[STAMP() + tile]) != st.rid) {
    atomicStore(&G[STAMP() + tile], st.rid);
    atomicStore(&G[PLIST() + i32(atomicAdd(&st.counts[1], 1u))], tile);
  }
}

// The cycle's start: a refresh every REFRESH_S, and the counts cleared for the list.
@compute @workgroup_size(1)
fn beginCs() {
  if (st.done != 0) { return; }
  if (st.t >= D.tstop) {
    st.done = 1;
    return;
  }
  if (st.t >= st.next_refresh) {
    st.rid += 1;
    st.next_refresh = st.t + REFRESH_S;
    atomicStore(&st.rmax, 0u);
  }
  st.scan = select(0, 1, st.cycles > 0);
  st.cycles += 1;
  atomicStore(&st.counts[0], 0u);
  atomicStore(&st.counts[1], 0u);
}

// The listed counts, for the kernels over the list. A cycle with nothing active ends the run, as the CUDA core's does.
@compute @workgroup_size(1)
fn countCs() {
  if (st.done == 0) {
    st.live = i32(atomicLoad(&st.counts[0]));
    st.phys = i32(atomicLoad(&st.counts[1]));
    if (st.live == 0) { st.done = 1; }
  }
  if (st.done != 0) {
    st.live = 0;
    st.phys = 0;
  }
}

// The time step for the cycle, from the fastest head since the refresh.
@compute @workgroup_size(1)
fn stepCs() {
  if (st.done != 0) { return; }
  let fastest = max(f32(atomicLoad(&st.rmax)) / 1000.0, 0.01);
  st.dt = min(CFL * D.cell / (1.4143 * fastest), MAX_DT_S);
  st.t0 = st.t;
  st.step = max(min(st.dt, D.tstop - st.t), 0.0);
}

@compute @workgroup_size(1)
fn tickCs() {
  if (st.done != 0 || st.step <= 0.0) { return; }
  st.t += st.step;
  st.steps += 1;
  st.step = max(min(st.dt, D.tstop - st.t), 0.0);
}

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

fn unit(h: ptr<function, u32>) -> f32 {
  *h = pcg(*h);
  return f32(*h >> 8u) * (1.0 / 16777216.0);
}

fn normal(h: ptr<function, u32>) -> f32 {
  let a = max(unit(h), 1e-7);
  let b = unit(h);
  return sqrt(-2.0 * log(a)) * cos(6.2831853 * b);
}

// Schroeder's (1969) chance that a firebrand lights fine fuel, as Rothermel (1983) gives it. Moisture in percent, air in Celsius.
fn ignition_chance(m: f32, t_c: f32) -> f32 {
  let q = 144.512 - 0.266 * t_c - 0.00058 * t_c * t_c - t_c * m / 100.0 + 18.54 * (1.0 - exp(-0.151 * m)) + 6.4 * m;
  let xv = (400.0 - q) / 10.0;
  if (xv <= 0.0) { return 0.0; }
  return clamp(0.000048 * pow(xv, 4.3) / 50.0, 0.0, 1.0);
}

// n embers from a fire at this cell at this time, of q MW/m.
fn throw_embers(p: Params, m: i32, i: i32, j: i32, tc: f32, q: f32, n: i32, h: ptr<function, u32>) {
  let w = wx_at(i, j, tc);
  let uv = member_wind(p, w);
  let speed = max(sqrt(uv.x * uv.x + uv.y * uv.y), 0.5);
  let ux = uv.x / speed;
  let uy = uv.y / speed;
  let lc = pow(q * 1e6 / (1.2 * 1005.0 * 300.0 * 3.132), 2.0 / 3.0);
  let fr = speed / sqrt(9.81 * lc);
  var mu: f32;
  var sg: f32;
  if (fr <= 1.0) {
    mu = 1.47 * pow(q, 0.54) * pow(speed, -0.55) + 1.14;
    sg = 0.86 * pow(q, -0.21) * pow(speed, 0.44) + 0.19;
  } else {
    mu = 1.32 * pow(q, 0.26) * pow(speed, 0.11) - 0.02;
    sg = 4.95 * pow(q, -0.01) * pow(speed, -0.02) - 3.48;
  }
  for (var k = 0; k < n; k++) {
    let d = min(p.ember_dist * exp(mu + max(sg, 0.05) * normal(h)), 10000.0);
    let side = p.ember_lat * d * normal(h);
    let lj = j + i32(floor((d * ux - side * uy) / D.cell + 0.5));
    let li = i - i32(floor((d * uy + side * ux) / D.cell + 0.5));
    if (li < 0 || lj < 0 || li >= D.ny || lj >= D.nx) { continue; }
    let ls = li * D.nx + lj;
    let lm = m * D.ncell + ls;
    if (fuel_at(ls) == 0) { continue; }
    atomicAdd(&I[LANDED() + lm], 1);
    if (F[PHI() + lm] <= 0.0) { continue; }
    let wl = wx_at(li, lj, tc);
    let moist = sample(2, wl) * p.moist * 100.0;
    let chance = ignition_chance(moist, sample(5, wl)) * p.ember_pign;
    if (unit(h) >= chance) { continue; }
    let when = i32(tc + d / speed + p.ember_delay);
    atomicMin(&I[SPOT() + lm], when);
    atomicMin(&G[WAKE() + m * D.ntile + (li / TILE) * D.tnx + lj / TILE], when);
  }
}

// Embers from the cells that ignited in the cycle.
@compute @workgroup_size(64)
fn emberCs(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) ng: vec3u, @builtin(local_invocation_index) q: u32) {
  for (var g = i32(wid.x); g < st.live; g += i32(ng.x)) { ember(g, q); }
}

fn ember(g: i32, q: u32) {
  let mij = cell_of(atomicLoad(&G[LIST() + g]), i32(q));
  let m = mij.x;
  let i = mij.y;
  let j = mij.z;
  if (i >= D.ny || j >= D.nx) { return; }
  let cm = m * D.ncell + i * D.nx + j;
  let tc = F[TT() + cm];
  if (!(tc > st.t0 && tc <= st.t)) { return; }
  let p = params[m];
  let mw = F[IB() + cm] / 1000.0; // MW/m
  if (p.ember_rate <= 0.0 || mw < 0.1) { return; }
  var h = pcg(u32(cm) ^ (u32(p.seed) * 2654435761u));
  let n = i32(min(p.ember_rate * mw + unit(&h), 8.0));
  if (n <= 0) { return; }
  throw_embers(p, m, i, j, tc, mw, n, &h);
}

// A fresh start: the level set around the ignition, nothing burned.
@compute @workgroup_size(256)
fn initCs(@builtin(global_invocation_id) gid: vec3u) {
  let k = i32(gid.x + gid.y * SPAN * 256u);
  if (k >= D.n) { return; }
  let cs = k % D.ncell;
  let i = cs / D.nx;
  let j = cs % D.nx;
  let d = D.cell * sqrt(f32((i - D.i0) * (i - D.i0) + (j - D.j0) * (j - D.j0))) - D.cell;
  let p = select(D.band, clamp(d, -D.band, D.band), fuel_at(cs) != 0 || (i == D.i0 && j == D.j0));
  F[PHI() + k] = p;
  F[PHI2() + k] = p;
  F[TT() + k] = select(NOT, 0.0, p < 0.0);
  F[IB() + k] = 0.0;
  F[EA() + k] = 0.0;
  F[EB() + k] = 0.0;
  F[EC() + k] = 0.0;
  atomicStore(&I[SPOT() + k], NEVER);
  atomicStore(&I[LANDED() + k], 0);
}

@compute @workgroup_size(256)
fn initTilesCs(@builtin(global_invocation_id) gid: vec3u) {
  let k = i32(gid.x);
  if (k >= D.nt) { return; }
  let seed = (D.i0 / TILE) * D.tnx + D.j0 / TILE;
  atomicStore(&G[KEEP() + k], select(0, 1, k % D.ntile == seed));
  atomicStore(&G[TILEQ() + k], 0);
  atomicStore(&G[WAKE() + k], NEVER);
  atomicStore(&G[STAMP() + k], -1);
}

// ---- What the page draws: its field texture, filled from the run as it goes ----
// Each frame rewrites only the active tiles' cells (fieldTilesCs). A few times a second, and at the end, every cell is written and
// the hours' acres and boxes counted (fieldCs), each workgroup adding up its own cells first: a large fire has hundreds of thousands
// of burned cells, and one global atomic each on the same few counters would stall a small GPU.

const NEVER_H: f32 = 72.0; // the page's NEVER: past the 48 h timeline
const BINS: u32 = 49u; // hours 0 to 48
const BIN_INTS: u32 = 245u; // BINS x 5
const FAR: i32 = 65535;

// per cell, the observed arrival the page already had (field.bin's fourth channel)
@group(1) @binding(1) var<storage, read> obs: array<f32>;
@group(1) @binding(2) var field: texture_storage_2d<rgba16float, write>;
// per hour's bin: cells reached, and the box they lie in as max column, max row, FAR - min column, FAR - min row
@group(1) @binding(3) var<storage, read_write> bins: array<atomic<i32>>;

var<workgroup> wbins: array<atomic<i32>, 245>;

// a cell's texel, and its hour's bin (-1 where it hasn't burned)
fn writeCell(c: i32) -> i32 {
  let T = F[TT() + c];
  let reached = T < NOT && T <= D.tstop;
  let h = select(NEVER_H, T / 3600.0, reached);
  let ib = F[IB() + c];
  let flame = select(0.0, 0.0775 * pow(ib, 0.46), ib > 0.0);
  textureStore(field, vec2i(c % D.nx, c / D.nx), vec4f(h, flame, f32(atomicLoad(&I[LANDED() + c])), obs[c]));
  return select(-1, clamp(i32(floor(h)), 0, i32(BINS) - 1), reached);
}

@compute @workgroup_size(64)
fn fieldTilesCs(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) ng: vec3u, @builtin(local_invocation_index) q: u32) {
  for (var g = i32(wid.x); g < st.live; g += i32(ng.x)) {
    let mij = cell_of(atomicLoad(&G[LIST() + g]), i32(q));
    if (mij.x == 0 && mij.y < D.ny && mij.z < D.nx) { _ = writeCell(mij.y * D.nx + mij.z); }
  }
}

@compute @workgroup_size(256)
fn fieldCs(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  for (var k = li; k < BIN_INTS; k += 256u) { atomicStore(&wbins[k], 0); }
  workgroupBarrier();
  let c = i32(gid.x + gid.y * SPAN * 256u);
  if (c < D.ncell) {
    let b = writeCell(c);
    if (b >= 0) {
      let i = c / D.nx;
      let j = c % D.nx;
      let o = u32(b) * 5u;
      atomicAdd(&wbins[o], 1);
      atomicMax(&wbins[o + 1u], j);
      atomicMax(&wbins[o + 2u], i);
      atomicMax(&wbins[o + 3u], FAR - j);
      atomicMax(&wbins[o + 4u], FAR - i);
    }
  }
  workgroupBarrier();
  for (var k = li; k < BIN_INTS; k += 256u) {
    let v = atomicLoad(&wbins[k]);
    if (v == 0) { continue; }
    if (k % 5u == 0u) {
      atomicAdd(&bins[k], v);
    } else {
      atomicMax(&bins[k], v);
    }
  }
}

// ---- The run against one mapped perimeter, as the scorer scores it (score_maps) ----

struct ScoreU { k: u32, bytes: u32, hours: f32, _a: f32 }
// every map's burned cells, numpy's packbits one after another, read as little-endian words
@group(1) @binding(4) var<storage, read> mapBits: array<u32>;
// both, the model's, the map's
@group(1) @binding(5) var<storage, read_write> counts: array<atomic<u32>, 3>;
@group(1) @binding(6) var<uniform> S: ScoreU;

var<workgroup> wcounts: array<atomic<u32>, 3>;

@compute @workgroup_size(256)
fn scoreCs(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < 3u) { atomicStore(&wcounts[li], 0u); }
  workgroupBarrier();
  let c = gid.x + gid.y * SPAN * 256u;
  if (c < u32(D.ncell)) {
    let byte = S.k * S.bytes + (c >> 3u);
    let o = (mapBits[byte >> 2u] >> (8u * (byte & 3u) + 7u - (c & 7u))) & 1u;
    let m = select(0u, 1u, F[TT() + i32(c)] <= S.hours * 3600.0);
    if ((o & m) != 0u) { atomicAdd(&wcounts[0], 1u); }
    if (m != 0u) { atomicAdd(&wcounts[1], 1u); }
    if (o != 0u) { atomicAdd(&wcounts[2], 1u); }
  }
  workgroupBarrier();
  if (li < 3u) { atomicAdd(&counts[li], atomicLoad(&wcounts[li])); }
}
