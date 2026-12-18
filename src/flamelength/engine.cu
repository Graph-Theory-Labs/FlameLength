// The fire core: a narrow-band level set on the GPU, written from the published work.
//
//   Front:   level set with a superbee-limited upwind scheme and second-order Runge-Kutta (Rehm and McDermott 2009), moved by the
//            Huygens velocity of an ellipse with its rear focus on the cell (Richards 1990; Mallet et al. 2009).
//   Surface: Rothermel (1972) with Albini (1976), per fuels.py, capped at the midflame wind as Andrews, Cruz and Rothermel (2013)
//            recommend. The wind's part of the head rate can instead be a fitted power of the 10 m wind, a share of it at 10 m/s
//            (Cruz and Alexander 2019 give 10 % for forests and shrublands), or a blend of the two.
//   Shape:   Alexander (1985), or FBP's curves (Forestry Canada 1992; Wotton et al. 2009), with the flank guarded so it never slows as
//            the wind rises. Head direction: wind and slope added as vectors (Rothermel 1983).
//   Crown:   Van Wagner (1977) to start, Cruz, Alexander and Wakimoto (2005) to spread.
//   Embers:  thrown when a cell ignites, Sardoy et al. (2008) for distance, Schroeder (1969) for ignition.
//   Holding: each stretch of perimeter (a tile by the front) has a chance of being held, once crews have had time to arrive. It falls
//            with flame length, wind and distance from a road. A held tile stops spreading until an ember lights it. This is an
//            empirical rule, fitted on fires, and not a published model. Each member draws its own luck, so small fires can be caught whole.
//   Town:    a graph of building outlines. A building can catch from flames beside it, from an ember, or from a burning neighbour, by
//            their gap and the wind. Once alight it marks its cell burned, can light fuel beside it, and throws embers. Also an empirical rule.
//
// Every member runs in the same arrays and the same launches, so an ensemble or a batch of settings costs no more launches than
// one run. A member's cells sit one after another, and tiles of 8 x 8 cells are numbered across members. Only tiles near a
// front are touched. phi is below zero where burned and is held to +-3 cells, so a tile far from any front has nothing to do.

#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>

#define HD __host__ __device__
#define TILE 8
#define CYCLE 16        // steps between rebuilding the tile list; the front moves under 6 of a tile's 8 cells in that time
#define CFL 0.5f        // on |Vx| + |Vy|, the limit for this scheme
#define BAND_CELLS 3.0f
#define REFRESH_S 300.0f  // how long a cell keeps its spread rates
#define MAX_DT_S 30.0f
#define MAX_RATE 8.0f   // metres per second; the fastest head a cell may hold
#define NEVER INT_MAX
#define NBR 16          // a building's neighbours: its nearest within 100 m
#define FLAME_CELLS 2   // cells each way that a building can feel a flame from
#define FLAME_S 1800.0f  // how long a burned cell's flames count against a building beside it

#define CHECK(x)                                                                 \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) {                                                 \
            fprintf(stderr, "cuda: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

// One row of fuels.py's table, in its order.
struct Fuel {
    float fd[4], wfd[4], ed[4], fl[2], el[2];
    float fid, fil, wnd, wnl, gh, xi, rhob, mxd, w, kw, bw, ks, tr, adj, mh, mw, sigma, group, code, lin;
};

// One member's settings, in the order of core.py's PARAMS.
struct Params {
    float wind;         // factor on the 10 m wind
    float turn;         // radians added to the wind's direction, anticlockwise
    float moist;        // factor on dead moisture
    float ulim;         // Rothermel's wind part may not pass this factor x the midflame wind, 0 for no cap
    float lb;           // factor on (length to breadth - 1)
    float lb_max;
    float crown_ros;    // factor on the crown spread rate, 0 for no crown fire
    float crown_init;   // factor on the intensity that starts a crown fire
    float foliar;       // foliar moisture, percent
    float ember_rate;   // embers per cell per MW/m of the cell's fireline intensity
    float ember_dist;   // factor on the landing distance
    float ember_lat;    // crosswind spread, as a share of the distance
    float ember_delay;  // seconds from landing to a fire that spreads
    float ember_pign;   // factor on the chance of ignition
    float seed;
    float law;          // the wind's part of the head rate: 1 Rothermel's, 0 the wind law, between them a blend in logs
    float lin_q;        // the wind law's fall with dead fine moisture, per percent, from 6 %
    float lin_p;        // the wind law's power of the wind, about 10 m/s
    float wind_p;       // an added power of the wind on Rothermel's wind part, about 10 m/s; 0 is Rothermel as published
    float hold_rate;    // chance per hour of holding a stretch of perimeter, with no flames or wind, on a road; 0 for no holding
    float hold_t0;      // hours from ignition before anything is held
    float hold_ramp;    // hours from then until crews are at full strength
    float hold_l;       // flame length, metres: the chance falls by 1/e for each this much
    float hold_d;       // distance from a road, metres, likewise; 0 ignores roads
    float hold_w;       // 10 m wind, m/s, likewise; 0 ignores the wind
    float hold_sd;      // a member's luck: the spread of a lognormal factor on hold_rate
    float t_flame;      // a building's chance per hour of catching, per metre of flame beside it; the town is off if this, t_ember and t_nbr are 0
    float t_range;      // metres, how fast that falls with the flame's distance
    float t_ember;      // factor on an ember's chance of lighting a building it lands on
    float t_nbr;        // chance per hour of catching from a burning neighbour, at no gap and no wind
    float t_gap;        // metres, how fast that falls with the gap
    float t_wind;       // how much that rises with a neighbour upwind, per 10 m/s
    float t_burn;       // hours a building keeps burning
    float t_embers;     // embers a burning building throws
    float t_q;          // MW per metre those embers rise from, as in Sardoy's model
    float t_yard;       // chance a burning building lights each fuel cell beside it
    float shape;        // the ellipse's length to breadth: 0 Alexander (1985), 1 FBP's curves for grass and the rest
    float flank;        // 1 keeps a flank from running slower than with no wind, or than in a weaker wind
    float back;         // 1 holds backing to the no-wind rate; 0 is the ellipse's back. Each of these three is on at 0.5 or more
    // The conditioning experiment's three numbers, each as published at its default. None touches crown spread or embers.
    float rate;         // factor on the surface fire's spread wherever it spreads: head, flank, back and slope, both laws
    float c_wind;       // the wind's part of the head rate times (10 m wind / 10 m/s) to this power, after the cap; 0 as published
    float m_pow;        // fine dead moisture pulled towards 6 % (1 h) and 7.68 % (10 h), as m_ref (m / m_ref) ^ m_pow; 1 as published
};

struct Ctx {
    int ny, nx, tny, tnx, members, ncell, ntile, wy, wx, wh, nfuel;
    float cell, wr, band, offset;
    // shared by members
    const uint8_t* fuel;
    const float *sx, *sy, *waf, *cbh, *cbd, *ch;
    const float *u, *v, *m1, *m10, *m100, *t2;
    const float* road;  // per tile, metres from a road
    const Fuel* table;
    const Params* params;
    // per member and cell
    float *phi, *phi2, *T, *a, *b, *c, *hx, *hy, *iq, *ib;
    int *spot, *landed;
    // per tile across members
    uint8_t *keep, *held;
    unsigned* tile_q;  // highest fireline intensity to arrive since the last refresh, kW/m
    int *wake, *stamp, *list, *physlist;
    int* counts;  // tiles in list, tiles in physlist
    int* burned;  // cells ignited so far, all members
    unsigned* rmax;  // fastest head so far, mm/s
    // the town, shared by members: nodes sorted by cell
    int nn;
    const int *node_cell, *nbr, *nfirst, *ncount;
    const float *gap, *nx_, *ny_;
    // per member and node
    float* bT;
    int *bspot, *blist, *bcount;
    float* thot;  // per member and tile: when a building there last caught
};

HD inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

HD inline float damping(float m, float mx) {
    float r = fminf(m / mx, 1.0f);
    return 1.0f + r * (-2.59f + r * (5.11f - 3.52f * r));
}

// Spread with no wind or slope (feet per minute) and reaction intensity (BTU per square foot per minute). Moisture in fractions.
HD inline void rothermel(const Fuel& f, float m1, float m10, float m100, float& r0, float& ir) {
    const float md[4] = {m1, m10, m100, m1};
    float dead = 0, fine = 0, qd = 0;
    for (int k = 0; k < 4; k++) {
        dead += f.fd[k] * md[k];
        fine += f.wfd[k] * md[k];
        qd += f.fd[k] * f.ed[k] * (250.0f + 1116.0f * md[k]);
    }
    const float live = f.fl[0] * f.mh + f.fl[1] * f.mw;
    const float mxl = fmaxf(f.mxd, 2.9f * f.w * (1.0f - fine / f.mxd) - 0.226f);
    ir = f.gh * (f.wnd * damping(dead, f.mxd) + f.wnl * damping(live, mxl));
    const float ql = f.fl[0] * f.el[0] * (250.0f + 1116.0f * f.mh) + f.fl[1] * f.el[1] * (250.0f + 1116.0f * f.mw);
    r0 = ir * f.xi / (f.rhob * (f.fid * qd + f.fil * ql));
}

// A field at an hour and a fractional place on the weather grid, linear in time and space.
struct Wx {
    int h0, h1, i0, i1, j0, j1;
    float fh, fi, fj;
};

HD inline Wx wx_at(const Ctx& x, int i, int j, float t) {
    Wx w;
    const float h = clampf((t + x.offset) / 3600.0f, 0.0f, (float)(x.wh - 1));
    w.h0 = (int)h;
    w.h1 = w.h0 + 1 < x.wh ? w.h0 + 1 : w.h0;
    w.fh = h - w.h0;
    const float gi = clampf((i + 0.5f) / x.wr - 0.5f, 0.0f, (float)(x.wy - 1));
    const float gj = clampf((j + 0.5f) / x.wr - 0.5f, 0.0f, (float)(x.wx - 1));
    w.i0 = (int)gi;
    w.i1 = w.i0 + 1 < x.wy ? w.i0 + 1 : w.i0;
    w.fi = gi - w.i0;
    w.j0 = (int)gj;
    w.j1 = w.j0 + 1 < x.wx ? w.j0 + 1 : w.j0;
    w.fj = gj - w.j0;
    return w;
}

HD inline float sample(const Ctx& x, const float* f, const Wx& w) {
    const int s = x.wy * x.wx;
    const float* p0 = f + w.h0 * s;
    const float* p1 = f + w.h1 * s;
    const float a0 = (1 - w.fj) * p0[w.i0 * x.wx + w.j0] + w.fj * p0[w.i0 * x.wx + w.j1];
    const float b0 = (1 - w.fj) * p0[w.i1 * x.wx + w.j0] + w.fj * p0[w.i1 * x.wx + w.j1];
    const float a1 = (1 - w.fj) * p1[w.i0 * x.wx + w.j0] + w.fj * p1[w.i0 * x.wx + w.j1];
    const float b1 = (1 - w.fj) * p1[w.i1 * x.wx + w.j0] + w.fj * p1[w.i1 * x.wx + w.j1];
    return (1 - w.fh) * ((1 - w.fi) * a0 + w.fi * b0) + w.fh * ((1 - w.fi) * a1 + w.fi * b1);
}

HD inline void member_wind(const Ctx& x, const Params& p, const Wx& w, float& u, float& v) {
    const float u0 = sample(x, x.u, w) * p.wind, v0 = sample(x, x.v, w) * p.wind;
    const float cs = cosf(p.turn), sn = sinf(p.turn);
    u = cs * u0 - sn * v0;
    v = sn * u0 + cs * v0;
}

__device__ inline void cell_of(const Ctx& x, int tile, int q, int& m, int& i, int& j) {
    m = tile / x.ntile;
    const int t = tile % x.ntile;
    i = (t / x.tnx) * TILE + q / TILE;
    j = (t % x.tnx) * TILE + q % TILE;
}

// What a cell's head needs besides the wind.
struct Cell {
    float r0, r0m;  // spread with no wind or slope, feet per minute and metres per second
    float iq0;      // the surface fire's heat per area, kJ per square metre
    float m1, waf, sx, sy, cbd, cbh;
};

// The head in a wind: its rate after crown fire and the cap, metres per second; the push of wind and slope as a vector; the open
// 10 m wind that would give that push, km/h, which sets the ellipse's shape; and the share of the canopy that burns, 0 if none.
struct Head {
    float rh, vx, vy, vmag, kmh, crown;
};

__device__ inline Head head_at(const Fuel& f, const Params& p, const Cell& k, float u, float v) {
    Head h;
    const float speed = sqrtf(u * u + v * v);
    // Midflame wind, feet per minute, from the 10 m wind through the 20 ft wind (Lawson and Armitage 2008).
    const float um = speed / 1.15f * k.waf * 196.85f;
    float part = 0;
    if (k.r0 > 1e-6f) {
        float wr = um > 0 ? k.r0m * f.kw * powf(um, f.bw) : 0.0f;
        if (p.wind_p != 0.0f && um > 0) wr *= powf(speed / 10.0f, p.wind_p);
        if (p.ulim > 0) wr = fminf(wr, p.ulim * um * 0.00508f * p.rate);  // r0m carries rate, so the cap does too
        const float wl = p.rate * f.lin * 10.0f * powf(speed / 10.0f, p.lin_p) * expf(-p.lin_q * (k.m1 * 100.0f - 6.0f));
        part = p.law >= 1.0f ? wr : (p.law <= 0.0f ? wl : powf(wr, p.law) * powf(wl, 1.0f - p.law));
        // Rothermel's wind power is at least 1.13 for these fuels and 1 at the cap, and the wind law's lin_p at least 0.6, so the
        // head never slows as the wind rises while c_wind stays above -0.6.
        if (p.c_wind != 0.0f && speed > 0) part *= powf(speed / 10.0f, p.c_wind);
    }
    const float tan2 = k.sx * k.sx + k.sy * k.sy;
    const float tanv = sqrtf(tan2);
    const float phis = f.ks * tan2;
    const float sl = k.r0m * phis;
    const float wx_ = speed > 1e-3f ? u / speed : 0.0f, wy_ = speed > 1e-3f ? v / speed : 0.0f;
    const float sx_ = tanv > 1e-5f ? k.sx / tanv : 0.0f, sy_ = tanv > 1e-5f ? k.sy / tanv : 0.0f;
    h.vx = part * wx_ + sl * sx_;
    h.vy = part * wy_ + sl * sy_;
    h.vmag = sqrtf(h.vx * h.vx + h.vy * h.vy);
    float rh = k.r0m + h.vmag;

    // The open 10 m wind that would give this effect, in km/h, for the ellipse's shape: the wind itself, plus the slope's equal.
    const float us = phis > 0 ? powf(phis / f.kw, 1.0f / f.bw) / fmaxf(k.waf, 0.2f) * 1.15f * 0.00508f * 3.6f : 0.0f;
    const float kw_ = speed * 3.6f;
    const float kx = kw_ * wx_ + us * sx_, ky = kw_ * wy_ + us * sy_;
    h.kmh = sqrtf(kx * kx + ky * ky);

    h.crown = 0;
    if (p.crown_ros > 0 && k.cbd > 0) {
        const float cbh = fmaxf(k.cbh, 0.1f);
        const float i0 = powf(0.01f * cbh * (460.0f + 25.9f * p.foliar), 1.5f) * p.crown_init;
        if (k.iq0 * rh >= i0) {
            const float wind_kmh = speed * 3.6f;
            const float active = p.crown_ros * 11.02f * powf(wind_kmh, 0.90f) * powf(k.cbd, 0.19f) * expf(-0.17f * k.m1 * 100.0f) / 60.0f;
            const float cac = active / (3.0f / k.cbd / 60.0f);
            const float rc = cac >= 1.0f ? active : active * expf(-cac);
            if (rc > rh) rh = rc;
            h.crown = cac >= 1.0f ? 1.0f : 0.5f;
        }
    }
    h.rh = fminf(rh, MAX_RATE);
    return h;
}

// The ellipse's length to breadth at this open wind plus the slope's equal, km/h. With shape on, shrub, timber and crown cells
// take FBP's curve, which levels off at 9.7 (Forestry Canada Fire Danger Group 1992, Eq. 79), and grass takes McArthur's
// (Cheney 1981), as corrected in Wotton, Alexander and Taylor (2009, Eq. 80a). Alexander's (1985) power law climbs as the wind to
// the power 2.15 until its cap, faster than most heads grow, so a flank slows as the wind rises.
__device__ inline float length_to_breadth(const Fuel& f, const Params& p, float kmh) {
    if (p.shape < 0.5f) return fminf(1.0f + p.lb * 0.0012f * powf(kmh, 2.154f), p.lb_max);
    const bool grass = f.code > 100.5f && f.code < 109.5f;  // Scott and Burgan's GR1 to GR9
    const float rise = grass ? (kmh >= 1.0f ? 1.1f * powf(kmh, 0.464f) - 1.0f : 0.0f) : 8.729f * powf(1.0f - expf(-0.030f * kmh), 2.155f);
    return fminf(1.0f + p.lb * rise, p.lb_max);
}

// The ellipse from its head rate and length to breadth: its half-length a, half-breadth b and centre's offset c from the cell.
// Backing runs at the ellipse's own rate, or, with back on, at the cell's no-wind rate, as backing fires do in every study of them.
__device__ inline void ellipse(const Params& p, float rh, float lb, float r0m, float& a, float& b, float& c) {
    float rb;
    if (p.back >= 0.5f) {
        rb = fminf(r0m, rh);
    } else {
        const float e = sqrtf(fmaxf(1.0f - 1.0f / (lb * lb), 0.0f));
        rb = rh * (1.0f - e) / (1.0f + e);
    }
    a = 0.5f * (rh + rb);
    b = a / lb;
    c = 0.5f * (rh - rb);
}

// With flank on, a flank is checked against the same cell on flat ground in weaker winds from the same direction: the wind times
// 0.9, 0.81 and so on for this many rungs, and then none. It takes the fastest. Real flanks on flat ground hold their pace or quicken
// as the wind rises, so more wind should never mean a slower flank, whatever the head and shape laws do between
// them. The ladder leaves the slope out: in a weak wind the slope runs the head upslope, and nothing measured says that flank should
// carry over to a head the wind sends another way. On Eaton it did, and grew the fire by 73 %.
#define FLANK_RUNGS 20
#define FLANK_STEP 0.9f

// Each cell's Huygens ellipse for the coming few minutes.
__global__ void k_physics(const Ctx x, float t) {
    int m, i, j;
    const int tile = x.physlist[blockIdx.x];
    cell_of(x, tile, threadIdx.x, m, i, j);
    if (i >= x.ny || j >= x.nx) return;
    const int cs = i * x.nx + j, cm = m * x.ncell + cs;
    const int fi = x.fuel[cs];
    if (!fi || x.held[tile]) {
        x.a[cm] = x.b[cm] = x.c[cm] = 0;
        return;
    }
    const Fuel& f = x.table[m * x.nfuel + fi];
    const Params& p = x.params[m];

    const Wx w = wx_at(x, i, j, t);
    float u, v;
    member_wind(x, p, w, u, v);
    float m1 = sample(x, x.m1, w) * p.moist, m10 = sample(x, x.m10, w) * p.moist;
    const float m100 = sample(x, x.m100, w) * p.moist;
    // Below 1, the fuel's moisture swings less than the air says, so a dry afternoon dries it less and a damp night wets it less. Any
    // power above 0 keeps wetter fuel slower, since the moisture's order is kept.
    if (p.m_pow != 1.0f) {
        m1 = 0.06f * powf(fmaxf(m1, 1e-4f) / 0.06f, p.m_pow);
        m10 = 0.0768f * powf(fmaxf(m10, 1e-4f) / 0.0768f, p.m_pow);
    }
    float r0, ir;
    rothermel(f, m1, m10, m100, r0, ir);
    r0 *= f.adj * p.rate;

    Cell k;
    k.r0 = r0;
    k.r0m = r0 * 0.00508f;  // metres per second, as is all that follows
    k.iq0 = ir * f.tr * 11.3565f;  // kJ per square metre, so intensity in kW/m is iq x rate in m/s
    k.m1 = m1;
    k.waf = x.waf[cs];
    k.sx = x.sx[cs];
    k.sy = x.sy[cs];
    k.cbd = x.cbd[cs];
    k.cbh = x.cbh[cs];
    const Head h = head_at(f, p, k, u, v);
    float a, b, c;
    ellipse(p, h.rh, length_to_breadth(f, p, h.kmh), k.r0m, a, b, c);
    if (p.flank >= 0.5f) {
        Cell level = k;
        level.sx = level.sy = 0.0f;
        float most = b, s = 1.0f;
        for (int n = 0; n <= FLANK_RUNGS; n++) {
            s = n < FLANK_RUNGS ? s * FLANK_STEP : 0.0f;
            const Head g = head_at(f, p, level, u * s, v * s);
            float ga, gb, gc;
            ellipse(p, g.rh, length_to_breadth(f, p, g.kmh), k.r0m, ga, gb, gc);
            most = fmaxf(most, gb);
        }
        b = fminf(fmaxf(most, k.r0m), a);  // never below the no-wind rate, and never wider than long
    }
    x.a[cm] = a;
    x.b[cm] = b;
    x.c[cm] = c;
    if (h.vmag > 1e-7f) {
        x.hx[cm] = h.vx / h.vmag;
        x.hy[cm] = h.vy / h.vmag;
    } else {
        x.hx[cm] = 1;
        x.hy[cm] = 0;
    }
    x.iq[cm] = k.iq0 + (h.crown > 0 ? k.cbd * fmaxf(x.ch[cs] - x.cbh[cs], 0.0f) * 18000.0f * h.crown : 0.0f);
    const unsigned mm = (unsigned)(h.rh * 1000.0f);
    if (mm > *x.rmax) atomicMax(x.rmax, mm);
}

// The value at a face, from its upwind cell, downwind cell and the cell upwind of that, with the superbee limiter.
__device__ inline float face(float up, float down, float far) {
    const float d = down - up;
    if (fabsf(d) < 1e-5f) return up;
    const float r = (up - far) / d;
    const float psi = fmaxf(0.0f, fmaxf(fminf(2.0f * r, 1.0f), fminf(r, 2.0f)));
    return up + 0.5f * psi * d;
}

__device__ inline float upwind(float v, float m2, float m1, float p0, float p1, float p2) {
    return v > 0 ? face(p0, p1, m1) - face(m1, p0, m2) : face(p1, p0, p2) - face(p0, m1, p1);
}

// One Runge-Kutta stage: dst = alpha base + beta (src + dt L(src)). The last stage records arrivals and takes ember ignitions.
__global__ void k_advect(const Ctx x, const float* src, const float* base, float* dst, float alpha, float beta, float t, float dt, int last) {
    int m, i, j;
    const int tile = x.list[blockIdx.x];
    cell_of(x, tile, threadIdx.x, m, i, j);
    if (i >= x.ny || j >= x.nx) return;
    const int top = m * x.ncell;
    const int c = top + i * x.nx + j;
    const float p0 = src[c];
    float next = p0;
    float rate = 0;
    const float a = x.a[c];
    if (a > 0) {
        const int im1 = i > 0 ? i - 1 : i, im2 = i > 1 ? i - 2 : im1, ip1 = i + 1 < x.ny ? i + 1 : i, ip2 = i + 2 < x.ny ? i + 2 : ip1;
        const int jm1 = j > 0 ? j - 1 : j, jm2 = j > 1 ? j - 2 : jm1, jp1 = j + 1 < x.nx ? j + 1 : j, jp2 = j + 2 < x.nx ? j + 2 : jp1;
        const float e1 = src[top + i * x.nx + jp1], e2 = src[top + i * x.nx + jp2];
        const float w1 = src[top + i * x.nx + jm1], w2 = src[top + i * x.nx + jm2];
        const float n1 = src[top + im1 * x.nx + j], n2 = src[top + im2 * x.nx + j];
        const float s1 = src[top + ip1 * x.nx + j], s2 = src[top + ip2 * x.nx + j];
        // The normal, into the unburned side: central differences, or one-sided where the cell sits in a valley between fronts.
        float gx = 0.5f * (e1 - w1), gy = 0.5f * (n1 - s1);
        const float dw = p0 - w1, de = e1 - p0, ds = p0 - s1, dn = n1 - p0;
        const float big = fmaxf(fmaxf(fabsf(dw), fabsf(de)), fmaxf(fabsf(ds), fabsf(dn)));
        if (gx * gx + gy * gy < 0.0625f * big * big) {
            gx = fmaxf(dw, 0.0f) > fmaxf(-de, 0.0f) ? fmaxf(dw, 0.0f) : fminf(de, 0.0f);
            gy = fmaxf(ds, 0.0f) > fmaxf(-dn, 0.0f) ? fmaxf(ds, 0.0f) : fminf(dn, 0.0f);
        }
        const float g = sqrtf(gx * gx + gy * gy);
        if (g > 1e-5f) {
            const float nx = gx / g, ny = gy / g;
            const float hx = x.hx[c], hy = x.hy[c], b = x.b[c], ce = x.c[c];
            const float nh = nx * hx + ny * hy, nt = -nx * hy + ny * hx;
            const float s = sqrtf(a * a * nh * nh + b * b * nt * nt);
            const float vh = ce + (s > 1e-7f ? a * a * nh / s : 0.0f), vt = s > 1e-7f ? b * b * nt / s : 0.0f;
            const float vx = vh * hx - vt * hy, vy = vh * hy + vt * hx;
            const float dcol = upwind(vx, w2, w1, p0, e1, e2);
            const float vrow = -vy;
            const float drow = upwind(vrow, n2, n1, p0, s1, s2);
            rate = ce * nh + s;
            next = p0 - dt * (vx * dcol + vrow * drow) / x.cell;
        }
    }
    if (!last) {
        dst[c] = fmaxf(next, -x.band);
        return;
    }
    const float old = base[c];
    float out = alpha * old + beta * next;
    out = clampf(fminf(out, old), -x.band, x.band);
    if (old > 0) {
        const int sp = x.spot[c];
        if (sp != NEVER && (float)sp <= t + dt && out > 0) {
            out = -0.25f * x.cell;
            x.T[c] = fmaxf((float)sp, t);
            x.ib[c] = 0;
            x.held[tile] = 0;  // an ember has crossed the line
            atomicAdd(x.burned, 1);
        } else if (out <= 0) {
            x.T[c] = t + dt * old / (old - out);
            x.ib[c] = x.iq[c] * rate;
            atomicMax(&x.tile_q[tile], (unsigned)x.ib[c]);
            atomicAdd(x.burned, 1);
        }
    }
    dst[c] = out;
}

__global__ void k_copy(const Ctx x) {
    int m, i, j;
    cell_of(x, x.list[blockIdx.x], threadIdx.x, m, i, j);
    if (i >= x.ny || j >= x.nx) return;
    const int c = m * x.ncell + i * x.nx + j;
    x.phi2[c] = x.phi[c];
}

__global__ void k_scan(const Ctx x) {
    int m, i, j;
    const int tile = x.list[blockIdx.x];
    cell_of(x, tile, threadIdx.x, m, i, j);
    if (i >= x.ny || j >= x.nx || x.held[tile]) return;
    if (fabsf(x.phi[m * x.ncell + i * x.nx + j]) < x.band * 0.999f) x.keep[tile] = 1;
}

// The active tiles: those holding a front, their neighbours, and those an ember is about to light.
__global__ void k_list(const Ctx x, int until, int rid) {
    const int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= x.ntile * x.members) return;
    const int m = tile / x.ntile, t = tile % x.ntile;
    const int ty = t / x.tnx, tx = t % x.tnx;
    bool on = false;
    for (int dy = -1; dy <= 1 && !on; dy++)
        for (int dx = -1; dx <= 1 && !on; dx++) {
            const int a = ty + dy, b = tx + dx;
            if (a >= 0 && b >= 0 && a < x.tny && b < x.tnx && x.keep[m * x.ntile + a * x.tnx + b]) on = true;
        }
    if (x.wake[tile] <= until) on = true;
    if (!on) return;
    x.list[atomicAdd(&x.counts[0], 1)] = tile;
    if (x.stamp[tile] != rid) {
        x.stamp[tile] = rid;
        x.physlist[atomicAdd(&x.counts[1], 1)] = tile;
    }
}

__global__ void k_init(const Ctx x, int i0, int j0, float r0) {
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (long long)x.ncell * x.members) return;
    const int cs = (int)(k % x.ncell);
    const int i = cs / x.nx, j = cs % x.nx;
    const float d = x.cell * sqrtf((float)((i - i0) * (i - i0) + (j - j0) * (j - j0))) - r0;
    const float p = (x.fuel[cs] || (i == i0 && j == j0)) ? clampf(d, -x.band, x.band) : x.band;
    x.phi[k] = p;
    x.phi2[k] = p;
    x.T[k] = p < 0 ? 0.0f : INFINITY;
    x.ib[k] = 0;
    x.spot[k] = NEVER;
    x.landed[k] = 0;
    x.a[k] = x.b[k] = x.c[k] = 0;
}

__global__ void k_init_tiles(const Ctx x) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= x.ntile * x.members) return;
    x.wake[k] = NEVER;
    x.stamp[k] = -1;
    x.held[k] = 0;
    x.tile_q[k] = 0;
    if (x.nn > 0) x.thot[k] = -INFINITY;
}

__device__ inline uint32_t pcg(uint32_t v) {
    const uint32_t s = v * 747796405u + 2891336453u;
    const uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

__device__ inline float unit(uint32_t& h) {
    h = pcg(h);
    return (h >> 8) * (1.0f / 16777216.0f);
}

__device__ inline float normal(uint32_t& h) {
    const float a = fmaxf(unit(h), 1e-7f), b = unit(h);
    return sqrtf(-2.0f * logf(a)) * cosf(6.2831853f * b);
}

// Schroeder's (1969) chance that a firebrand lights fine fuel, as Rothermel (1983) gives it. Moisture in percent, air in Celsius.
HD inline float ignition_chance(float m, float t_c) {
    const float q = 144.512f - 0.266f * t_c - 0.00058f * t_c * t_c - t_c * m / 100.0f + 18.54f * (1.0f - expf(-0.151f * m)) + 6.4f * m;
    const float xv = (400.0f - q) / 10.0f;
    if (xv <= 0) return 0.0f;
    return clampf(0.000048f * powf(xv, 4.3f) / 50.0f, 0.0f, 1.0f);
}

// Each tile by a front gets its one chance of being held this refresh. Its flames are the fiercest to arrive beside it since the last.
__global__ void k_hold(const Ctx x, float t, int rid) {
    const int tile = x.physlist[blockIdx.x];
    const int m = tile / x.ntile, g = tile % x.ntile;
    const Params& p = x.params[m];
    if (p.hold_rate <= 0 || x.held[tile]) return;
    const float hours = t / 3600.0f;
    const float ramp = p.hold_ramp > 0 ? clampf((hours - p.hold_t0) / p.hold_ramp, 0.0f, 1.0f) : (hours >= p.hold_t0 ? 1.0f : 0.0f);
    if (ramp <= 0) return;
    const int ty = g / x.tnx, tx = g % x.tnx;
    unsigned q = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            const int a = ty + dy, b = tx + dx;
            if (a >= 0 && b >= 0 && a < x.tny && b < x.tnx) q = umax(q, x.tile_q[m * x.ntile + a * x.tnx + b]);
        }
    const float flame = 0.0775f * powf((float)q, 0.46f);  // Byram (1959), metres from kW/m
    const Wx w = wx_at(x, min(ty * TILE + TILE / 2, x.ny - 1), min(tx * TILE + TILE / 2, x.nx - 1), t);
    float u, v;
    member_wind(x, p, w, u, v);
    uint32_t luck = pcg((uint32_t)p.seed * 2654435761u);
    const float rate = p.hold_rate * ramp * expf(p.hold_sd * normal(luck) - flame / p.hold_l - (p.hold_d > 0 ? x.road[g] / p.hold_d : 0.0f) -
                                                 (p.hold_w > 0 ? sqrtf(u * u + v * v) / p.hold_w : 0.0f));
    uint32_t h = pcg((uint32_t)g * 40503u ^ (uint32_t)rid * 2654435761u ^ (uint32_t)p.seed);
    if (unit(h) < 1.0f - expf(-rate * REFRESH_S / 3600.0f)) x.held[tile] = 1;
}

// n embers from a fire at this cell at this time, of q MW/m.
__device__ inline void throw_embers(const Ctx& x, const Params& p, int m, int i, int j, float tc, float q, int n, uint32_t& h) {
    const Wx w = wx_at(x, i, j, tc);
    float u, v;
    member_wind(x, p, w, u, v);
    const float speed = fmaxf(sqrtf(u * u + v * v), 0.5f);
    const float ux = u / speed, uy = v / speed;
    const float lc = powf(q * 1e6f / (1.2f * 1005.0f * 300.0f * 3.132f), 2.0f / 3.0f);
    const float fr = speed / sqrtf(9.81f * lc);
    const float mu = fr <= 1 ? 1.47f * powf(q, 0.54f) * powf(speed, -0.55f) + 1.14f : 1.32f * powf(q, 0.26f) * powf(speed, 0.11f) - 0.02f;
    const float sg = fr <= 1 ? 0.86f * powf(q, -0.21f) * powf(speed, 0.44f) + 0.19f : 4.95f * powf(q, -0.01f) * powf(speed, -0.02f) - 3.48f;
    for (int k = 0; k < n; k++) {
        const float d = fminf(p.ember_dist * expf(mu + fmaxf(sg, 0.05f) * normal(h)), 10000.0f);
        const float side = p.ember_lat * d * normal(h);
        const int lj = j + (int)floorf((d * ux - side * uy) / x.cell + 0.5f);
        const int li = i - (int)floorf((d * uy + side * ux) / x.cell + 0.5f);
        if (li < 0 || lj < 0 || li >= x.ny || lj >= x.nx) continue;
        const int ls = li * x.nx + lj, lm = m * x.ncell + ls;
        if (x.nn > 0 && p.t_ember > 0 && x.ncount[ls] > 0) {
            const int node = x.nfirst[ls] + (int)(unit(h) * x.ncount[ls]);
            const Wx wb = wx_at(x, li, lj, tc);
            if (unit(h) < ignition_chance(sample(x, x.m1, wb) * p.moist * 100.0f, sample(x, x.t2, wb)) * p.t_ember)
                atomicMin(&x.bspot[m * x.nn + node], (int)(tc + d / speed + p.ember_delay));
        }
        if (!x.fuel[ls]) continue;
        atomicAdd(&x.landed[lm], 1);
        if (x.phi[lm] <= 0) continue;
        const Wx wl = wx_at(x, li, lj, tc);
        const float moist = sample(x, x.m1, wl) * p.moist * 100.0f;
        const float chance = ignition_chance(moist, sample(x, x.t2, wl)) * p.ember_pign;
        if (unit(h) >= chance) continue;
        const int when = (int)(tc + d / speed + p.ember_delay);
        atomicMin(&x.spot[lm], when);
        const int tile = m * x.ntile + (li / TILE) * x.tnx + lj / TILE;
        atomicMin(&x.wake[tile], when);
    }
}

// Embers from the cells that ignited in (t0, t1].
__global__ void k_ember(const Ctx x, float t0, float t1) {
    int m, i, j;
    cell_of(x, x.list[blockIdx.x], threadIdx.x, m, i, j);
    if (i >= x.ny || j >= x.nx) return;
    const int cm = m * x.ncell + i * x.nx + j;
    const float tc = x.T[cm];
    if (!(tc > t0 && tc <= t1)) return;
    const Params& p = x.params[m];
    const float q = x.ib[cm] / 1000.0f;  // MW/m
    if (p.ember_rate <= 0 || q < 0.1f) return;
    uint32_t h = pcg((uint32_t)cm ^ ((uint32_t)p.seed * 2654435761u));
    const int n = (int)fminf(p.ember_rate * q + unit(h), 8.0f);
    if (n <= 0) return;
    throw_embers(x, p, m, i, j, tc, q, n, h);
}

// The buildings with something to do this refresh: unburned, with a fire near them or an ember due.
__global__ void k_town_list(const Ctx x, float t, int rid) {
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (long long)x.nn * x.members) return;
    const int m = (int)(k / x.nn), b = (int)(k % x.nn);
    if (x.bT[k] < INFINITY) return;
    const Params& p = x.params[m];
    bool on = x.bspot[k] <= (int)t;
    const int cs = x.node_cell[b], ty = cs / x.nx / TILE, tx = (cs % x.nx) / TILE;
    on = on || x.stamp[m * x.ntile + ty * x.tnx + tx] == rid;
    for (int dy = -1; dy <= 1 && !on; dy++)
        for (int dx = -1; dx <= 1 && !on; dx++) {
            const int a = ty + dy, c = tx + dx;
            if (a >= 0 && c >= 0 && a < x.tny && c < x.tnx && t - x.thot[m * x.ntile + a * x.tnx + c] < p.t_burn * 3600.0f) on = true;
        }
    if (on) x.blist[atomicAdd(x.bcount, 1)] = (int)k;
}

// Each listed building's one chance of catching this refresh. A neighbour that caught in this same pass doesn't count yet, so the answer can't
// depend on the order of the threads.
__global__ void k_town(const Ctx x, float t, int rid, int count) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const int k = x.blist[n];
    const int m = k / x.nn, b = k % x.nn;
    const Params& p = x.params[m];
    if (x.bspot[k] <= (int)t) {
        x.bT[k] = t;
        return;
    }
    const int cs = x.node_cell[b], i = cs / x.nx, j = cs % x.nx, top = m * x.ncell;
    float flame = 0;
    if (p.t_flame > 0)
        for (int di = -FLAME_CELLS; di <= FLAME_CELLS; di++)
            for (int dj = -FLAME_CELLS; dj <= FLAME_CELLS; dj++) {
                const int a = i + di, c = j + dj;
                if (a < 0 || c < 0 || a >= x.ny || c >= x.nx) continue;
                const int cc = top + a * x.nx + c;
                const float tc = x.T[cc];
                if (tc <= t && tc > t - FLAME_S && x.ib[cc] > 0)
                    flame = fmaxf(flame, 0.0775f * powf(x.ib[cc], 0.46f) * expf(-x.cell * sqrtf((float)(di * di + dj * dj)) / p.t_range));
            }
    float near = 0;
    if (p.t_nbr > 0) {
        const Wx w = wx_at(x, i, j, t);
        float u, v;
        member_wind(x, p, w, u, v);
        const int top_b = m * x.nn;
        for (int e = 0; e < NBR; e++) {
            const int o = x.nbr[b * NBR + e];
            if (o < 0) break;
            const float to = x.bT[top_b + o];
            if (!(to < t && t - to < p.t_burn * 3600.0f)) continue;
            const float dx = x.nx_[b] - x.nx_[o], dy = x.ny_[b] - x.ny_[o];
            const float r = fmaxf(sqrtf(dx * dx + dy * dy), 1.0f);
            near += expf(-x.gap[b * NBR + e] / p.t_gap + p.t_wind * (dx * u + dy * v) / r / 10.0f);
        }
    }
    const float rate = p.t_flame * flame + p.t_nbr * near;
    if (rate <= 0) return;
    uint32_t h = pcg((uint32_t)b * 40503u ^ (uint32_t)rid * 2654435761u ^ (uint32_t)p.seed * 69069u);
    if (unit(h) < 1.0f - expf(-rate * REFRESH_S / 3600.0f)) x.bT[k] = t;
}

// What the buildings that caught just now do: mark their cell burned, tell their tile, light the fuel beside them, and throw embers.
__global__ void k_town_fire(const Ctx x, float t, int count) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    const int k = x.blist[n];
    if (x.bT[k] != t) return;
    const int m = k / x.nn, b = k % x.nn;
    const Params& p = x.params[m];
    const int cs = x.node_cell[b], i = cs / x.nx, j = cs % x.nx, top = m * x.ncell;
    x.thot[m * x.ntile + (i / TILE) * x.tnx + j / TILE] = t;
    if (!x.fuel[cs] && !(x.T[top + cs] <= t)) x.T[top + cs] = t;
    uint32_t h = pcg((uint32_t)b * 2654435761u ^ (uint32_t)p.seed);
    for (int di = -1; di <= 1; di++)
        for (int dj = -1; dj <= 1; dj++) {
            const int a = i + di, c = j + dj;
            if (a < 0 || c < 0 || a >= x.ny || c >= x.nx || !x.fuel[a * x.nx + c]) continue;
            const int cc = top + a * x.nx + c;
            if (unit(h) < p.t_yard && x.phi[cc] > 0) {
                const int when = (int)(t + p.ember_delay);
                atomicMin(&x.spot[cc], when);
                atomicMin(&x.wake[m * x.ntile + (a / TILE) * x.tnx + c / TILE], when);
            }
        }
    const int thrown = (int)fminf(p.t_embers + unit(h), 8.0f);
    if (thrown > 0) throw_embers(x, p, m, i, j, t, p.t_q, thrown, h);
}

__global__ void k_town_init(const Ctx x) {
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (long long)x.nn * x.members) return;
    x.bT[k] = INFINITY;
    x.bspot[k] = NEVER;
}

// A fire's inputs, on the GPU for as many runs as it takes.
struct Fire {
    Ctx x;
};

template <class T>
static int upload(T** dst, const T* src, size_t n) {
    CHECK(cudaMalloc(dst, n * sizeof(T)));
    CHECK(cudaMemcpy(*dst, src, n * sizeof(T), cudaMemcpyHostToDevice));
    return 0;
}

extern "C" {

int fc_fuel_floats() { return sizeof(Fuel) / sizeof(float); }
int fc_param_floats() { return sizeof(Params) / sizeof(float); }

// For the tests: the core's own Rothermel and ignition chance, on the host.
void fc_rothermel(const float* row, float m1, float m10, float m100, float* r0, float* ir) {
    rothermel(*(const Fuel*)row, m1, m10, m100, *r0, *ir);
}
float fc_ignition_chance(float m, float t_c) { return ignition_chance(m, t_c); }

void* fc_load(int ny, int nx, float cell, float wcell, const uint8_t* fuel, const float* sx, const float* sy, const float* waf, const float* cbh,
              const float* cbd, const float* ch, int wh, int wy, int wx, const float* u, const float* v, const float* m1, const float* m10,
              const float* m100, const float* t2, const float* road) {
    Fire* f = new Fire();
    Ctx& x = f->x;
    memset(&x, 0, sizeof(Ctx));
    x.ny = ny;
    x.nx = nx;
    x.cell = cell;
    x.wr = wcell / cell;
    x.band = BAND_CELLS * cell;
    x.tny = (ny + TILE - 1) / TILE;
    x.tnx = (nx + TILE - 1) / TILE;
    x.ncell = ny * nx;
    x.ntile = x.tny * x.tnx;
    x.wh = wh;
    x.wy = wy;
    x.wx = wx;
    const size_t n = x.ncell, nw = (size_t)wh * wy * wx;
    float *dsx, *dsy, *dwaf, *dcbh, *dcbd, *dch, *du, *dv, *dm1, *dm10, *dm100, *dt2, *droad;
    uint8_t* df;
    // A tile is as near a road as its nearest cell.
    float* near = (float*)malloc(x.ntile * sizeof(float));
    for (int t = 0; t < x.ntile; t++) near[t] = FLT_MAX;
    for (int i = 0; i < ny; i++)
        for (int j = 0; j < nx; j++) {
            float& d = near[(i / TILE) * x.tnx + j / TILE];
            d = fminf(d, road[i * nx + j]);
        }
    const int bad = upload(&df, fuel, n) || upload(&dsx, sx, n) || upload(&dsy, sy, n) || upload(&dwaf, waf, n) || upload(&dcbh, cbh, n) || upload(&dcbd, cbd, n) ||
                    upload(&dch, ch, n) || upload(&du, u, nw) || upload(&dv, v, nw) || upload(&dm1, m1, nw) || upload(&dm10, m10, nw) || upload(&dm100, m100, nw) ||
                    upload(&dt2, t2, nw) || upload(&droad, near, (size_t)x.ntile);
    free(near);
    if (bad) {
        delete f;
        return nullptr;
    }
    x.fuel = df;
    x.sx = dsx;
    x.sy = dsy;
    x.waf = dwaf;
    x.cbh = dcbh;
    x.cbd = dcbd;
    x.ch = dch;
    x.u = du;
    x.v = dv;
    x.m1 = dm1;
    x.m10 = dm10;
    x.m100 = dm100;
    x.t2 = dt2;
    x.road = droad;
    return f;
}

// A fire's building graph, its nodes sorted by cell: each node's cell, NBR neighbours and gaps per node (-1 after the last), and place in metres, x east and y north.
int fc_load_town(void* h, int nn, const int* ncell, const int* nbr, const float* gap, const float* nx, const float* ny) {
    Ctx& x = ((Fire*)h)->x;
    int* first = (int*)malloc(x.ncell * sizeof(int));
    int* count = (int*)calloc(x.ncell, sizeof(int));
    for (int b = nn - 1; b >= 0; b--) {
        first[ncell[b]] = b;
        count[ncell[b]]++;
    }
    int *dcell, *dnbr, *dfirst, *dcount;
    float *dgap, *dnx, *dny;
    const int bad = upload(&dcell, ncell, (size_t)nn) || upload(&dnbr, nbr, (size_t)nn * NBR) || upload(&dgap, gap, (size_t)nn * NBR) || upload(&dnx, nx, (size_t)nn) ||
                    upload(&dny, ny, (size_t)nn) || upload(&dfirst, first, (size_t)x.ncell) || upload(&dcount, count, (size_t)x.ncell);
    free(first);
    free(count);
    if (bad) return 1;
    x.nn = nn;
    x.node_cell = dcell;
    x.nbr = dnbr;
    x.gap = dgap;
    x.nx_ = dnx;
    x.ny_ = dny;
    x.nfirst = dfirst;
    x.ncount = dcount;
    return 0;
}

void fc_free(void* h) {
    Fire* f = (Fire*)h;
    const void* ps[] = {f->x.fuel, f->x.sx, f->x.sy, f->x.waf, f->x.cbh, f->x.cbd, f->x.ch, f->x.u, f->x.v, f->x.m1, f->x.m10, f->x.m100, f->x.t2, f->x.road};
    for (const void* p : ps) cudaFree((void*)p);
    if (f->x.nn > 0) {
        const void* qs[] = {f->x.node_cell, f->x.nbr, f->x.gap, f->x.nx_, f->x.ny_, f->x.nfirst, f->x.ncount};
        for (const void* p : qs) cudaFree((void*)p);
    }
    delete f;
}

// Run `members` settings from the same start. Arrival seconds go to T_out (members x ny x nx), and buildings' to Tb_out (members x nodes). ib_out, landed_out and Tb_out may be null.
// A run that has burned max_cells per member on average stops there, for fitting: it can't score well, and it's the slowest kind.
// stats: steps, cycles, mean active tiles, seconds simulated, wall seconds.
int fc_run(void* h, int members, const float* table, int nfuel, const float* params, int i0, int j0, float offset_s, float tstop_s, long long max_cells, float* T_out,
           float* ib_out, int* landed_out, float* Tb_out, float* stats) {
    const auto wall0 = std::chrono::steady_clock::now();
    Ctx x = ((Fire*)h)->x;
    x.members = members;
    x.nfuel = nfuel;
    x.offset = offset_s;
    const size_t n = (size_t)x.ncell * members, nt = (size_t)x.ntile * members;
    Fuel* dtable;
    Params* dparams;
    CHECK(cudaMalloc(&dtable, sizeof(Fuel) * nfuel * members));
    CHECK(cudaMemcpy(dtable, table, sizeof(Fuel) * nfuel * members, cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&dparams, sizeof(Params) * members));
    CHECK(cudaMemcpy(dparams, params, sizeof(Params) * members, cudaMemcpyHostToDevice));
    x.table = dtable;
    x.params = dparams;
    float** floats[] = {&x.phi, &x.phi2, &x.T, &x.a, &x.b, &x.c, &x.hx, &x.hy, &x.iq, &x.ib};
    for (float** p : floats) CHECK(cudaMalloc(p, n * sizeof(float)));
    CHECK(cudaMalloc(&x.spot, n * sizeof(int)));
    CHECK(cudaMalloc(&x.landed, n * sizeof(int)));
    CHECK(cudaMalloc(&x.keep, nt));
    CHECK(cudaMalloc(&x.held, nt));
    CHECK(cudaMalloc(&x.tile_q, nt * sizeof(unsigned)));
    CHECK(cudaMalloc(&x.wake, nt * sizeof(int)));
    CHECK(cudaMalloc(&x.stamp, nt * sizeof(int)));
    CHECK(cudaMalloc(&x.list, nt * sizeof(int)));
    CHECK(cudaMalloc(&x.physlist, nt * sizeof(int)));
    CHECK(cudaMalloc(&x.counts, 2 * sizeof(int)));
    CHECK(cudaMalloc(&x.burned, sizeof(int)));
    CHECK(cudaMalloc(&x.rmax, sizeof(unsigned)));
    int* lastlist;  // the list is rebuilt in place from keep, so scans read a copy
    CHECK(cudaMalloc(&lastlist, nt * sizeof(int)));
    const size_t nb = (size_t)x.nn * members;
    if (x.nn > 0) {
        CHECK(cudaMalloc(&x.bT, nb * sizeof(float)));
        CHECK(cudaMalloc(&x.bspot, nb * sizeof(int)));
        CHECK(cudaMalloc(&x.blist, nb * sizeof(int)));
        CHECK(cudaMalloc(&x.bcount, sizeof(int)));
        CHECK(cudaMalloc(&x.thot, nt * sizeof(float)));
        k_town_init<<<(int)((nb + 255) / 256), 256>>>(x);
    }

    const int blocks_init = (int)((n + 255) / 256);
    k_init<<<blocks_init, 256>>>(x, i0, j0, x.cell);
    k_init_tiles<<<(int)((nt + 255) / 256), 256>>>(x);
    CHECK(cudaMemset(x.keep, 0, nt));
    {
        const int seed = (i0 / TILE) * x.tnx + j0 / TILE;
        const uint8_t one = 1;
        for (int m = 0; m < members; m++) CHECK(cudaMemcpy(x.keep + (size_t)m * x.ntile + seed, &one, 1, cudaMemcpyHostToDevice));
    }
    {
        const int none = 0;
        CHECK(cudaMemcpy(x.burned, &none, sizeof(int), cudaMemcpyHostToDevice));
    }
    unsigned rmax_mm = 0;
    CHECK(cudaMemcpy(x.rmax, &rmax_mm, sizeof(unsigned), cudaMemcpyHostToDevice));

    bool holding = false, town = false;
    for (int m = 0; m < members; m++) {
        const Params& p = ((const Params*)params)[m];
        holding = holding || p.hold_rate > 0;
        town = town || (x.nn > 0 && (p.t_flame > 0 || p.t_nbr > 0 || p.t_ember > 0));
    }
    int town_live = 0;

    float t = 0, next_refresh = 0, dt = 1;
    int rid = 0, active = 0, steps = 0, cycles = 0, scan_n = 0;
    double active_sum = 0;
    const int blocks_list = (int)((nt + 255) / 256);
    while (t < tstop_s) {
        const bool fresh = t >= next_refresh;
        if (fresh) {
            rid++;
            next_refresh = t + REFRESH_S;
            rmax_mm = 0;
            CHECK(cudaMemcpy(x.rmax, &rmax_mm, sizeof(unsigned), cudaMemcpyHostToDevice));
        }
        // Rebuild the list: which tiles still hold a front, and which tiles those touch.
        if (cycles > 0) {
            CHECK(cudaMemset(x.keep, 0, nt));
            Ctx y = x;
            y.list = lastlist;
            k_scan<<<scan_n, TILE * TILE>>>(y);
        }
        const int counts0[2] = {0, 0};
        CHECK(cudaMemcpy(x.counts, counts0, sizeof(counts0), cudaMemcpyHostToDevice));
        k_list<<<blocks_list, 256>>>(x, (int)(t + CYCLE * dt) + 1, rid);
        int counts[2];
        CHECK(cudaMemcpy(counts, x.counts, sizeof(counts), cudaMemcpyDeviceToHost));
        active = counts[0];
        if (town && fresh) {
            const int none = 0;
            CHECK(cudaMemcpy(x.bcount, &none, sizeof(int), cudaMemcpyHostToDevice));
            k_town_list<<<(int)((nb + 255) / 256), 256>>>(x, t, rid);
            CHECK(cudaMemcpy(&town_live, x.bcount, sizeof(int), cudaMemcpyDeviceToHost));
            if (town_live > 0) {
                k_town<<<(town_live + 255) / 256, 256>>>(x, t, rid, town_live);
                k_town_fire<<<(town_live + 255) / 256, 256>>>(x, t, town_live);
            }
        }
        if (active == 0) {
            if (town_live == 0) break;
            t = fminf(next_refresh, tstop_s);  // only buildings are burning, so nothing moves until their next refresh
            continue;
        }
        scan_n = active;
        CHECK(cudaMemcpy(lastlist, x.list, active * sizeof(int), cudaMemcpyDeviceToDevice));
        k_copy<<<active, TILE * TILE>>>(x);
        if (holding && fresh) {
            if (counts[1] > 0) k_hold<<<counts[1], 1>>>(x, t, rid);
            CHECK(cudaMemset(x.tile_q, 0, nt * sizeof(unsigned)));
        }
        if (counts[1] > 0) k_physics<<<counts[1], TILE * TILE>>>(x, t);
        CHECK(cudaMemcpy(&rmax_mm, x.rmax, sizeof(unsigned), cudaMemcpyDeviceToHost));
        const float fastest = fmaxf(rmax_mm / 1000.0f, 0.01f);
        dt = fminf(CFL * x.cell / (1.4143f * fastest), MAX_DT_S);

        const float t_cycle0 = t;
        for (int s = 0; s < CYCLE && t < tstop_s; s++) {
            const float step = fminf(dt, tstop_s - t);
            k_advect<<<active, TILE * TILE>>>(x, x.phi, nullptr, x.phi2, 0.0f, 1.0f, t, step, 0);
            k_advect<<<active, TILE * TILE>>>(x, x.phi2, x.phi, x.phi, 0.5f, 0.5f, t, step, 1);
            t += step;
            steps++;
        }
        k_ember<<<active, TILE * TILE>>>(x, t_cycle0, t);
        active_sum += active;
        cycles++;
        if (max_cells > 0) {
            int burned;
            CHECK(cudaMemcpy(&burned, x.burned, sizeof(int), cudaMemcpyDeviceToHost));
            if (burned > max_cells * members) break;
        }
    }
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(T_out, x.T, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (ib_out) CHECK(cudaMemcpy(ib_out, x.ib, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (landed_out) CHECK(cudaMemcpy(landed_out, x.landed, n * sizeof(int), cudaMemcpyDeviceToHost));
    if (x.nn > 0) {
        if (Tb_out) CHECK(cudaMemcpy(Tb_out, x.bT, nb * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(x.bT);
        cudaFree(x.bspot);
        cudaFree(x.blist);
        cudaFree(x.bcount);
        cudaFree(x.thot);
    }

    for (float** p : floats) cudaFree(*p);
    cudaFree(x.spot);
    cudaFree(x.landed);
    cudaFree(x.keep);
    cudaFree(x.held);
    cudaFree(x.tile_q);
    cudaFree(x.wake);
    cudaFree(x.stamp);
    cudaFree(x.list);
    cudaFree(x.physlist);
    cudaFree(x.counts);
    cudaFree(x.burned);
    cudaFree(x.rmax);
    cudaFree(lastlist);
    cudaFree(dtable);
    cudaFree(dparams);
    stats[0] = steps;
    stats[1] = cycles;
    stats[2] = cycles ? (float)(active_sum / cycles) : 0;
    stats[3] = t;
    stats[4] = std::chrono::duration<float>(std::chrono::steady_clock::now() - wall0).count();
    return 0;
}

}  // extern "C"
