"""Surface fuels and Rothermel's spread model, from the published work.

The spread model is Rothermel (1972) with Albini's (1976) changes, as restated by Andrews (2018, RMRS-GTR-371). The fuel models
are Scott and Burgan's 40 (2005, RMRS-GTR-153), and Anderson's 13 (1982), kept to check the code against Anderson's published
table. Spread stops at the midflame wind, the cap Andrews, Cruz and Rothermel (2013) recommend in place of a limit on the wind
itself. Units inside are the papers': pounds, feet and minutes.

`rothermel` is the plain statement, used by the tests. `table` splits a fuel model into what doesn't change with dead moisture,
so the GPU (engine.cu) only has to do the part that does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TONS_ACRE = 2000 / 43560  # tons per acre to pounds per square foot
HEAT = 8000.0  # BTU per pound
PARTICLE_DENSITY = 32.0  # pounds per cubic foot
MINERAL_TOTAL = 0.0555
MINERAL_EFFECTIVE = 0.010
ETA_S = min(0.174 * MINERAL_EFFECTIVE ** -0.19, 1.0)
SAV_10H, SAV_100H = 109.0, 30.0
FT_MIN_TO_M_S = 0.3048 / 60
BTU_FT2_TO_KJ_M2 = 11.3565


@dataclass(frozen=True)
class FuelModel:
    code: int
    name: str
    h1: float  # loads in tons per acre
    h10: float
    h100: float
    herb: float
    woody: float
    sav1: float  # surface-area-to-volume ratios, per foot
    sav_herb: float
    sav_woody: float
    depth: float  # feet
    mx: float  # dead moisture of extinction, percent
    dynamic: bool = True  # herbaceous load cures into the dead class, in every model that has it (Scott and Burgan)
    heat: float = HEAT  # BTU per pound


def _sb(code, name, h1, h10, h100, herb, woody, sav1, sav_herb, sav_woody, depth, mx, heat=HEAT):
    return FuelModel(code, name, h1, h10, h100, herb, woody, sav1, sav_herb, sav_woody, depth, mx, heat=heat)


# Scott and Burgan (2005), table 7. A code with no live load carries 9999 where the paper does.
SCOTT_BURGAN = {m.code: m for m in (
    _sb(101, "GR1", 0.10, 0.00, 0.00, 0.30, 0.00, 2200, 2000, 9999, 0.4, 15),
    _sb(102, "GR2", 0.10, 0.00, 0.00, 1.00, 0.00, 2000, 1800, 9999, 1.0, 15),
    _sb(103, "GR3", 0.10, 0.40, 0.00, 1.50, 0.00, 1500, 1300, 9999, 2.0, 30),
    _sb(104, "GR4", 0.25, 0.00, 0.00, 1.90, 0.00, 2000, 1800, 9999, 2.0, 15),
    _sb(105, "GR5", 0.40, 0.00, 0.00, 2.50, 0.00, 1800, 1600, 9999, 1.5, 40),
    _sb(106, "GR6", 0.10, 0.00, 0.00, 3.40, 0.00, 2200, 2000, 9999, 1.5, 40, heat=9000.0),
    _sb(107, "GR7", 1.00, 0.00, 0.00, 5.40, 0.00, 2000, 1800, 9999, 3.0, 15),
    _sb(108, "GR8", 0.50, 1.00, 0.00, 7.30, 0.00, 1500, 1300, 9999, 4.0, 30),
    _sb(109, "GR9", 1.00, 1.00, 0.00, 9.00, 0.00, 1800, 1600, 9999, 5.0, 40),
    _sb(121, "GS1", 0.20, 0.00, 0.00, 0.50, 0.65, 2000, 1800, 1800, 0.9, 15),
    _sb(122, "GS2", 0.50, 0.50, 0.00, 0.60, 1.00, 2000, 1800, 1800, 1.5, 15),
    _sb(123, "GS3", 0.30, 0.25, 0.00, 1.45, 1.25, 1800, 1600, 1600, 1.8, 40),
    _sb(124, "GS4", 1.90, 0.30, 0.10, 3.40, 7.10, 1800, 1600, 1600, 2.1, 40),
    _sb(141, "SH1", 0.25, 0.25, 0.00, 0.15, 1.30, 2000, 1800, 1600, 1.0, 15),
    _sb(142, "SH2", 1.35, 2.40, 0.75, 0.00, 3.85, 2000, 9999, 1600, 1.0, 15),
    _sb(143, "SH3", 0.45, 3.00, 0.00, 0.00, 6.20, 1600, 9999, 1400, 2.4, 40),
    _sb(144, "SH4", 0.85, 1.15, 0.20, 0.00, 2.55, 2000, 1800, 1600, 3.0, 30),
    _sb(145, "SH5", 3.60, 2.10, 0.00, 0.00, 2.90, 750, 9999, 1600, 6.0, 15),
    _sb(146, "SH6", 2.90, 1.45, 0.00, 0.00, 1.40, 750, 9999, 1600, 2.0, 30),
    _sb(147, "SH7", 3.50, 5.30, 2.20, 0.00, 3.40, 750, 9999, 1600, 6.0, 15),
    _sb(148, "SH8", 2.05, 3.40, 0.85, 0.00, 4.35, 750, 9999, 1600, 3.0, 40),
    _sb(149, "SH9", 4.50, 2.45, 0.00, 1.55, 7.00, 750, 1800, 1500, 4.4, 40),
    _sb(161, "TU1", 0.20, 0.90, 1.50, 0.20, 0.90, 2000, 1800, 1600, 0.6, 20),
    _sb(162, "TU2", 0.95, 1.80, 1.25, 0.00, 0.20, 2000, 9999, 1600, 1.0, 30),
    _sb(163, "TU3", 1.10, 0.15, 0.25, 0.65, 1.10, 1800, 1600, 1400, 1.3, 30),
    _sb(164, "TU4", 4.50, 0.00, 0.00, 0.00, 2.00, 2300, 9999, 2000, 0.5, 12),
    _sb(165, "TU5", 4.00, 4.00, 3.00, 0.00, 3.00, 1500, 9999, 750, 1.0, 25),
    _sb(181, "TL1", 1.00, 2.20, 3.60, 0.00, 0.00, 2000, 9999, 9999, 0.2, 30),
    _sb(182, "TL2", 1.40, 2.30, 2.20, 0.00, 0.00, 2000, 9999, 9999, 0.2, 25),
    _sb(183, "TL3", 0.50, 2.20, 2.80, 0.00, 0.00, 2000, 9999, 9999, 0.3, 20),
    _sb(184, "TL4", 0.50, 1.50, 4.20, 0.00, 0.00, 2000, 9999, 9999, 0.4, 25),
    _sb(185, "TL5", 1.15, 2.50, 4.40, 0.00, 0.00, 2000, 9999, 1600, 0.6, 25),
    _sb(186, "TL6", 2.40, 1.20, 1.20, 0.00, 0.00, 2000, 9999, 9999, 0.3, 25),
    _sb(187, "TL7", 0.30, 1.40, 8.10, 0.00, 0.00, 2000, 9999, 9999, 0.4, 25),
    _sb(188, "TL8", 5.80, 1.40, 1.10, 0.00, 0.00, 1800, 9999, 9999, 0.3, 35),
    _sb(189, "TL9", 6.65, 3.30, 4.15, 0.00, 0.00, 1800, 9999, 1600, 0.6, 35),
    _sb(201, "SB1", 1.50, 3.00, 11.00, 0.00, 0.00, 2000, 9999, 9999, 1.0, 25),
    _sb(202, "SB2", 4.50, 4.25, 4.00, 0.00, 0.00, 2000, 9999, 9999, 1.0, 25),
    _sb(203, "SB3", 5.50, 2.75, 3.00, 0.00, 0.00, 2000, 9999, 9999, 1.2, 25),
    _sb(204, "SB4", 5.25, 3.50, 5.25, 0.00, 0.00, 2000, 9999, 9999, 2.7, 25),
)}


def _an(code, h1, h10, h100, woody, sav1, sav_woody, depth, mx):
    return FuelModel(code, f"FM{code}", h1, h10, h100, 0.0, woody, sav1, 9999, sav_woody, depth, mx, dynamic=False)


# Anderson (1982). Fuel model 2's live load is herbaceous in the paper; its live moisture in the table below is the same 100 %.
ANDERSON = {m.code: m for m in (
    _an(1, 0.74, 0.00, 0.00, 0.00, 3500, 9999, 1.0, 12),
    _an(2, 2.00, 1.00, 0.50, 0.50, 3000, 1500, 1.0, 15),
    _an(3, 3.00, 0.00, 0.00, 0.00, 1500, 9999, 2.5, 25),
    _an(4, 5.01, 4.01, 2.00, 5.01, 2000, 1500, 6.0, 20),
    _an(5, 1.00, 0.50, 0.00, 2.00, 2000, 1500, 2.0, 20),
    _an(6, 1.50, 2.50, 2.00, 0.00, 1750, 9999, 2.5, 25),
    _an(7, 1.13, 1.87, 1.50, 0.37, 1750, 1550, 2.5, 40),
    _an(8, 1.50, 1.00, 2.50, 0.00, 2000, 9999, 0.2, 30),
    _an(9, 2.92, 0.41, 0.15, 0.00, 2500, 9999, 0.2, 25),
    _an(10, 3.01, 2.00, 5.01, 2.00, 2000, 1500, 1.0, 25),
    _an(11, 1.50, 4.51, 5.51, 0.00, 1500, 9999, 1.0, 15),
    _an(12, 4.01, 14.03, 16.53, 0.00, 1500, 9999, 2.3, 20),
    _an(13, 7.01, 23.04, 28.05, 0.00, 1500, 9999, 3.0, 25),
)}

# Anderson's table: spread in chains per hour and flame length in feet, at 8 % dead moisture, 100 % live and a 5 mph midflame wind.
ANDERSON_TABLE = {1: (78, 4), 2: (35, 6), 3: (104, 12), 4: (75, 19), 5: (18, 4), 6: (32, 6), 7: (20, 5), 8: (1.6, 1), 9: (7.5, 2.6),
                  10: (7.9, 4.8), 11: (6.0, 3.5), 12: (13.0, 8.0), 13: (13.5, 10.5)}

GROUPS = ("GR", "GS", "SH", "TU", "TL", "SB", "ORCHARD")


def group_of(code: int) -> int:
    return GROUPS.index(SCOTT_BURGAN[code].name[:2])


def _size_weights(saves: list[float], f: list[float]) -> list[float]:
    """Albini's (1976) weights on net load: the area share of all the category's classes in the same size bin."""
    bins = [0 if s >= 1200 else 1 if s >= 192 else 2 if s >= 96 else 3 if s >= 48 else 4 if s >= 16 else 5 for s in saves]
    return [sum(fk for fk, bk in zip(f, bins) if bk == b) for b in bins]


def _classes(m: FuelModel, herb_moisture: float) -> tuple[list[float], list[float], list[float], list[float]]:
    """Loads (pounds per square foot) and surface-to-volume ratios of the dead classes (1 h, 10 h, 100 h, cured herbaceous)
    and live classes (herbaceous, woody). Herbaceous moisture is a fraction."""
    cured = min(max(round((1.2 - herb_moisture) / 0.9, 9), 0.0), 1.0) if m.dynamic and m.herb > 0 else 0.0
    wd = [m.h1 * TONS_ACRE, m.h10 * TONS_ACRE, m.h100 * TONS_ACRE, m.herb * cured * TONS_ACRE]
    wl = [m.herb * (1 - cured) * TONS_ACRE, m.woody * TONS_ACRE]
    return wd, [m.sav1, SAV_10H, SAV_100H, m.sav_herb], wl, [m.sav_herb, m.sav_woody]


def _damping(moisture: float, extinction: float) -> float:
    r = min(moisture / extinction, 1.0)
    return 1 - 2.59 * r + 5.11 * r ** 2 - 3.52 * r ** 3


@dataclass(frozen=True)
class Static:
    """A fuel model's constants for one live moisture."""

    fd: list[float]  # area share of each dead class within the dead
    wfd: list[float]  # weight of each dead class in the dead fine moisture
    ed: list[float]  # effective heating numbers
    fl: list[float]
    el: list[float]
    fid: float  # area share of dead and live
    fil: float
    wnd: float  # net loads, pounds per square foot
    wnl: float
    gh: float  # reaction velocity x heat x mineral damping
    xi: float  # propagating flux ratio
    rhob: float  # bulk density, pounds per cubic foot
    mxd: float  # dead moisture of extinction, fraction
    w: float  # dead to live fine load ratio, for live extinction
    kw: float  # wind factor is kw * (feet per minute) ** bw
    bw: float
    ks: float  # slope factor is ks * tan(slope) ** 2
    tr: float  # residence time, minutes
    sigma: float


def static(m: FuelModel, mh: float, mw: float) -> Static:
    """The constants of Rothermel's model for this fuel, at this live moisture (fractions)."""
    wd, sd, wl, sl = _classes(m, mh)
    ad = [s * w / PARTICLE_DENSITY for s, w in zip(sd, wd)]
    al = [s * w / PARTICLE_DENSITY for s, w in zip(sl, wl)]
    a_d, a_l = sum(ad), sum(al)
    fd = [a / a_d if a_d else 0.0 for a in ad]
    fl = [a / a_l if a_l else 0.0 for a in al]
    fid, fil = a_d / (a_d + a_l), a_l / (a_d + a_l)
    sigma_d = sum(f * s for f, s in zip(fd, sd))
    sigma_l = sum(f * s for f, s in zip(fl, sl))
    sigma = fid * sigma_d + fil * sigma_l

    gd, gl = _size_weights(sd, fd), _size_weights(sl, fl)
    wnd = sum(g * w * (1 - MINERAL_TOTAL) for g, w in zip(gd, wd))
    wnl = sum(g * w * (1 - MINERAL_TOTAL) for g, w in zip(gl, wl))

    rhob = (sum(wd) + sum(wl)) / m.depth
    beta = rhob / PARTICLE_DENSITY
    beta_op = 3.348 * sigma ** -0.8189
    ratio = beta / beta_op
    a = 133.0 * sigma ** -0.7913
    gmax = sigma ** 1.5 / (495.0 + 0.0594 * sigma ** 1.5)
    gamma = gmax * ratio ** a * math.exp(a * (1 - ratio))
    xi = math.exp((0.792 + 0.681 * sigma ** 0.5) * (beta + 0.1)) / (192.0 + 0.2595 * sigma)

    ed = [math.exp(-138.0 / s) for s in sd]
    el = [math.exp(-138.0 / s) for s in sl]
    fine_d = [w * math.exp(-138.0 / s) for w, s in zip(wd, sd)]
    fine_l = sum(w * math.exp(-500.0 / s) for w, s in zip(wl, sl))
    total = sum(fine_d)
    c = 7.47 * math.exp(-0.133 * sigma ** 0.55)
    b = 0.02526 * sigma ** 0.54
    e = 0.715 * math.exp(-3.59e-4 * sigma)
    return Static(fd=fd, wfd=[x / total for x in fine_d], ed=ed, fl=fl, el=el, fid=fid, fil=fil, wnd=wnd, wnl=wnl,
                  gh=gamma * m.heat * ETA_S, xi=xi, rhob=rhob, mxd=m.mx / 100, w=total / fine_l if fine_l else 0.0,
                  kw=c * ratio ** -e, bw=b, ks=5.275 * beta ** -0.3, tr=384.0 / sigma, sigma=sigma)


def no_wind(s: Static, m1: float, m10: float, m100: float, mh: float, mw: float) -> tuple[float, float]:
    """Spread with no wind or slope (feet per minute) and reaction intensity (BTU per square foot per minute). Moisture in fractions."""
    md = (m1, m10, m100, m1)
    dead = sum(f * m for f, m in zip(s.fd, md))
    fine = sum(f * m for f, m in zip(s.wfd, md))
    live = s.fl[0] * mh + s.fl[1] * mw
    mxl = max(s.mxd, 2.9 * s.w * (1 - fine / s.mxd) - 0.226)
    ir = s.gh * (s.wnd * _damping(dead, s.mxd) + s.wnl * _damping(live, mxl))
    qd = sum(f * e * (250.0 + 1116.0 * m) for f, e, m in zip(s.fd, s.ed, md))
    ql = sum(f * e * (250.0 + 1116.0 * m) for f, e, m in zip(s.fl, s.el, (mh, mw)))
    return ir * s.xi / (s.rhob * (s.fid * qd + s.fil * ql)), ir


def rothermel(m: FuelModel, m1: float, m10: float, m100: float, mh: float, mw: float, wind_mph: float = 0.0, tan_slope: float = 0.0,
              limit: bool = True) -> dict:
    """Head-fire behaviour with wind directly upslope. Moisture in percent."""
    a = [x / 100 for x in (m1, m10, m100, mh, mw)]
    s = static(m, a[3], a[4])
    r0, ir = no_wind(s, *a)
    u = wind_mph * 88.0
    r = r0 * (1 + s.kw * u ** s.bw * (u > 0) + s.ks * tan_slope ** 2)
    if limit:
        r = min(r, max(u, r0))
    i_b = ir * s.tr * r / 60  # BTU per foot per second
    return {"r0": r0, "ir": ir, "r": r, "chains_h": r * 60 / 66, "m_s": r * FT_MIN_TO_M_S, "i_btu": i_b, "flame_ft": 0.45 * i_b ** 0.46}


def waf_unsheltered(depth_ft: np.ndarray | float) -> np.ndarray | float:
    """20 ft wind to midflame, in the open: Albini and Baughman (1979), as Andrews (2012, RMRS-GTR-266) restates it."""
    return 1.83 / np.log((20 + 0.36 * depth_ft) / (0.13 * depth_ft))


def waf_sheltered(height_ft: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """20 ft wind to midflame, under a canopy of this height and crown fill (a fraction of the canopy layer's volume)."""
    return 0.555 / (np.sqrt(fill * height_ft) * np.log((20 + 0.36 * height_ft) / (0.13 * height_ft)))


# The order engine.cu reads a table row in.
FIELDS = 36


def row(m: FuelModel, group: int, adj: float, mh: float, mw: float, lin: float = 0.0) -> list[float]:
    """A fuel model's row in the GPU's table, at this live moisture (fractions), this factor on spread, and this share of the 10 m
    wind for the linear law."""
    s = static(m, mh, mw)
    out = [*s.fd, *s.wfd, *s.ed, *s.fl, *s.el, s.fid, s.fil, s.wnd, s.wnl, s.gh, s.xi, s.rhob, s.mxd, s.w, s.kw, s.bw, s.ks, s.tr, adj,
           mh, mw, s.sigma, float(group), float(m.code), lin]
    assert len(out) == FIELDS
    return out
