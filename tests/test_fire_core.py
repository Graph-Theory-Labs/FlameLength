"""The fire core's physics, against published values and exact shapes. The GPU tests skip on a machine without one.

    pytest tests/test_fire_core.py
"""

import ctypes
import math

import numpy as np
import pytest

from flamelength.fuels import ANDERSON, ANDERSON_TABLE, SCOTT_BURGAN, FuelModel, no_wind, rothermel, row, static, waf_sheltered, waf_unsheltered

gpu = pytest.mark.gpu  # conftest.py skips these on a machine without an NVIDIA card and nvcc


@pytest.mark.parametrize("code", sorted(ANDERSON))
def test_rothermel_against_andersons_table(code):
    """Anderson (1982): 8 % dead, 100 % live, 5 mph. Models 5 and 7 are the two that sit furthest off."""
    r = rothermel(ANDERSON[code], 8, 8, 8, 100, 100, wind_mph=5, limit=False)
    spread, flame = ANDERSON_TABLE[code]
    assert abs(r["chains_h"] / spread - 1) < (0.31 if code in (5, 7) else 0.11)
    assert abs(r["flame_ft"] / flame - 1) < 0.12


def test_fuel_tables_are_the_papers():
    assert len(SCOTT_BURGAN) == 40 and len(ANDERSON) == 13
    assert all(m.herb == 0 or m.dynamic for m in SCOTT_BURGAN.values())


def test_moisture_stops_spread_at_extinction():
    m = SCOTT_BURGAN[101]
    assert rothermel(m, 16, 16, 16, 30, 60)["r0"] < 1e-9
    assert rothermel(m, 14, 14, 14, 30, 60)["r0"] > 0


def test_herbaceous_load_cures_with_moisture():
    m = SCOTT_BURGAN[102]
    green, cured = static(m, 1.2, 0.6), static(m, 0.3, 0.6)
    assert green.fil > 0.5 and cured.fil == 0


def test_wind_adjustment_factors():
    assert float(waf_unsheltered(1.0)) == pytest.approx(1.83 / math.log(20.36 / 0.13))
    assert float(waf_sheltered(np.array(60.0), np.array(0.1))) < 0.2


@gpu
def test_gpu_rothermel_is_the_plain_statement():
    from flamelength.core import lib

    fn = lib().fc_rothermel
    for code in (101, 122, 145, 165, 188):
        m = SCOTT_BURGAN[code]
        tbl = np.array(row(m, 0, 1.0, 0.3, 0.6), np.float32)
        r0, ir = ctypes.c_float(), ctypes.c_float()
        fn(tbl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), *map(ctypes.c_float, (0.06, 0.07, 0.08)), ctypes.byref(r0), ctypes.byref(ir))
        want = no_wind(static(m, 0.3, 0.6), 0.06, 0.07, 0.08, 0.3, 0.6)
        assert r0.value == pytest.approx(want[0], rel=1e-4) and ir.value == pytest.approx(want[1], rel=1e-4)


@gpu
def test_schroeders_ignition_chance():
    from flamelength.core import lib

    fn = lib().fc_ignition_chance
    assert 0.2 < fn(10.0, 25.0) < 0.4  # Rothermel (1983): about 30 %
    assert 0.65 < fn(3.0, 30.0) < 1.0  # about 80 %
    assert fn(30.0, 20.0) < 0.05


def flat(ny=400, nx=400, code=102, wind=(0.0, 0.0), slope=(0.0, 0.0), moisture=0.06, hours=4, i0=None, j0=None, waf=0.4):
    """A uniform fire on flat ground, or a uniform slope, in steady wind."""
    from flamelength.core import FireArrays

    wy, wx = ny // 10 + 1, nx // 10 + 1
    w = (hours + 2, wy, wx)
    return FireArrays(codes=np.full((ny, nx), code, np.int32), sx=np.full((ny, nx), slope[0], np.float32), sy=np.full((ny, nx), slope[1], np.float32),
                      waf=np.full((ny, nx), waf, np.float32), cbh=np.zeros((ny, nx), np.float32), cbd=np.zeros((ny, nx), np.float32),
                      ch=np.zeros((ny, nx), np.float32), u=np.full(w, wind[0], np.float32), v=np.full(w, wind[1], np.float32), m1=np.full(w, moisture, np.float32),
                      m10=np.full(w, moisture, np.float32), m100=np.full(w, moisture, np.float32), t2=np.full(w, 25.0, np.float32),
                      i0=ny // 2 if i0 is None else i0, j0=nx // 2 if j0 is None else j0, offset_s=0.0)


def base_rate(code=102, moisture=0.06) -> tuple[float, object]:
    s = static(SCOTT_BURGAN[code], 0.3, 0.6)
    return no_wind(s, moisture, moisture, moisture, 0.3, 0.6)[0] * 0.00508, s


@gpu
def test_calm_flat_fire_is_a_circle_at_the_no_wind_rate():
    from flamelength.core import Loaded, full

    rate, _ = base_rate()
    with Loaded(flat()) as f:
        hours = 3.0
        T = f.run([full()], hours=hours)["T"][0]
    burned = T <= hours
    ii, jj = np.nonzero(burned)
    radius_area = math.sqrt(burned.sum() / math.pi) * 30
    want = 30 + rate * hours * 3600  # plus the start's radius of one cell
    assert radius_area == pytest.approx(want, rel=0.05)
    ew, ns = (jj.max() - jj.min() + 1) * 15, (ii.max() - ii.min() + 1) * 15
    diag = np.hypot(ii - 200, jj - 200).max() * 30
    assert ew == pytest.approx(ns, rel=0.03) and diag == pytest.approx(ew, rel=0.08)


@gpu
@pytest.mark.parametrize("bearing", [90.0, 60.0, 30.0])
def test_steady_wind_gives_the_ellipse(bearing):
    """Head, back and width against the exact Huygens shape, with the wind along and across the grid."""
    from flamelength.core import Loaded, full

    speed = 8.0
    r0, s = base_rate()
    u, v = speed * math.sin(math.radians(bearing)), speed * math.cos(math.radians(bearing))
    um = speed / 1.15 * 0.4 * 196.85
    rh = r0 * (1 + s.kw * um ** s.bw)
    kmh = speed * 3.6
    lb = min(1 + 0.0012 * kmh ** 2.154, 8.0)
    e = math.sqrt(1 - 1 / lb ** 2)
    rb = rh * (1 - e) / (1 + e)
    hours = rh and 4000 / rh / 3600  # the head runs about 4 km
    fire = flat(ny=500, nx=500, wind=(u, v), i0=250, j0=250)
    with Loaded(fire) as f:
        T = f.run([full(ulim=0.0)], hours=hours + 0.1)["T"][0]
    burned = T <= hours
    ii, jj = np.nonzero(burned)
    along = ((jj - 250) * u + (250 - ii) * v) / speed * 30
    across = (-(jj - 250) * v + (250 - ii) * u) / speed * 30
    t = hours * 3600
    assert along.max() == pytest.approx(rh * t + 30, rel=0.06)
    assert -along.min() == pytest.approx(rb * t + 30, abs=45)
    width = (rh + rb) * t / lb  # the ellipse's full breadth
    assert across.max() - across.min() == pytest.approx(width + 60, rel=0.12)


@gpu
def test_the_wind_law_runs_at_its_share_of_the_wind():
    from flamelength.core import Loaded, full

    r0, _ = base_rate()
    speed = 10.0
    rh = r0 + 0.20 * speed * math.exp(-0.07 * (6.0 - 6.0))  # fuel 102 is grass, moisture 6 %
    hours = 4000 / rh / 3600
    with Loaded(flat(ny=500, nx=500, wind=(speed, 0.0), i0=250, j0=150)) as f:
        T = f.run([full(law=0.0)], hours=hours + 0.1)["T"][0]
    _, jj = np.nonzero(T <= hours)
    assert (jj.max() - 150) * 30 == pytest.approx(rh * hours * 3600 + 30, rel=0.06)


@gpu
def test_the_wind_law_takes_its_power_about_ten_metres_a_second():
    from flamelength.core import Loaded, full

    r0, _ = base_rate()
    rh = r0 + 0.20 * 10.0 * (20.0 / 10.0) ** 1.5
    hours = 4000 / rh / 3600
    with Loaded(flat(ny=500, nx=500, wind=(20.0, 0.0), i0=250, j0=150)) as f:
        T = f.run([full(law=0.0, lin_p=1.5)], hours=hours + 0.1)["T"][0]
    _, jj = np.nonzero(T <= hours)
    assert (jj.max() - 150) * 30 == pytest.approx(rh * hours * 3600 + 30, rel=0.06)


@gpu
def test_rothermel_takes_an_added_power_of_the_wind_about_ten_metres_a_second():
    from flamelength.core import Loaded, full

    r0, s = base_rate()
    speed = 20.0
    um = speed / 1.15 * 0.4
    rh = r0 + r0 * s.kw * (um * 196.85) ** s.bw * (speed / 10.0) ** 0.5
    hours = 4000 / rh / 3600
    with Loaded(flat(ny=500, nx=500, wind=(speed, 0.0), i0=250, j0=150)) as f:
        T = f.run([full(wind_p=0.5, ulim=0.0)], hours=hours + 0.1)["T"][0]
    _, jj = np.nonzero(T <= hours)
    assert (jj.max() - 150) * 30 == pytest.approx(rh * hours * 3600 + 30, rel=0.06)


@gpu
def test_fireline_intensity_at_the_head_is_the_heat_per_area_times_the_head_rate():
    """Byram 1959, with Rothermel's heat per area: reaction intensity times residence time, here on a chaparral fuel with no crown."""
    from flamelength.core import Loaded, full

    code = 145  # SH5
    r0, s = base_rate(code)
    speed = 10.0
    um = speed / 1.15 * 0.4
    rh = r0 + min(r0 * s.kw * (um * 196.85) ** s.bw, um)
    ir = no_wind(s, 0.06, 0.06, 0.06, 0.3, 0.6)[1]
    heat = ir * s.tr * 11.3565  # kJ per square metre
    with Loaded(flat(ny=500, nx=500, code=code, wind=(speed, 0.0), i0=250, j0=100)) as f:
        out = f.run([full()], hours=1.0, extra=True)
    ib = out["ib"][0][250]
    head = np.nonzero(out["T"][0][250] <= 1.0)[0].max()
    assert np.median(ib[head - 20 : head]) == pytest.approx(heat * rh, rel=0.1)


@gpu
def test_rothermel_stops_at_the_midflame_wind():
    """Andrews, Cruz and Rothermel (2013): the wind part may not pass the midflame wind. Real winds rarely reach that cap in these
    fuels, so the test tightens it by a factor."""
    from flamelength.core import Loaded, full

    r0, s = base_rate()
    speed = 25.0
    factor = 0.05
    um = speed / 1.15 * 0.4
    cap = factor * um
    assert r0 * s.kw * (um * 196.85) ** s.bw > cap  # the power law alone would run past it
    hours = 4000 / (r0 + cap) / 3600
    with Loaded(flat(ny=500, nx=500, wind=(speed, 0.0), i0=250, j0=150)) as f:
        T = f.run([full(ulim=factor)], hours=hours + 0.1)["T"][0]
    _, jj = np.nonzero(T <= hours)
    assert (jj.max() - 150) * 30 == pytest.approx((r0 + cap) * hours * 3600 + 30, rel=0.06)


@gpu
def test_slope_runs_upslope_at_rothermels_rate():
    from flamelength.core import Loaded, full

    r0, s = base_rate()
    tan = 0.5
    rh = r0 * (1 + s.ks * tan ** 2)
    hours = 2500 / rh / 3600
    with Loaded(flat(slope=(tan, 0.0))) as f:  # rising to the east
        T = f.run([full()], hours=hours + 0.1)["T"][0]
    ii, jj = np.nonzero(T <= hours)
    assert (jj.max() - 200) * 30 == pytest.approx(rh * hours * 3600 + 30, rel=0.06)
    assert (200 - jj.min()) < (jj.max() - 200) / 2


@gpu
def test_the_flank_fix_changes_nothing_in_calm_on_flat_ground():
    from flamelength.core import Loaded, full

    with Loaded(flat(ny=200, nx=200)) as f:
        off, on = f.run([full(), full(shape=1.0, flank=1.0, back=1.0)], hours=2.0)["T"]
    assert np.array_equal(off, on)


@gpu
@pytest.mark.parametrize("code", [102, 145])
def test_fbps_shape_gives_its_ellipse(code):
    """With shape on, grass takes McArthur's LB = 1.1 U^0.464 and shrub FBP's Eq. 79, with lb a factor on LB - 1."""
    from flamelength.core import Loaded, full

    speed, scale = 8.0, 0.7
    r0, s = base_rate(code)
    um = speed / 1.15 * 0.4 * 196.85
    rh = r0 * (1 + s.kw * um ** s.bw)
    kmh = speed * 3.6
    rise = 1.1 * kmh ** 0.464 - 1 if code < 110 else 8.729 * (1 - math.exp(-0.030 * kmh)) ** 2.155
    lb = 1 + scale * rise
    e = math.sqrt(1 - 1 / lb ** 2)
    rb = rh * (1 - e) / (1 + e)
    hours = 4000 / rh / 3600
    with Loaded(flat(ny=500, nx=500, code=code, wind=(speed, 0.0), i0=250, j0=150)) as f:
        T = f.run([full(ulim=0.0, shape=1.0, lb=scale)], hours=hours + 0.1)["T"][0]
    ii, jj = np.nonzero(T <= hours)
    t = hours * 3600
    assert (jj.max() - 150) * 30 == pytest.approx(rh * t + 30, rel=0.06)
    assert (ii.max() - ii.min() + 1) * 30 == pytest.approx((rh + rb) * t / lb + 60, rel=0.12)


@gpu
def test_backing_runs_at_the_no_wind_rate_with_back_on():
    from flamelength.core import Loaded, full

    r0, _ = base_rate(102)
    hours = 3.0
    with Loaded(flat(ny=300, nx=900, wind=(4.0, 0.0), i0=150, j0=100)) as f:
        ellipse, still = f.run([full(shape=1.0), full(shape=1.0, back=1.0)], hours=hours)["T"]
    back = {k: (100 - np.nonzero(T <= hours)[1].min()) * 30 for k, T in (("ellipse", ellipse), ("still", still))}
    assert back["still"] == pytest.approx(r0 * hours * 3600 + 30, abs=45)
    assert back["ellipse"] < back["still"] - 30


@gpu
@pytest.mark.parametrize("shape", [0.0, 1.0])
def test_a_flank_never_slows_as_the_wind_rises(shape):
    """Crown fire's head grows as the wind to the power 0.9, and Alexander's curve narrows such a fire as the wind rises, as FBP's
    does a little. With flank on neither does."""
    from flamelength.core import Loaded, full

    width = {}
    for flank in (0.0, 1.0):
        for speed in (4, 6, 8, 10, 12, 14):
            fire = flat(ny=300, nx=600, code=165, wind=(float(speed), 0.0), i0=150, j0=40, waf=0.15)
            fire.cbh[:], fire.cbd[:], fire.ch[:] = 2.0, 0.15, 15.0
            with Loaded(fire) as f:
                T = f.run([full(shape=shape, flank=flank, moist=0.7)], hours=0.5)["T"][0]
            ii = np.nonzero((T <= 0.5).any(axis=1))[0]
            width[flank, speed] = (ii.max() - ii.min() + 1) * 30
    off = np.array([width[0.0, s] for s in (4, 6, 8, 10, 12, 14)])
    on = np.array([width[1.0, s] for s in (4, 6, 8, 10, 12, 14)])
    if shape == 0.0:
        assert off[-1] < 0.8 * off.max()  # the defect, there to fix
    assert (np.diff(on) >= -30).all()  # never falls by more than a cell
    assert (on >= off - 30).all()


@gpu
def test_on_a_slope_the_flank_keeps_at_least_the_no_wind_rate():
    from flamelength.core import Loaded, full

    r0, _ = base_rate(102)
    hours = 2.0
    with Loaded(flat(ny=300, nx=600, slope=(1.0, 0.0), i0=150, j0=100)) as f:  # rising to the east at 45 degrees, no wind
        off, on = f.run([full(shape=1.0), full(shape=1.0, flank=1.0)], hours=hours)["T"]
    across = {k: (np.ptp(np.nonzero((T <= hours).any(axis=1))[0]) + 1) * 30 for k, T in (("off", off), ("on", on))}
    assert across["on"] >= 2 * r0 * hours * 3600
    assert across["on"] >= across["off"]


@gpu
def test_a_gap_stops_the_fire_without_embers_and_embers_cross_it():
    from flamelength.core import Loaded, full

    fire = flat(ny=300, nx=300, wind=(10.0, 0.0), i0=150, j0=100)
    fire.codes[:, 140:143] = 0  # a road 3 cells across, the whole height of the map
    with Loaded(fire) as f:
        rows = f.run([full(), full(ember_rate=1.0, ember_dist=10.0, seed=3.0)], hours=3.0)["T"]
    assert not np.isfinite(rows[0][:, 143:]).any()
    assert not np.isfinite(rows[0][:, 140:143]).any()
    assert np.isfinite(rows[1][:, 143:]).any()


def test_thin_non_fuel_becomes_a_gap_and_wide_non_fuel_stays_a_barrier():
    from flamelength.core import GAP_CODE, ORCHARD, gap_codes

    codes = np.full((120, 200), 102, np.int32)
    codes[:, 30] = 0  # a road one cell across
    codes[:, 60:62] = 0  # two cells
    codes[:, 90:93] = 0  # three cells: a barrier
    codes[:40, 140:200] = 0  # a block, like the sea, touching the map's edge
    codes[80:83, 150:153] = 0  # a 3 x 3 patch: a barrier
    codes[100:120, 120:126] = 145 + ORCHARD
    codes[100:120, 123] = 0  # a road through an orchard takes the orchard's fuel, not its orchard factor
    g = gap_codes(codes)
    assert (g[:, 30] == 102 + GAP_CODE).all()
    assert (g[:, 60:62] == 102 + GAP_CODE).all()
    assert (g[:, 90:93] == 0).all()
    assert (g[:40, 140:200] == 0).all()
    assert (g[80:83, 150:153] == 0).all()
    assert (g[100:120, 123] == 145 + GAP_CODE).all()
    keep = codes > 0
    assert (g[keep] == codes[keep]).all()


@gpu
def test_a_thin_road_stops_a_fire_without_gaps_and_is_crossed_with_them():
    from flamelength.core import Loaded, full

    fire = flat(ny=300, nx=300, wind=(10.0, 0.0), i0=150, j0=100)
    clean = flat(ny=300, nx=300, wind=(10.0, 0.0), i0=150, j0=100)
    fire.codes[:, 140] = 0
    with Loaded(fire) as f:
        shut = f.run([full()], hours=3.0)["T"][0]
    with Loaded(fire, gaps=True) as f:
        full_rate, slow = f.run([full(GAP=1.0), full(GAP=0.1)], hours=3.0)["T"]
    with Loaded(clean, gaps=True) as f:
        none = f.run([full()], hours=3.0)["T"][0]
    assert not np.isfinite(shut[:, 141:]).any()
    assert np.isfinite(full_rate[:, 141:]).any()
    # at its neighbour's full rate the road is no road at all, and at a tenth of it the fire crosses later
    assert np.allclose(full_rate, none, equal_nan=True, atol=1e-3)
    assert slow[150, 150] > full_rate[150, 150] + 0.01


@gpu
def test_gaps_change_nothing_on_a_map_without_thin_non_fuel():
    from flamelength.core import Loaded, full

    fire = flat(ny=300, nx=300, wind=(10.0, 0.0), i0=150, j0=100)
    fire.codes[:, 140:143] = 0  # three cells: a barrier either way
    with Loaded(fire) as f:
        off = f.run([full()], hours=3.0)["T"][0]
    with Loaded(fire, gaps=True) as f:
        on = f.run([full(GAP=0.5)], hours=3.0)["T"][0]
    assert np.array_equal(np.isfinite(off), np.isfinite(on))
    assert np.allclose(off[np.isfinite(off)], on[np.isfinite(on)])


@gpu
def test_an_unburnable_diagonal_is_not_slipped_through():
    from flamelength.core import Loaded, full

    fire = flat(ny=200, nx=200, wind=(5.0, -5.0), i0=60, j0=60)
    for k in range(200):
        fire.codes[k, 199 - k] = 0
        if 199 - k + 1 < 200:
            fire.codes[k, 199 - k + 1] = 0
    with Loaded(fire) as f:
        T = f.run([full()], hours=4.0)["T"][0]
    ii, jj = np.nonzero(np.isfinite(T))
    assert (ii + jj).max() < 199


@gpu
def test_members_in_a_batch_match_runs_alone():
    from flamelength.core import Loaded, full

    a, b = full(), full(wind=0.5, moist=1.2)
    with Loaded(flat(ny=200, nx=200, wind=(6.0, 2.0))) as f:
        both = f.run([a, b], hours=1.5)["T"]
        one = f.run([b], hours=1.5)["T"][0]
    assert np.array_equal(np.isfinite(both[1]), np.isfinite(one))
    finite = np.isfinite(one)
    assert np.abs(both[1][finite] - one[finite]).max() < 0.02  # the batch's step is the shorter of the two members'
    assert (both[0] <= 1.5).sum() > (both[1] <= 1.5).sum()


@gpu
def test_a_second_run_gives_the_same_answer():
    from flamelength.core import Loaded, full

    with Loaded(flat(ny=200, nx=200, wind=(10.0, 3.0))) as f:
        s = full(ember_rate=0.5, ember_dist=5.0, seed=7.0)
        one = f.run([s], hours=1.5)["T"]
        two = f.run([s], hours=1.5)["T"]
    assert np.array_equal(one, two)


def burned(T, hours):
    return int((T <= hours).sum())


@gpu
def test_holding_off_changes_nothing_and_a_run_stops_when_all_is_held():
    from flamelength.core import Loaded, full

    with Loaded(flat(ny=200, nx=200, wind=(4.0, 1.0), hours=8)) as f:
        plain = f.run([full()], hours=6)
        same = f.run([full(hold_rate=0.0, hold_t0=0.0)], hours=6)
        held = f.run([full(hold_rate=200.0, hold_t0=1.0, hold_ramp=0.0, hold_l=100.0)], hours=6)
    assert np.array_equal(plain["T"], same["T"])
    assert burned(held["T"][0], 6) < burned(plain["T"][0], 6) / 2
    assert held["seconds"] < 6 * 3600  # nothing was left to burn
    # Before the first hold, the two are the same fire.
    assert burned(held["T"][0], 0.9) == burned(plain["T"][0], 0.9)


@gpu
def test_holding_falls_with_flame_length():
    from flamelength.core import Loaded, full

    rate = full(hold_rate=8.0, hold_t0=0.5, hold_ramp=0.0)
    with Loaded(flat(ny=300, nx=300, wind=(8.0, 0.0), hours=5)) as f:
        easy = f.run([{**rate, "hold_l": 50.0, "seed": 1.0 + k} for k in range(4)], hours=3)["T"]
        hard = f.run([{**rate, "hold_l": 0.2, "seed": 1.0 + k} for k in range(4)], hours=3)["T"]
    assert np.mean([burned(t, 3) for t in hard]) > 1.5 * np.mean([burned(t, 3) for t in easy])


@gpu
def test_holding_falls_with_distance_from_a_road():
    from flamelength.core import Loaded, full

    a = flat(ny=200, nx=200, wind=(3.0, 0.0), hours=8)
    a.road = np.full(a.codes.shape, 3000.0, np.float32)
    b = flat(ny=200, nx=200, wind=(3.0, 0.0), hours=8)
    rate = full(hold_rate=8.0, hold_t0=0.5, hold_ramp=0.0, hold_l=50.0, hold_d=1000.0)
    settings = [{**rate, "seed": 1.0 + k} for k in range(4)]
    with Loaded(a) as far, Loaded(b) as near:
        out = far.run(settings, hours=4)["T"]
        on = near.run(settings, hours=4)["T"]
    assert np.mean([burned(t, 4) for t in out]) > 1.5 * np.mean([burned(t, 4) for t in on])


@gpu
def test_holding_falls_with_the_wind():
    from flamelength.core import Loaded, full

    rate = full(hold_rate=8.0, hold_t0=0.5, hold_ramp=0.0, hold_l=50.0)
    settings = [{**rate, "seed": 1.0 + k} for k in range(4)]
    with Loaded(flat(ny=300, nx=300, wind=(10.0, 0.0), hours=4)) as f:
        ignored = f.run(settings, hours=2.5)["T"]
        felt = f.run([{**s, "hold_w": 2.0} for s in settings], hours=2.5)["T"]
    assert np.mean([burned(t, 2.5) for t in felt]) > 1.5 * np.mean([burned(t, 2.5) for t in ignored])


@gpu
def test_a_held_line_is_the_same_on_a_second_run_and_a_member_is_the_same_alone_or_in_a_batch():
    from flamelength.core import Loaded, full

    a = full(hold_rate=4.0, hold_t0=0.5, hold_ramp=1.0, hold_l=50.0, hold_sd=1.0, seed=3.0)
    b = {**a, "seed": 4.0}
    with Loaded(flat(ny=200, nx=200, wind=(4.0, 1.0), hours=6)) as f:
        one = f.run([a], hours=4)["T"][0]
        again = f.run([a], hours=4)["T"][0]
        both = f.run([a, b], hours=4)["T"]
    assert np.array_equal(one, again)
    assert not np.array_equal(both[0], both[1])  # each member draws its own luck
    assert np.array_equal(np.isfinite(both[0]), np.isfinite(one))


@gpu
def test_an_ember_crosses_a_held_line():
    from flamelength.core import Loaded, full

    rate = full(hold_rate=500.0, hold_t0=0.5, hold_ramp=0.0, hold_l=50.0)
    with Loaded(flat(ny=300, nx=300, code=145, wind=(12.0, 0.0), hours=6)) as f:
        none = f.run([rate], hours=4)["T"][0]
        embers = f.run([{**rate, "ember_rate": 20.0, "ember_dist": 3.0}], hours=4)["T"][0]
    assert burned(embers, 4) > burned(none, 4)


def street(places, ny=200, nx=200, wind=(0.0, 0.0), hours=8, code=102, cell=30.0, bare=None, i0=None, j0=None):
    """A fire with buildings at these (row, column) cells, each on no fuel: a graph of whichever fall within 100 m."""
    from flamelength import graph
    from flamelength.core import Town

    f = flat(ny=ny, nx=nx, wind=wind, hours=hours, code=code, i0=i0, j0=j0)
    rows, cols = np.array([p[0] for p in places]), np.array([p[1] for p in places])
    order = np.argsort(rows * nx + cols, kind="stable")
    rows, cols = rows[order], cols[order]
    east, north = (cols + 0.5) * cell, (ny - rows - 0.5) * cell
    nbr, gap = graph.neighbours(east, north, np.full(len(rows), 5.0))
    f.town = Town((rows * nx + cols).astype(np.int32), nbr, gap, east.astype(np.float32), north.astype(np.float32))
    f.codes[rows, cols] = 0
    if bare is not None:
        f.codes[bare] = 0
    return f


@gpu
def test_a_town_of_no_settings_changes_nothing():
    from flamelength.core import Loaded, full

    f = street([(50, 50), (60, 60)])
    plain = flat(ny=200, nx=200)
    plain.codes[50, 50] = plain.codes[60, 60] = 0
    with Loaded(f) as a, Loaded(plain) as b:
        one = a.run([full()], hours=2)
        two = b.run([full()], hours=2)
    assert np.array_equal(one["T"], two["T"]) and not np.isfinite(one["Tb"]).any()


@gpu
def test_flames_light_a_building_beside_them_and_not_one_far_away():
    from flamelength.core import Loaded, full

    # A fire starts in the middle: one building stands in its way, one far off behind bare ground.
    bare = np.zeros((200, 200), bool)
    bare[:, 150:] = True
    with Loaded(street([(100, 112), (100, 190)], bare=bare, wind=(4.0, 0.0))) as f:
        out = f.run([full(t_flame=20.0, t_range=30.0, t_burn=1.0)], hours=3)
    assert np.isfinite(out["Tb"][0, 0]) and not np.isfinite(out["Tb"][0, 1])


@gpu
def test_a_burning_building_lights_its_neighbour_across_a_small_gap_and_not_a_wide_one():
    from flamelength.core import Loaded, full

    # The fire is walled off from all but the first building of a row, on bare ground.
    bare = np.zeros((200, 200), bool)
    bare[:, 105:] = True
    places = [(100, 106), (100, 108), (100, 140)]
    with Loaded(street(places, bare=bare, wind=(4.0, 0.0))) as f:
        s = full(t_flame=50.0, t_range=60.0, t_nbr=30.0, t_gap=20.0, t_burn=4.0)
        Tb = f.run([s], hours=4)["Tb"][0]
        alone = f.run([{**s, "t_nbr": 0.0}], hours=4)["Tb"][0]
    assert np.isfinite(Tb[1]) and not np.isfinite(alone[1]), (Tb, alone)
    assert not np.isfinite(Tb[2])


@gpu
def test_a_neighbour_downwind_catches_sooner_than_one_upwind():
    from flamelength.core import Loaded, full

    # A strip of fuel lights the middle building of three in a row across the wind. Its flames reach only the middle one, so the others hang on the wind.
    bare = np.ones((200, 200), bool)
    bare[40:61, 99:102] = False
    places = [(61, 100), (61, 97), (61, 103)]
    s = full(t_flame=1e5, t_range=3.0, t_nbr=1.0, t_gap=50.0, t_wind=2.0, t_burn=1.0)
    settings = [{**s, "seed": 1.0 + k} for k in range(16)]
    with Loaded(street(places, bare=bare, wind=(10.0, 0.0), i0=58, j0=100)) as f:
        Tb = f.run(settings, hours=6)["Tb"]
    west, middle, east = Tb[:, 0], Tb[:, 1], Tb[:, 2]  # sorted by cell, so by column along a row
    assert np.isfinite(middle).sum() >= 12
    assert np.isfinite(east).sum() > np.isfinite(west).sum() + 4


@gpu
def test_an_ember_lights_a_building_it_lands_on_and_a_burning_building_marks_its_cell():
    from flamelength.core import Loaded, full

    bare = np.zeros((300, 300), bool)
    bare[:, 165:] = True
    places = [(150, c) for c in range(170, 200)]
    with Loaded(street(places, ny=300, nx=300, code=145, wind=(12.0, 0.0), bare=bare, hours=5)) as f:
        without = f.run([full(ember_rate=20.0, ember_dist=3.0)], hours=3)
        out = f.run([full(ember_rate=20.0, ember_dist=3.0, t_ember=5.0, t_burn=1.0)], hours=3)
    assert not np.isfinite(without["Tb"]).any()
    assert np.isfinite(out["Tb"]).any()
    lit = np.flatnonzero(np.isfinite(out["Tb"][0]))
    assert np.isfinite(out["T"][0, 150, 170 + lit]).all()  # the rows sort by cell, so the k-th is the k-th along the street


@gpu
def test_a_burning_building_lights_the_fuel_beside_it_and_a_town_is_the_same_on_a_second_run():
    from flamelength.core import Loaded, full

    # Bare ground stops the fire, and a building straddles it: fuel on the far side burns only if the building passes it on.
    bare = np.zeros((200, 200), bool)
    bare[:, 110:114] = True
    s = full(t_flame=50.0, t_range=60.0, t_burn=2.0, t_gap=100.0, t_yard=1.0, t_embers=1.0, t_q=2.0, seed=4.0)
    with Loaded(street([(100, 110), (100, 113)], bare=bare, wind=(4.0, 0.0), hours=6)) as f:
        none = f.run([full(t_flame=50.0, t_range=60.0, t_burn=2.0, t_gap=100.0, t_nbr=20.0)], hours=4)
        lit = f.run([{**s, "t_nbr": 20.0}], hours=4)
        again = f.run([{**s, "t_nbr": 20.0}], hours=4)
    assert np.isfinite(none["Tb"]).all()
    assert not np.isfinite(none["T"][:, :, 114:]).any()
    assert np.isfinite(lit["T"][:, :, 114:]).any()
    assert np.array_equal(lit["T"], again["T"]) and np.array_equal(lit["Tb"], again["Tb"])


def test_distance_to_a_road_is_in_metres_from_the_nearest_cell():
    from scipy.ndimage import distance_transform_edt

    lines = np.zeros((5, 5), np.uint8)
    lines[2, 2] = 1
    d = distance_transform_edt(lines == 0) * 30.0
    assert d[2, 2] == 0 and d[2, 4] == 60.0


def test_fuel_model_is_a_dataclass_of_the_papers_numbers():
    assert isinstance(SCOTT_BURGAN[145], FuelModel) and SCOTT_BURGAN[145].name == "SH5" and SCOTT_BURGAN[145].depth == 6.0


def test_the_pick_comes_from_finalists_named_without_the_windstorm(monkeypatch):
    import pandas as pd

    from flamelength import fit

    monkeypatch.setattr(fit, "study_fires", lambda: ["a1", "b1"])
    monkeypatch.setattr(fit, "FINALISTS", 2)
    grp = {"a1": "a", "b1": "b"}
    index = pd.Index(["s0", "s1", "s2"])
    first = pd.DataFrame({"a1": [0.9, 0.8, 0.1], "b1": [0.1, 0.2, 0.9]}, index=index)
    eight = pd.DataFrame({"a1": [0.3, 0.7, 0.95], "b1": [0.3, 0.6, 0.5]}, index=index)
    # Without b, s2 is best by 8 members, but one member on a1 didn't name it, so s1 scores b1.
    scored, chosen = fit.left_out(eight, "all", grp, first)
    assert chosen == {"a": "s1", "b": "s1"} and scored["a1"] == 0.7 and scored["b1"] == 0.6
    scored, chosen = fit.left_out(eight, "all", grp)
    assert chosen == {"a": "s1", "b": "s2"} and scored["b1"] == 0.5


# The conditioning experiment's settings (docs/experiments.md): each as published at its default, and the head
# never slower in more wind or faster in wetter fuel at the ends of its search range.

def head_run(f, s, hours, j0=150):
    """How far the head has run, metres, from a start at column j0, with the wind blowing east."""
    T = f.run([s], hours=hours + 0.1)["T"][0]
    _, jj = np.nonzero(T <= hours)
    return (jj.max() - j0) * 30


@gpu
@pytest.mark.parametrize("law", [1.0, 0.0])
def test_rate_scales_the_surface_fire_everywhere(law):
    from flamelength.core import Loaded, full

    with Loaded(flat(ny=300, nx=300, wind=(8.0, 0.0), i0=150, j0=150)) as f:
        one = f.run([full(law=law, back=1.0, flank=1.0, shape=1.0)], hours=3.0)["T"][0]
        more = f.run([full(law=law, back=1.0, flank=1.0, shape=1.0, rate=1.5)], hours=2.0)["T"][0]
    # At 1.5 times the rate everywhere, the shape at 2 h is the shape at 3 h, give or take the start's one cell.
    a, b = (one <= 3.0).sum(), (more <= 2.0).sum()
    assert b == pytest.approx(a, rel=0.06)


@gpu
def test_c_wind_is_an_added_power_of_the_wind_after_the_cap():
    from flamelength.core import Loaded, full

    r0, _ = base_rate()
    rh = r0 + 0.20 * 10.0 * (20.0 / 10.0) ** 1.5
    hours = 4000 / rh / 3600
    with Loaded(flat(ny=500, nx=500, wind=(20.0, 0.0), i0=250, j0=150)) as f:
        tilted = head_run(f, full(law=0.0, lin_p=1.0, c_wind=0.5), hours)
        plain = head_run(f, full(law=0.0, lin_p=1.5), hours)
        rothermel_capped = head_run(f, full(c_wind=0.5), hours)
        rothermel_cap = head_run(f, full(), hours)
    assert tilted == pytest.approx(plain, abs=60)
    assert rothermel_capped > rothermel_cap * 1.2  # Rothermel at its cap in 20 m/s still takes the power


@gpu
def test_m_pow_pulls_fine_dead_moisture_towards_six_per_cent():
    from flamelength.core import Loaded, full

    def calm(m1, m10, m100):
        a = flat(ny=300, nx=300, moisture=m1)
        a.m10[:] = m10
        a.m100[:] = m100
        return a

    with Loaded(calm(0.12, 0.12, 0.12)) as f:
        pulled = (f.run([full(m_pow=0.5)], hours=3.0)["T"][0] <= 3.0).sum()
    want1, want10 = 0.06 * (0.12 / 0.06) ** 0.5, 0.0768 * (0.12 / 0.0768) ** 0.5
    with Loaded(calm(want1, want10, 0.12)) as f:
        same = (f.run([full()], hours=3.0)["T"][0] <= 3.0).sum()
    assert pulled == pytest.approx(same, rel=0.01)


@gpu
@pytest.mark.parametrize("law", [1.0, 0.0])
def test_at_the_ends_of_their_ranges_more_wind_is_never_slower_and_wetter_fuel_never_faster(law):
    from flamelength.core import Loaded, full

    for c_wind, m_pow in ((-0.6, 0.5), (-0.6, 1.5), (0.6, 0.5)):
        s = full(law=law, lin_p=0.6, c_wind=c_wind, m_pow=m_pow, back=1.0, flank=1.0, shape=1.0)
        runs = []
        for speed in (2.0, 5.0, 10.0, 20.0, 30.0):
            with Loaded(flat(ny=300, nx=500, wind=(speed, 0.0), i0=150, j0=60, code=147)) as f:
                runs.append(head_run(f, s, 1.0, j0=60))
        assert all(b >= a for a, b in zip(runs, runs[1:])), (c_wind, m_pow, runs)
        areas = []
        for m in (0.02, 0.04, 0.08, 0.14, 0.20):
            with Loaded(flat(ny=300, nx=300, moisture=m, code=147, wind=(5.0, 0.0))) as f:
                areas.append(int((f.run([s], hours=2.0)["T"][0] <= 2.0).sum()))
        assert all(b <= a for a, b in zip(areas, areas[1:])), (c_wind, m_pow, areas)
