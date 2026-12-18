"""The fire engine's scorer, windstorms, sealing and start rule. Its data isn't in the repository, so the benchmark's
reproduction is skipped where the study's folder is missing."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from flamelength.common import STUDY, S, utm_of
from flamelength.fetch import start_shift
from flamelength.register import duplicates, region, slug, storms
from flamelength.scoring import benchmark, gain_interval, left_out, overlap, per_fire, score_maps, summarize
from flamelength.seal import draw, town_storm
from flamelength.town import first_covering


def test_overlap_is_sorensen():
    a = np.array([[1, 1, 0, 0]], bool)
    b = np.array([[0, 1, 1, 0]], bool)
    assert overlap(a, b) == pytest.approx(0.5)
    assert overlap(a, a) == 1.0


def test_score_maps_reads_arrival_at_each_map():
    T = np.array([[1.0, 5.0, np.inf, 20.0]])
    seen = np.array([[True, True, False, False]])
    rows = score_maps(T, [(6.0, seen), (24.0, seen)], cell=100.0)
    assert rows.sorensen.tolist() == pytest.approx([1.0, 2 * 2 / (3 + 2)])
    assert rows.model_ha.tolist() == [2.0, 3.0]


def test_a_fire_counts_once_and_splits_at_twelve_hours():
    rows = pd.DataFrame(
        {
            "hours": [6.0, 12.0, 30.0],
            "sorensen": [0.2, 0.4, 0.9],
            "model_ha": [10.0, 10.0, 40.0],
            "obs_ha": [10.0, 5.0, 20.0],
        }
    )
    p = per_fire(rows)
    assert p["sorensen"] == pytest.approx(0.5)
    assert p["early"] == pytest.approx(0.3)
    assert p["late"] == pytest.approx(0.9)
    assert p["log_area"] == pytest.approx(np.log(2) * 2 / 3)
    assert np.isnan(per_fire(rows.iloc[[2]])["early"])
    assert summarize(pd.DataFrame([p, p]))["area"] == pytest.approx(2 ** (2 / 3))


def test_left_out_never_chooses_on_its_own_storm():
    scores = pd.DataFrame({"a": [0.9, 0.1, 0.1], "b": [0.1, 0.5, 0.5]}, index=["x", "y", "z"])
    out, chosen = left_out(scores, pd.Series({"x": "s1", "y": "s2", "z": "s2"}))
    assert chosen == {"s1": "b", "s2": "a"}
    assert out.tolist() == [0.1, 0.1, 0.1]


def test_gain_interval_resamples_whole_storms():
    gain = pd.Series({"x": 1.0, "y": 1.0, "z": 3.0})
    lo, hi = gain_interval(gain, pd.Series({"x": "s1", "y": "s1", "z": "s2"}), draws=2000)
    assert 1.0 <= lo <= hi <= 3.0
    assert gain_interval(
        gain, pd.Series({"x": "s1", "y": "s1", "z": "s1"}), draws=50
    ) == pytest.approx((5 / 3, 5 / 3))


def test_utm_zones_of_the_fires_named():
    assert utm_of(-118.5) == "EPSG:32611"  # Palisades
    assert utm_of(-122.7) == "EPSG:32610"  # Tubbs
    assert utm_of(-105.2) == "EPSG:32613"  # Marshall


def test_storms_match_the_fixed_benchmarks_grouping():
    """The rule gives the same windstorms for the 19 fires as the benchmark's by-hand dates."""
    fires = list(S.FIRES)
    t = pd.Series([S.start_utc(f) for f in fires], index=fires)
    reg = region([S.FIRES[f]["lat"] for f in fires], [S.FIRES[f]["lon"] for f in fires])
    groups = {frozenset(g.index) for _, g in storms(t, reg).groupby(lambda f: storms(t, reg)[f])}
    assert len(groups) == 12
    for together in (
        ("thomas-2017", "creek-2017", "rye-2017", "lilac-2017"),
        ("woolsey-2018", "hill-2018"),
        ("easy-2019", "maria-2019"),
        ("silverado-2020", "blueridge-2020"),
        ("hughes-2025", "border2-2025"),
    ):
        assert frozenset(together) in groups


def test_region_splits_a_day_between_north_and_south():
    assert region([34.0, 38.5, 36.0], [-118.0, -122.7, -119.0]).tolist() == [
        "socal",
        "north",
        "central",
    ]
    t = pd.Series(pd.to_datetime(["2017-10-09", "2017-10-09"]), index=["canyon", "tubbs"])
    s = storms(t, region([33.9, 38.5], [-117.7, -122.7]))
    assert s["canyon"] != s["tubbs"]


def test_the_north_bay_storm_is_sealed_whatever_its_status():
    reg = pd.DataFrame(
        {"t": pd.to_datetime(["2017-10-09", "2017-10-09", "2017-10-20"]), "lat": [38.5, 33.9, 38.5]}
    )
    assert town_storm(reg).tolist() == [True, False, False]


def test_draw_is_fixed_and_seals_half_the_storms():
    pool = {f"s{i}": [f"f{i}a", f"f{i}b"] for i in range(10)}
    first = draw(pool)
    assert first == draw(pool)
    assert len(first) == 5
    assert (
        draw(dict(reversed(list(pool.items())))) == first
    )  # the order fires were found in doesn't matter
    assert draw(pool, seed=1) != first


def test_draw_takes_more_storms_to_reach_the_minimums_or_none():
    assert (
        len(draw({f"s{i}": [f"f{i}"] for i in range(8)})) == 6
    )  # one fire a storm: 6 fires, past half
    assert draw({f"s{i}": [f"f{i}"] for i in range(5)}) == []


def test_start_rule():
    assert start_shift(-2.0) == -2.0  # GOES saw it two hours before the report
    assert start_shift(-0.1) == 0.0  # a report within the grace stands
    assert start_shift(1.5) == 0.0  # the report came first
    assert start_shift(None) == 0.0
    assert start_shift(-5.0) == 0.0  # past the reach: some other fire


def test_duplicate_records_keep_the_larger():
    u = pd.DataFrame(
        {
            "t": pd.to_datetime(["2020-08-17", "2020-08-18", "2020-08-17"]),
            "lat": [38.0, 38.02, 34.0],
            "lon": [-122.0, -122.0, -118.0],
            "acres": [500.0, 9000.0, 800.0],
        }
    )
    assert duplicates(u).tolist() == [True, False, False]


def test_first_map_to_cover_a_share_of_the_losses():
    hours = np.array([30.0, 10.0, 50.0])
    shares = np.array([0.6, 0.2, 0.95])
    assert first_covering(hours, shares, 0.5) == 30.0
    assert first_covering(hours, shares, 0.9) == 50.0
    assert np.isnan(first_covering(hours, shares, 0.99))


def test_slug():
    assert slug("REDWOOD VALLEY INCIDENT", 2017) == "redwood-valley-incident-2017"
    assert slug("", 2018) == "unnamed-2018"


@pytest.mark.data
@pytest.mark.skipif(not (STUDY / "per-fire.csv").exists(), reason="the study's data isn't here")
def test_the_scorer_reproduces_elmfires_stored_scores(capsys):
    pytest.importorskip("rasterio")
    pytest.importorskip("shapely")
    assert benchmark() == 0
    assert "MATCH" in capsys.readouterr().out


def test_archives_lose_sealed_fires():
    from flamelength.sources import is_sealed

    sealed = pd.DataFrame({"name": ["TUBBS"], "t": [pd.Timestamp("2017-10-08 22:00")], "lat": [38.6], "lon": [-122.6]})
    d = pd.DataFrame([
        ("Tubbs Fire", "2017-10-09", 45.0, -110.0, True),  # its name in its year, wherever a mapper put it
        ("TUBBS", "2019-07-01", 45.0, -110.0, False),  # the same name another year
        ("SOMETHING", "2017-10-20", 38.7, -122.5, True),  # any name, near it and just after
        ("SOMETHING", "2017-09-01", 38.7, -122.5, False),  # near it, before it: a burn scar it should see
        ("SOMETHING", "2018-08-01", 38.7, -122.5, False),  # near it, a season on
        ("SOMETHING", "2017-10-20", 34.0, -118.0, False),  # the same days, far away
        ("SOMETHING", None, 38.7, -122.5, True),  # near it, and no date to clear it
    ], columns=["name", "when", "lat", "lon", "sealed"])
    hit = is_sealed(d.lat, d.lon, pd.to_datetime(d.when), d.name, sealed=sealed)
    assert hit.tolist() == d.sealed.tolist()


def test_a_row_with_only_a_year_counts_as_all_of_it():
    from flamelength.sources import is_sealed

    sealed = pd.DataFrame({"name": ["TUBBS"], "t": [pd.Timestamp("2017-10-08 22:00")], "lat": [38.6], "lon": [-122.6]})
    d = pd.DataFrame({"lat": [38.7, 38.7], "lon": [-122.5, -122.5], "name": ["X", "X"], "year": [2017, 2016]})
    assert is_sealed(d.lat, d.lon, pd.Series([pd.NaT, pd.NaT]), d.name, d.year, sealed).tolist() == [True, False]


@pytest.mark.data
def test_the_sealed_list_has_a_place_for_every_fire():
    import json

    from flamelength.sources import ENGINE, sealed_rows

    if not (ENGINE / "sealed.json").exists():
        pytest.skip("no data here")
    r = sealed_rows()
    assert not r[["t", "lat", "lon"]].isna().any().any()
    assert set(r.fire) == set(json.loads((ENGINE / "sealed.json").read_text())["fires"])


def test_imagery_stops_before_ignition():
    from flamelength.sources import before_fire

    item = lambda t: {"id": t, "properties": {"datetime": t}}  # noqa: E731
    items = [item("2020-09-01T18:00:00Z"), item("2020-09-07T17:59:00Z"), item("2020-09-07T18:01:00Z"), item("2020-09-20T18:00:00Z")]
    assert [i["id"] for i in before_fire(items, pd.Timestamp("2020-09-07 18:00"), 5)] == ["2020-09-07T17:59:00Z", "2020-09-01T18:00:00Z"]
    assert [i["id"] for i in before_fire(items, pd.Timestamp("2020-09-07 18:00"), 1)] == ["2020-09-07T17:59:00Z"]


def test_a_date_comes_from_the_first_column_that_has_one():
    from flamelength.sources import when_of

    d = pd.DataFrame({"LINEDATETIME": [None, 1600000000000.0], "datecurrent": [1500000000000.0, 1400000000000.0]})
    t = when_of(d, ("LineDateTime", "DateCurrent"))
    assert t.iloc[0] == pd.Timestamp(1500000000000, unit="ms")
    assert t.iloc[1] == pd.Timestamp(1600000000000, unit="ms")


def test_a_date_no_one_could_mean_is_no_date():
    from flamelength.sources import when_of

    t = when_of(pd.DataFrame({"DATE_CUR": ["0207-10-31", "2019-07-04"]}), ("DATE_CUR",))
    assert pd.isna(t.iloc[0])
    assert t.iloc[1] == pd.Timestamp("2019-07-04")


def test_a_set_apart_leaves_the_fit_sets_register_alone():
    code = "from flamelength.common import ENGINE, FIRES, REGISTER; print(FIRES.relative_to(ENGINE), REGISTER.relative_to(ENGINE))"
    env = dict(os.environ)
    run = subprocess.run
    env.pop("FLAMELENGTH_SET", None)
    assert run([sys.executable, "-c", code], env=env, capture_output=True, text=True).stdout.split() == ["fires", "register.parquet"]
    assert run([sys.executable, "-c", code], env={**env, "FLAMELENGTH_SET": "west"}, capture_output=True, text=True).stdout.split() == ["west/fires", "west/register.parquet"]


def test_goes_east_only_takes_fires_out_of_goes_wests_reach():
    from flamelength.goes import bucket

    t = pd.Timestamp("2024-06-01")
    assert bucket(t) == bucket(t, -118.5) == bucket(t, -114.0) == "noaa-goes18"
    assert bucket(pd.Timestamp("2018-06-01"), -118.5) == "noaa-goes16"
    assert bucket(pd.Timestamp("2020-06-01"), -118.5) == "noaa-goes17"
    assert bucket(t, -104.0) == "noaa-goes16"
    assert bucket(pd.Timestamp("2025-06-01"), -104.0) == "noaa-goes19"


def test_dry_fields_burn_as_the_wind_gate_turns_them_and_green_crops_and_non_fuel_stay_off():
    """Every fit after fit5 reads dry fields as GR2 grass (inputs.dry_cells). They're the cells the wind gate's test turns to grass for
    its "dry fields" layer, so the gate's classes and grass must be the fuel build's."""
    from flamelength.inputs import DRY_CDL, DRY_GRASS, dry_cells
    from flamelength.sanity import DRY, GRASS

    assert set(DRY) == set(DRY_CDL) and GRASS == DRY_GRASS
    # one row per case: LANDFIRE's class, CDL's, and the code the fuel build left
    cases = [
        (93, 24, 0, True),     # winter wheat on LANDFIRE's agriculture: a dry field
        (102, 36, 0, False),   # alfalfa, a crop kept green, though LANDFIRE has grass under it
        (102, 24, 0, True),    # wheat the crop rule turned off over LANDFIRE grass: dry, so it burns
        (93, 176, 0, True),    # pasture on agriculture
        (91, 24, 0, False),    # developed land stays a town
        (98, 61, 0, False),    # water stays water
        (99, 176, 0, False),   # bare ground stays bare
        (-9999, 24, 0, False), # no data stays out
        (102, 24, 102, False), # already burning: nothing to change
    ]
    fuel, cdl, codes, want = (np.array([c[k] for c in cases]) for k in range(4))
    assert dry_cells(codes, fuel, cdl).tolist() == want.tolist()
