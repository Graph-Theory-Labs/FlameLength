"""The `flamelength` command, the data root, the packaged settings, and what a machine without the GPU tools is told."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flamelength import settings
from flamelength.common import S

gpu = pytest.mark.gpu


def command(*args, **env):
    return subprocess.run([sys.executable, "-m", "flamelength", *args], capture_output=True, text=True, env={**os.environ, **env})


@pytest.mark.parametrize("args", [(), ("run",), ("score",)])
def test_help_says_what_the_engine_needs_and_where_the_data_goes(args):
    r = command(*args, "--help")
    assert r.returncode == 0
    for word in ("NVIDIA", "8.0", "nvcc", "no CPU path", "FLAMELENGTH_DATA", "--data"):
        assert word in r.stdout, word
    if args == ("score",):
        assert "f4927b7" in r.stdout  # ELMFIRE's scores are named as stored ones, by its commit


def test_the_data_root_is_the_environments_and_the_build_folder_can_sit_apart(tmp_path):
    code = "from flamelength.common import BUILD, DATA, ENGINE; print(DATA); print(BUILD.relative_to(DATA) if BUILD.is_relative_to(DATA) else BUILD)"
    env = {k: v for k, v in os.environ.items() if k not in ("FLAMELENGTH_DATA", "FLAMELENGTH_BUILD")}
    root = tmp_path.resolve()
    run = lambda **more: subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**env, **more}, cwd=root).stdout.split()  # noqa: E731
    assert run() == [str(root / "data"), "fire-engine/build"]
    assert run(FLAMELENGTH_DATA=str(root / "fires")) == [str(root / "fires"), "fire-engine/build"]
    assert run(FLAMELENGTH_DATA=str(root / "fires"), FLAMELENGTH_BUILD=str(root / "lib")) == [str(root / "fires"), str(root / "lib")]


def test_a_fire_without_inputs_is_named_with_the_data_root(tmp_path):
    root = str(tmp_path.resolve())
    r = command("--data", root, "run", "no-such-fire")
    assert r.returncode != 0
    assert "no-such-fire has no prepared inputs" in r.stderr and root in r.stderr
    assert command("run", "no-such-fire", "--data", root).stderr == r.stderr  # --data works on either side of the command


def test_a_machine_without_the_cuda_compiler_is_told_what_the_engine_needs(monkeypatch, tmp_path):
    from flamelength import core

    monkeypatch.setattr(core, "BUILD", tmp_path)
    monkeypatch.setattr(core.shutil, "which", lambda name: None)
    with pytest.raises(core.GpuUnavailable, match="nvcc") as e:
        core.build()
    assert "8.0" in str(e.value) and "no CPU path" in str(e.value)
    assert not list(tmp_path.iterdir())


def test_a_card_too_old_is_refused_and_one_nvidia_smi_cant_place_is_left_to_cuda(monkeypatch):
    from flamelength import core

    answer = {}
    monkeypatch.setattr(core.shutil, "which", lambda name: name)
    monkeypatch.setattr(core.subprocess, "run", lambda *a, **k: SimpleNamespace(**answer))
    answer.update(returncode=0, stdout="7.5\n6.1\n")
    with pytest.raises(core.GpuUnavailable, match="7.5"):
        core.check_card()
    answer.update(stdout="7.5\n8.6\n")
    core.check_card()
    answer.update(returncode=6, stdout="that field isn't one this nvidia-smi knows\n")
    core.check_card()


def test_the_packaged_scores_are_the_benchmarks_own_files():
    """The command reads stored scores from the package, and bench/ holds the same files for people to read. They mustn't drift."""
    bench = Path(__file__).resolve().parents[1] / "bench" / "scores"
    pairs = {"elmfire-benchmark.csv": "elmfire-benchmark.csv", "fit5-final-wind-all.csv": "held-out-19/final-wind-all.csv",
             "fit5-final-rothermel-all-back1.csv": "held-out-19/final-rothermel-all-back1.csv", "exam-scores.csv": "exam-4/scores.csv", "exam-fit5.csv": "exam-4/fit5.csv",
             "exam-timing.csv": "exam-4/timing.csv"}
    if not all((bench / theirs).exists() for theirs in pairs.values()):
        pytest.skip("not in a checkout with bench/scores beside the package")
    for mine, theirs in pairs.items():
        assert (settings.PACKAGED / "fires" / mine).read_bytes() == (bench / theirs).read_bytes(), mine


def test_the_stored_scores_cover_the_19_and_the_exams_four():
    was = settings.stored()
    for run in (*settings.RUNS.values(), settings.ELMFIRE_RUN):
        d = was[was.run == run]
        assert set(d.fire[d.set == "study"]) == set(S.FIRES) and len(d[d.set == "study"]) == 19
        assert len(d[d.set == "exam"]) == 4
        assert d.sorensen.between(0, 1).all()
    means = was.groupby(["set", "run"]).sorensen.mean().round(3)
    assert means["study", "fit5-wind"] == 0.448 and means["study", "fit5-rothermel-back1"] == 0.450 and means["study", "elmfire-frozen"] == 0.400
    assert means["exam", "fit5-wind"] == 0.137 and means["exam", "elmfire-frozen"] == 0.097


@pytest.mark.parametrize("law", list(settings.RUNS))
def test_each_stored_score_has_its_whole_setting_and_its_own_seed(law):
    from flamelength.core import DEFAULTS

    run = settings.picks()[settings.RUNS[law]]
    assert len(run["fires"]) == 23
    for fire, pick in run["fires"].items():
        s, _ = settings.setting(law, fire)
        assert set(s) == set(DEFAULTS)
        assert s["seed"] == pick["seed"] == 1001 + pick["k"]
        own = settings.fitted(law).get(fire, run["new"]["setting"])
        assert {k: v for k, v in s.items() if k != "seed"} == {k: v for k, v in own.items() if k != "seed"}
        assert s["law"] == (0.0 if law == "wind" else 1.0) and s["shape"] == s["flank"] == 1.0
    assert all(settings.setting("rothermel", f)[0]["back"] == 1.0 for f in run["fires"])


def test_a_fire_fit5_never_saw_takes_the_setting_picked_with_nothing_left_out():
    s, source = settings.setting("wind", "a-fire-of-my-own-2030")
    assert s == settings.picks()["fit5-wind"]["new"]["setting"] and "nothing left out" in source
    assert s == settings.setting("wind", "felicia-2024")[0]  # as the exam's fires ran
    kept, source = settings.setting("wind", "camp-2018")  # one of fit5's fires without a stored score keeps its written-out setting
    assert kept == settings.fitted("wind")["camp-2018"] and kept["seed"] == 4001.0


@gpu
@pytest.mark.data
@pytest.mark.parametrize("law", list(settings.RUNS))
def test_a_study_fire_reproduces_its_stored_score(law):
    from flamelength.cli import burn, open_fire
    from flamelength.inputs import OUT
    from flamelength.scoring import per_fire, score_maps

    fire = "canyon2-2017"
    if not (OUT / f"{fire}.npz").exists():
        pytest.skip("no prepared inputs here")
    g, maps = open_fire(fire)
    with g:
        T, _, _ = burn(g, maps, settings.setting(law, fire)[0])
    mine = per_fire(score_maps(T, maps))
    was = settings.stored()
    was = was[(was.fire == fire) & (was.run == settings.RUNS[law])].iloc[0]
    assert mine["sorensen"] == pytest.approx(was.sorensen, abs=1e-9) and mine["log_area"] == pytest.approx(was.log_area, abs=1e-9)
    assert np.isfinite(T).any()
