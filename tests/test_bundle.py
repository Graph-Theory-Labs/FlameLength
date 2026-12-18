"""`flamelength fetch` and the bundle's file list. A folder of small files stands in for Zenodo, so nothing here needs the network."""

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from flamelength import bundle, settings

BENCH = Path(__file__).resolve().parents[1] / "bench" / "data-manifest.csv"


def test_the_packaged_list_is_the_benchmarks_manifest():
    """The package checks downloads against bundle.json, and bench/ lists the same files for people to read. They mustn't drift."""
    if not BENCH.exists():
        pytest.skip("not in a checkout with bench/ beside the package")
    manifest = [(r["path"], r["fire"], int(r["bytes"]), r["sha256"]) for r in csv.DictReader(open(BENCH))]
    rows = bundle.bundle()["files"]
    assert [(r["path"], r["fire"], r["bytes"], r["sha256"]) for r in rows] == manifest


def test_the_road_grids_and_only_they_are_in_the_odbl_record():
    b = bundle.bundle()
    assert set(b["records"]) == {"inputs", "roads"}
    for r in b["files"]:
        assert r["record"] == ("roads" if r["path"].endswith(".road.npy") else "inputs"), r["path"]
        assert r["path"] == f"fire-engine/inputs/{Path(r['path']).name}" and Path(r["path"]).name.startswith(r["fire"] + ".")
    assert "ODbL" in b["records"]["roads"]["licence"] and "ODbL" not in b["records"]["inputs"]["licence"]


def test_the_bundle_holds_every_scored_fire_and_what_its_runs_read():
    """Every fire with a stored score has its inputs and its road grid in the bundle, which is what a run opens."""
    rows = bundle.bundle()["files"]
    scored = set(settings.stored().fire)
    assert {r["fire"] for r in rows} == scored and len(scored) == 23
    for fire in scored:
        names = {Path(r["path"]).name for r in rows if r["fire"] == fire}
        assert {f"{fire}.npz", f"{fire}.road.npy"} <= names


@pytest.fixture
def zenodo(tmp_path, monkeypatch):
    """Three small files in two records, served from a folder, with the bundle's list pointing at them."""
    served = tmp_path / "zenodo"
    files = []
    for fire, name, record, body in (("a-2020", "a-2020.npz", "inputs", b"inputs of a"), ("a-2020", "a-2020.road.npy", "roads", b"roads of a"),
                                     ("b-2021", "b-2021.npz", "inputs", b"inputs of b" * 1000)):
        (served / record).mkdir(parents=True, exist_ok=True)
        (served / record / name).write_bytes(body)
        files.append({"path": f"fire-engine/inputs/{name}", "fire": fire, "record": record, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()})
    fake = {"records": {"inputs": {"zenodo": "inputs", "doi": "10.5281/zenodo.1", "licence": "CC BY 4.0"},
                        "roads": {"zenodo": "roads", "doi": None, "licence": "ODbL 1.0"}}, "files": files}
    monkeypatch.setattr(bundle, "bundle", lambda: json.loads(json.dumps(fake)))
    monkeypatch.setattr(bundle, "URL", served.as_uri() + "/{record}/{name}")
    monkeypatch.setattr(bundle.time, "sleep", lambda s: None)
    return served, fake


def test_fetch_puts_each_file_at_its_path_and_skips_one_already_there(zenodo, tmp_path):
    served, fake = zenodo
    root, said = tmp_path / "data", []
    assert bundle.fetch(root, say=said.append) == 0
    for r in fake["files"]:
        assert (root / r["path"]).read_bytes() == (served / r["record"] / Path(r["path"]).name).read_bytes()
    assert "https://doi.org/10.5281/zenodo.1" in said[1]
    assert said[-1] == "3 downloaded, 0 already there, every file intact"
    for record in ("inputs", "roads"):  # nothing is asked of the server for a file that's there intact
        for f in (served / record).iterdir():
            f.unlink()
    said.clear()
    assert bundle.fetch(root, say=said.append) == 0
    assert said[-1] == "0 downloaded, 3 already there, every file intact"
    assert not list(root.rglob("*.part"))


def test_fetch_takes_only_the_fires_named_and_refuses_one_it_doesnt_have(zenodo, tmp_path):
    root = tmp_path / "data"
    assert bundle.fetch(root, ["b-2021"], say=lambda s: None) == 0
    assert [p.name for p in (root / "fire-engine" / "inputs").iterdir()] == ["b-2021.npz"]
    with pytest.raises(SystemExit, match="c-2022 isn't in the bundle. Its fires are: a-2020, b-2021"):
        bundle.fetch(root, ["c-2022"], say=lambda s: None)


def test_a_download_that_doesnt_match_its_checksum_never_takes_the_files_place(zenodo, tmp_path):
    served, _ = zenodo
    (served / "inputs" / "b-2021.npz").write_bytes(b"something else" * 1000)
    root, said = tmp_path / "data", []
    assert bundle.fetch(root, say=said.append) == 1
    assert not (root / "fire-engine" / "inputs" / "b-2021.npz").exists() and not list(root.rglob("*.part"))
    assert any("b-2021.npz: got 14,000 bytes" in s and "(3 tries)" in s for s in said)
    assert said[-1] == "2 downloaded, 0 already there, 1 failed: b-2021.npz"


def test_a_file_missing_from_the_server_is_named_and_the_rest_still_come(zenodo, tmp_path):
    served, _ = zenodo
    (served / "roads" / "a-2020.road.npy").unlink()
    root, said = tmp_path / "data", []
    assert bundle.fetch(root, say=said.append) == 1
    assert any(s.startswith("  a-2020.road.npy: download failed") for s in said)
    assert (root / "fire-engine" / "inputs" / "a-2020.npz").exists() and (root / "fire-engine" / "inputs" / "b-2021.npz").exists()


def test_check_downloads_nothing_and_names_each_file_missing_or_changed(zenodo, tmp_path):
    root = tmp_path / "data"
    assert bundle.fetch(root, say=lambda s: None) == 0
    (root / "fire-engine" / "inputs" / "a-2020.npz").write_bytes(b"inputs of A")  # same size, one byte changed
    (root / "fire-engine" / "inputs" / "b-2021.npz").unlink()
    said = []
    assert bundle.fetch(root, check=True, say=said.append) == 1
    assert "  a-2020.npz: not the bundle file (size or checksum differs)" in said and "  b-2021.npz: missing" in said
    assert not (root / "fire-engine" / "inputs" / "b-2021.npz").exists()
    assert said[-1] == "0 downloaded, 1 already there, 2 not intact: a-2020.npz, b-2021.npz"


def test_an_unpublished_record_is_said_plainly(monkeypatch, tmp_path):
    b = bundle.bundle()
    for v in b["records"].values():
        v["zenodo"] = None
    monkeypatch.setattr(bundle, "bundle", lambda: b)
    with pytest.raises(SystemExit, match="isn't on Zenodo yet"):
        bundle.fetch(tmp_path, say=lambda s: None)


def test_fetch_help_says_where_the_files_come_from_and_go():
    r = subprocess.run([sys.executable, "-m", "flamelength", "fetch", "--help"], capture_output=True, text=True, env=os.environ)
    assert r.returncode == 0
    for word in ("Zenodo", "SHA-256", "ODbL", "CC BY 4.0", "DATA-CREDITS.md", "FLAMELENGTH_DATA", "--data", "--check", "0.68 GB"):
        assert word in r.stdout, word
