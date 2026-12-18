"""What the package's modules share: where the data is, and the study module pointed at one fire.

Everything the engine reads or writes sits under one data root: the folder FLAMELENGTH_DATA names, or `data` in the working
directory if it isn't set. The `flamelength` command also takes it as --data. Under the root:

    fire-engine/inputs/<fire>.npz     a fire's prepared inputs, with <fire>.road.npy and <fire>.dry.npz beside it
    fire-engine/fires/<fire>/         what was fetched for a fire from the register: its maps, GOES, fuels, HRRR and roads
    fire-engine/register.parquet      the register of candidate fires
    fire-engine/<fit>/                a fit's pools, picks and scores
    fire-engine/build/                the compiled engine, unless FLAMELENGTH_BUILD names another folder for it
    la-fire-spread/<fire>/            the fetched files of the Southern California study's 23 fires (study.py)
    la-fire-risk/                     Southern California's fire table and 100-hour moisture cache (socal.py)

FLAMELENGTH_SET names a set of fires apart from the fit set (`west`), with its own register and folders under fire-engine/<set>/.

Only study.py's own fetch steps write into the study's folder: everything else reads its fires where they are. A fire from the
register keeps its files under fire-engine/fires/, and each runs in its own process, which points the study module at that fire's
folder, UTM zone and time zone (configure).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import study as S

PACKAGE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("FLAMELENGTH_DATA") or "data").expanduser().resolve()
STUDY = DATA / "la-fire-spread"
ENGINE = DATA / "fire-engine"
SET = os.environ.get("FLAMELENGTH_SET", "")  # a set of fires apart from the fit set, with its own register and folders
HOME = ENGINE / SET if SET else ENGINE
FIRES = HOME / "fires"
REGISTER = HOME / "register.parquet"
BUILD = Path(os.environ["FLAMELENGTH_BUILD"]).expanduser().resolve() if os.environ.get("FLAMELENGTH_BUILD") else ENGINE / "build"
# The study's 19 fires, each with its windstorm and ELMFIRE's stored scores on it (settings.ELMFIRE says which ELMFIRE).
BENCHMARK = PACKAGE / "data" / "fires" / "elmfire-benchmark.csv"

S.ROOT = STUDY  # absolute, so the modules run from anywhere


def module(name: str) -> list[str]:
    """The command that runs one of the package's modules in a process of its own, under this interpreter."""
    return [sys.executable, "-m", f"flamelength.{name}"]


def utm_of(lon: float) -> str:
    """The UTM zone of a longitude, north of the equator."""
    return f"EPSG:{32600 + int((lon + 180) // 6) + 1}"


def use_study() -> None:
    """Read fires from the study's folder, on its grid."""
    S.ROOT, S.UTM = STUDY, "EPSG:32611"


def configure(fire: str, spec: dict) -> None:
    """Point the study's functions at one new fire: its folder, its zone, its time zone."""
    S.ROOT = FIRES
    S.UTM = utm_of(spec["lon"])
    S.PACIFIC = spec.get("tz", "America/Los_Angeles")
    S.CDL_FIPS = spec.get("fips", "06")
    S.ALL_FIRES[fire] = spec
