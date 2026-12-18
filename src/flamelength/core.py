"""The thin driver for engine.cu: builds it, loads a fire's arrays onto the GPU and runs a batch of settings.

A setting is a dict of the numbers below, and a batch of them runs at once. A fuel's spread factor and the live moisture go in the
fuel table, one table per setting, and the rest go in the settings row.

The engine runs on NVIDIA GPUs only and is compiled on first use. It needs a card of compute capability 8.0 or newer, its driver,
and the CUDA toolkit's compiler nvcc on the PATH at run time. There is no CPU path, and a machine without them is told so
(GpuUnavailable). The compiled library is kept under fire-engine/build/ in the data root, named by its source's checksum, unless
FLAMELENGTH_BUILD names another folder.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_opening, distance_transform_edt

from .common import BUILD
from .fuels import FIELDS, GROUPS, SCOTT_BURGAN, group_of, row

HERE = Path(__file__).resolve().parent
ORCHARD = 1000  # added to a fuel code in `code` arrays: the same fuel, in an orchard
# Added to a fuel code where a thin strip of non-fuel takes the code of the fuel nearest it. A 30 m cell is marked unburnable for a road
# or a rock outcrop much narrower than itself, and wind-driven fires cross narrow breaks (Wilson 1988: the chance of a breach rises with
# intensity and falls with the break's width). As a barrier, such a strip stalls a long, thin head that a wide fire would flank around,
# so more wind could give a smaller fire. With gaps on, the front crosses the strip at the factor GAP times the neighbouring fuel's rate.
GAP_CODE = 2000
GAP_CELLS = 3  # non-fuel too narrow to hold a square of this many cells a side is a gap; wider stays a barrier


def gap_codes(codes: np.ndarray) -> np.ndarray:
    """`codes` with each thin strip of non-fuel given its nearest fuel's code plus GAP_CODE. Sea, town and fields keep their edges."""
    bare = codes == 0
    if bare.all() or not bare.any():
        return codes
    thin = bare & ~binary_opening(bare, structure=np.ones((GAP_CELLS, GAP_CELLS), bool))
    if not thin.any():
        return codes
    _, (ii, jj) = distance_transform_edt(bare, return_indices=True)
    near = codes[ii, jj].astype(np.int32)
    near = np.where(near >= ORCHARD, near - ORCHARD, near)
    out = codes.astype(np.int32).copy()
    out[thin] = near[thin] + GAP_CODE
    return out

# What a run needs that isn't fitted, or starts from the papers: the middle of the road, nothing tuned.
DEFAULTS = {
    "wind": 1.0, "turn": 0.0, "moist": 1.0, "ulim": 1.0, "lb": 1.0, "lb_max": 8.0, "crown_ros": 1.0, "crown_init": 1.0, "foliar": 90.0,
    "ember_rate": 0.0, "ember_dist": 1.0, "ember_lat": 0.1, "ember_delay": 300.0, "ember_pign": 1.0, "seed": 1.0, "law": 1.0, "lin_q": 0.07, "lin_p": 1.0, "lin_h": 0.0, "wind_p": 0.0,
    # Holding is off unless hold_rate is set. The rest are starting guesses for the fit to move.
    "hold_rate": 0.0, "hold_t0": 12.0, "hold_ramp": 6.0, "hold_l": 2.0, "hold_d": 0.0, "hold_w": 0.0, "hold_sd": 0.0,
    # The town is off unless t_flame, t_ember or t_nbr is set. These too are starting guesses.
    "t_flame": 0.0, "t_range": 30.0, "t_ember": 0.0, "t_nbr": 0.0, "t_gap": 10.0, "t_wind": 1.0, "t_burn": 1.0, "t_embers": 0.0, "t_q": 1.0, "t_yard": 0.0,
    # The wind law's share of a 10 m/s wind, and lin_h, its power of fuel bed depth about 2 ft. Forests and shrublands start from
    # Cruz and Alexander's 10 %, which they say doesn't hold for grass. Grass and timber litter's starts are guesses for the fit to move.
    "lin_GR": 0.20, "lin_GS": 0.15, "lin_SH": 0.10, "lin_TU": 0.08, "lin_TL": 0.05, "lin_SB": 0.05,
    "live_herb": 30.0, "live_woody": 60.0, "GR": 1.0, "GS": 1.0, "SH": 1.0, "TU": 1.0, "TL": 1.0, "SB": 1.0, "ORCHARD": 1.0,
    # A thin gap's share of its neighbouring fuel's rate. Read only when a fire is loaded with gaps on.
    "GAP": 1.0,
    # The flank fix, off unless set: FBP's shape curves in place of Alexander's (shape), a flank that never slows as the wind rises
    # or drops below the no-wind rate (flank), and backing at the no-wind rate (back). Each is on at 0.5 or more.
    "shape": 0.0, "flank": 0.0, "back": 0.0,
    # The conditioning experiment's three numbers, as published unless set: a factor on the surface fire's spread, a power of the
    # wind on the head's wind part, and a power that pulls fine dead moisture towards 6 % (docs/experiments.md).
    "rate": 1.0, "c_wind": 0.0, "m_pow": 1.0,
}
PARAMS = ("wind", "turn", "moist", "ulim", "lb", "lb_max", "crown_ros", "crown_init", "foliar", "ember_rate", "ember_dist", "ember_lat",
          "ember_delay", "ember_pign", "seed", "law", "lin_q", "lin_p", "wind_p", "hold_rate", "hold_t0", "hold_ramp", "hold_l", "hold_d", "hold_w", "hold_sd",
          "t_flame", "t_range", "t_ember", "t_nbr", "t_gap", "t_wind", "t_burn", "t_embers", "t_q", "t_yard", "shape", "flank", "back",
          "rate", "c_wind", "m_pow")


GPU_NEEDS = ("FlameLength runs on NVIDIA GPUs only: it needs a card of compute capability 8.0 or newer (the RTX 30 series and the A100 onwards), "
             "its driver, and the CUDA toolkit's compiler nvcc on the PATH at run time, because the engine is compiled on first use. "
             "There is no CPU path.")
MIN_CAPABILITY = 8.0  # the engine is compiled for sm_80


class GpuUnavailable(RuntimeError):
    """This machine can't build or run the engine. The message says what was missing and what the engine needs."""


def check_card() -> None:
    """Stop, in words, where every card here is known to be too old. A machine without nvidia-smi, or whose nvidia-smi doesn't report
    compute capability, is left for nvcc and the CUDA runtime to judge."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return
    r = subprocess.run([smi, "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True)
    caps = []
    for line in r.stdout.splitlines():
        try:
            caps.append(float(line))
        except ValueError:
            pass
    if r.returncode == 0 and caps and max(caps) < MIN_CAPABILITY:
        raise GpuUnavailable(f"The best GPU here has compute capability {max(caps):g}. {GPU_NEEDS}")


def build() -> Path:
    """Compile the engine if this source hasn't been. Each source has its own library, so a long fit keeps its engine while another is built."""
    src = HERE / "engine.cu"
    path = BUILD / f"libfirecore-{hashlib.sha256(src.read_bytes()).hexdigest()[:12]}.so"
    if not path.exists():
        if shutil.which("nvcc") is None:
            raise GpuUnavailable(f"The CUDA compiler nvcc isn't on the PATH, so the engine can't be compiled. {GPU_NEEDS}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            subprocess.run(["nvcc", "-O3", "-std=c++17", "--gpu-architecture=sm_80", "-shared", "-Xcompiler", "-fPIC", str(src), "-o", str(tmp)], check=True)
        except subprocess.CalledProcessError as e:
            raise GpuUnavailable(f"nvcc couldn't compile the engine (exit {e.returncode}); its own words are above. {GPU_NEEDS}") from e
        tmp.rename(path)
    return path


_lib = None


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        check_card()
        try:
            _lib = ctypes.CDLL(str(build()))
        except OSError as e:
            raise GpuUnavailable(f"The compiled engine wouldn't load ({e}). {GPU_NEEDS}") from e
        _lib.fc_load.restype = ctypes.c_void_p
        _lib.fc_ignition_chance.restype = ctypes.c_float
        _lib.fc_ignition_chance.argtypes = [ctypes.c_float, ctypes.c_float]
        assert _lib.fc_fuel_floats() == FIELDS, "fuels.py and engine.cu disagree on a table row"
        assert _lib.fc_param_floats() == len(PARAMS), "core.py and engine.cu disagree on the settings"
    return _lib


def _f(a: np.ndarray) -> ctypes.Array:
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


@dataclass
class Town:
    """A fire's buildings as a graph, sorted by cell."""

    cell: np.ndarray  # (n,) int: row x nx + column
    nbr: np.ndarray  # (n, 16) int: nearest neighbours within 100 m, -1 after the last
    gap: np.ndarray  # (n, 16): metres between their walls
    x: np.ndarray  # (n,): metres eastward
    y: np.ndarray  # (n,): metres northward


@dataclass
class FireArrays:
    """A fire's inputs on its grid. `codes` holds Scott and Burgan codes, plus ORCHARD for orchards, and 0 where nothing burns."""

    codes: np.ndarray  # (ny, nx) int
    sx: np.ndarray  # slope: rise per metre eastward and northward
    sy: np.ndarray
    waf: np.ndarray
    cbh: np.ndarray  # metres
    cbd: np.ndarray  # kilograms per cubic metre
    ch: np.ndarray  # metres
    u: np.ndarray  # (hours, wy, wx): 10 m wind along the grid's x and y, m/s
    v: np.ndarray
    m1: np.ndarray  # dead moisture, fractions
    m10: np.ndarray
    m100: np.ndarray
    t2: np.ndarray  # air, Celsius
    i0: int
    j0: int
    offset_s: float  # seconds from the weather's first hour to ignition
    cell: float = 30.0
    wcell: float = 300.0
    road: np.ndarray | None = None  # (ny, nx): metres to the nearest road; none means every cell is on one
    town: Town | None = None


class Loaded:
    """A fire on the GPU. Free it when done, or use it as a context manager."""

    def __init__(self, f: FireArrays, gaps: bool = False):
        """With `gaps`, thin strips of non-fuel are crossed at the setting's GAP share of the neighbouring fuel's rate (gap_codes)."""
        self.f = f
        codes = gap_codes(f.codes) if gaps else f.codes
        self.ncodes = np.unique(codes[codes > 0])
        lookup = np.zeros(self.ncodes.max() + 1 if len(self.ncodes) else 1, np.uint8)
        lookup[self.ncodes] = np.arange(1, len(self.ncodes) + 1)
        assert len(self.ncodes) < 255
        index = lookup[codes].astype(np.uint8)
        arr = {k: np.ascontiguousarray(getattr(f, k), np.float32) for k in ("sx", "sy", "waf", "cbh", "cbd", "ch", "u", "v", "m1", "m10", "m100", "t2")}
        ny, nx = f.codes.shape
        wh, wy, wx = arr["u"].shape
        road = np.zeros((ny, nx), np.float32) if f.road is None else np.ascontiguousarray(f.road, np.float32)
        self.h = lib().fc_load(ny, nx, ctypes.c_float(f.cell), ctypes.c_float(f.wcell), index.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                               *[_f(arr[k]) for k in ("sx", "sy", "waf", "cbh", "cbd", "ch")], wh, wy, wx,
                               *[_f(arr[k]) for k in ("u", "v", "m1", "m10", "m100", "t2")], _f(road))
        if not self.h:
            raise GpuUnavailable(f"The engine couldn't put the fire on the GPU; CUDA's own words are above. {GPU_NEEDS}")
        if f.town is not None:
            t = f.town
            cell, nbr = [np.ascontiguousarray(a, np.int32) for a in (t.cell, t.nbr)]
            gap, x, y = [np.ascontiguousarray(a, np.float32) for a in (t.gap, t.x, t.y)]
            ints = ctypes.POINTER(ctypes.c_int)
            if lib().fc_load_town(ctypes.c_void_p(self.h), len(cell), cell.ctypes.data_as(ints), nbr.ctypes.data_as(ints), _f(gap), _f(x), _f(y)):
                raise RuntimeError("could not load the town onto the GPU")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.free()

    def free(self):
        if self.h:
            lib().fc_free(ctypes.c_void_p(self.h))
            self.h = None

    def table(self, settings: list[dict]) -> np.ndarray:
        """The fuel table, per setting. Row 0 is unused, for cells that don't burn."""
        out = np.zeros((len(settings), len(self.ncodes) + 1, FIELDS), np.float32)
        for k, s in enumerate(settings):
            for n, code in enumerate(self.ncodes, 1):
                gap = code >= GAP_CODE
                orchard = ORCHARD <= code < GAP_CODE
                base = int(code - GAP_CODE) if gap else int(code - ORCHARD) if orchard else int(code)
                group = GROUPS.index("ORCHARD") if orchard else group_of(base)
                own = GROUPS[group_of(base)]
                factor = s["ORCHARD"] if orchard else s["GAP"] if gap else 1.0
                adj = s[own] * factor
                lin = s[f"lin_{own}"] * factor * (SCOTT_BURGAN[base].depth / 2.0) ** s["lin_h"]
                out[k, n] = row(SCOTT_BURGAN[base], group, adj, s["live_herb"] / 100, s["live_woody"] / 100, lin)
        return out

    def run(self, settings: list[dict], hours: float = 48.0, extra: bool = False, max_cells: int = 0) -> dict:
        """Arrival hours per setting: (settings, ny, nx), inf where fire never got, and with a town, each building's as Tb: (settings, buildings).
        `settings` are complete dicts (see full). A run that burns max_cells per setting on average stops there, leaving the rest unburned."""
        ny, nx = self.f.codes.shape
        m = len(settings)
        tbl = self.table(settings)
        par = np.zeros((m, len(PARAMS)), np.float32)
        for k, s in enumerate(settings):
            par[k] = [s[p] for p in PARAMS]
        T = np.empty((m, ny, nx), np.float32)
        ib = np.empty((m, ny, nx), np.float32) if extra else None
        landed = np.empty((m, ny, nx), np.int32) if extra else None
        Tb = None if self.f.town is None else np.empty((m, len(self.f.town.cell)), np.float32)
        stats = np.zeros(5, np.float32)
        code = lib().fc_run(ctypes.c_void_p(self.h), m, _f(tbl), tbl.shape[1], _f(par), int(self.f.i0), int(self.f.j0), ctypes.c_float(self.f.offset_s),
                            ctypes.c_float(hours * 3600), ctypes.c_longlong(max_cells), _f(T), _f(ib) if extra else None,
                            landed.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if extra else None, None if Tb is None else _f(Tb), _f(stats))
        if code:
            raise RuntimeError("the engine failed; see stderr")
        out = {"T": T / 3600, "steps": int(stats[0]), "cycles": int(stats[1]), "active": float(stats[2]), "seconds": float(stats[3]), "wall": float(stats[4])}
        if Tb is not None:
            out["Tb"] = Tb / 3600
        if extra:
            out["ib"], out["landed"] = ib, landed
        return out


def full(**over) -> dict:
    """A complete setting: the defaults, with these changed."""
    bad = set(over) - set(DEFAULTS)
    assert not bad, bad
    return {**DEFAULTS, **over}
