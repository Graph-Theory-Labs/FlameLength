"""A fire's inputs packed for the browser's copy of the core (firecore.wgsl), at the stock settings.

    python -m flamelength.demo <fire> [<fire> ...]
    python -m flamelength.demo --models <fire> [<fire> ...]     only sim.json's fitted models, from its own codes; sim.bin is left

Each fire's files go under fire-engine/demo/ui/sim/<fire>/ in the data root: sim.json and sim.bin, below. The browser's core is
Rothermel and Scott and Burgan's fuels as published, Van Wagner and Cruz's crown fire, and Sardoy's embers, at the middle-of-the-road
settings in core.DEFAULTS with embers on, and with the physics fixes the fits ran on, each at its published or untuned value: thin
gaps crossed at the neighbouring fuel's full rate (core.gap_codes, GAP 1), FBP's shape curves with the flank guard, and backing at
the no-wind rate. It has no holding, no town and none of the conditioning, so the stock settings leave those off. The inputs are
LANDFIRE's fuels and canopy, slope from LANDFIRE's elevation, HRRR's hourly weather and gridMET's 100-hour moisture, as inputs.py
builds them. STOCK is the demo's setting, not a fitted one.

sim.json's `models` holds the fitted settings a visitor can pick instead: fit5's two spread laws (settings.py), each fire under the
pick made without its own windstorm, as its fuel table and settings. They were fitted with holding on, and the browser's core has
none, so they run without it and reach further than their stored scores do. Nothing else of theirs is left out: they have no town,
and their conditioning is as published.

sim.bin, little-endian and planar, in this order:
    fuel     uint8 per cell: the row of sim.json's `fuels`, 0 where nothing burns
    sx sy waf cbh cbd ch    float16 per cell, as FireArrays holds them
    u v m1 m10 m100 t2      float16 per hour and weather cell, likewise
    maps     per mapped perimeter in sim.json's `maps`, the burned cells as bits (numpy's packbits, row by row)
"""

from __future__ import annotations

import gzip
import json
import sys
from types import SimpleNamespace

import numpy as np

from .common import ENGINE
from .core import DEFAULTS, PARAMS, Loaded, full, gap_codes
from .inputs import load
from .settings import setting

UI = ENGINE / "demo" / "ui"
OUT = UI / "sim"
# the settings the browser's core reads, in its Params order: the core's own before holding and the town, then the flank fix's switches
FIXES = ("shape", "flank", "back")
CORE = PARAMS[: PARAMS.index("hold_rate")] + FIXES
STOCK = full(ember_rate=5.0, **{k: 1.0 for k in FIXES})
GAPS = True  # thin gaps are fuel at the stock GAP of 1, so a check against the CUDA core loads the fire with gaps on
CELLS = ("sx", "sy", "waf", "cbh", "cbd", "ch")
WEATHER = ("u", "v", "m1", "m10", "m100", "t2")
# the fitted models a visitor can pick, by the name the page knows them by, and the spread law of fit5's that each is
FITTED = {"fit5-wind": "wind", "fit5-rothermel": "rothermel"}


def rows(table: np.ndarray) -> list[list[float]]:
    return [[round(float(v), 7) for v in r] for r in table]


def models(fire: str, ncodes: np.ndarray) -> dict:
    """Each fitted model's fuel table and settings for this fire, and the pick it came from."""
    out = {}
    for name, law in FITTED.items():
        s, where = setting(law, fire)
        # the browser's core can't hold a fire, run a town or condition the spread
        assert s["t_flame"] == s["t_ember"] == s["t_nbr"] == 0, (name, "town")
        assert s["rate"] == 1.0 and s["c_wind"] == 0.0 and s["m_pow"] == 1.0, (name, "conditioning")
        s = {**s, "hold_rate": 0.0}
        table = Loaded.table(SimpleNamespace(ncodes=ncodes), [s])[0]
        out[name] = {"pick": where + ", without holding", "fuels": rows(table), "stock": [float(s[k]) for k in CORE]}
    return out


def add_models(fire: str) -> None:
    """The fitted models into a fire's sim.json as it stands, from the codes it already has."""
    path = OUT / fire / "sim.json"
    meta = json.loads(path.read_text())
    assert meta["params"] == list(CORE), "sim.json's settings aren't in this core's order"
    ncodes = np.array(meta["codes"])
    # the stock table from these codes must be the one already there, or the codes and table have drifted apart
    assert np.allclose(rows(Loaded.table(SimpleNamespace(ncodes=ncodes), [STOCK])[0]), meta["fuels"], atol=1e-6)
    meta["models"] = models(fire, ncodes)
    path.write_text(json.dumps(meta, separators=(",", ":")))
    print(fire, "models:", ", ".join(f"{k} ({v['pick']})" for k, v in meta["models"].items()), flush=True)


def quantized(fire: str):
    """The fire's arrays as the browser gets them, back in float32: what a check against the CUDA core should run on."""
    f, maps = load(fire)
    for k in CELLS + WEATHER:
        setattr(f, k, getattr(f, k).astype(np.float16).astype(np.float32))
    return f, maps


def write(fire: str) -> None:
    f, maps = load(fire)
    codes = gap_codes(f.codes) if GAPS else f.codes
    ncodes = np.unique(codes[codes > 0])
    assert len(ncodes) < 255
    lookup = np.zeros(ncodes.max() + 1, np.uint8)
    lookup[ncodes] = np.arange(1, len(ncodes) + 1)
    index = lookup[codes].astype(np.uint8)
    table = Loaded.table(SimpleNamespace(ncodes=ncodes), [STOCK])[0]  # needs only the codes, not the GPU
    ny, nx = f.codes.shape
    wh, wy, wx = f.u.shape
    planes = [index.tobytes()] + [np.ascontiguousarray(getattr(f, k), np.float16).tobytes() for k in CELLS + WEATHER]
    planes += [np.packbits(m.ravel()).tobytes() for _, m in maps]
    dest = OUT / fire
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "sim.bin").write_bytes(gzip.compress(b"".join(planes), 6))
    meta = {
        "fire": fire, "ny": ny, "nx": nx, "cell": f.cell, "wcell": f.wcell, "wh": wh, "wy": wy, "wx": wx, "offset_s": f.offset_s,
        "i0": f.i0, "j0": f.j0, "codes": [int(c) for c in ncodes],
        "fuels": rows(table),
        "params": CORE, "stock": [float(STOCK[k]) for k in CORE],
        "cells": ["fuel", *CELLS], "weather": list(WEATHER), "maps": [round(float(h), 4) for h, _ in maps],
        "models": models(fire, ncodes),
    }
    (dest / "sim.json").write_text(json.dumps(meta, separators=(",", ":")))
    print(fire, f"{ny}x{nx} cells, {wh}x{wy}x{wx} weather, {len(ncodes)} fuels, {(dest / 'sim.bin').stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    assert DEFAULTS["hold_rate"] == 0 and DEFAULTS["t_flame"] == DEFAULTS["t_ember"] == DEFAULTS["t_nbr"] == 0
    # the browser's core leaves out the conditioning and reads gaps as plain fuel, so these must be as published
    assert DEFAULTS["GAP"] == 1.0 and DEFAULTS["rate"] == 1.0 and DEFAULTS["c_wind"] == 0.0 and DEFAULTS["m_pow"] == 1.0
    only_models = "--models" in sys.argv[1:]
    for fire in (a for a in sys.argv[1:] if a != "--models"):
        add_models(fire) if only_models else write(fire)
