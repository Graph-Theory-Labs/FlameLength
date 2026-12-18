"""The data bundle: the 65 files the benchmark's runs read, archived on Zenodo, and the download behind `flamelength fetch`.

data/bundle.json lists every file with its size and SHA-256 checksum. Its rows are bench/data-manifest.csv's, carried in the package
so an installed copy can check what it downloads; a test keeps the two the same. The files sit in two Zenodo records, because the
road grids are under the ODbL and nothing else is:

    inputs   each fire's <fire>.npz and <fire>.dry.npz: CC BY 4.0 for the original work, each source's own terms for its layers
    roads    each fire's <fire>.road.npy, distances to the nearest OpenStreetMap road: ODbL 1.0

A file lands under the data root at its manifest path, fire-engine/inputs/<file>, and only once its size and checksum match. A file
already there with the right checksum isn't downloaded again.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from . import __version__

PACKAGED = Path(__file__).resolve().parent / "data" / "bundle.json"
URL = "https://zenodo.org/records/{record}/files/{name}?download=1"
AGENT = f"flamelength/{__version__}"
TRIES = 3
CHUNK = 1 << 20


def bundle() -> dict:
    """The records and the file list in data/bundle.json."""
    return json.loads(PACKAGED.read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def intact(path: Path, row: dict) -> bool:
    """Whether a file is there with the size and checksum the bundle lists for it."""
    return path.is_file() and path.stat().st_size == row["bytes"] and sha256(path) == row["sha256"]


def download(url: str, part: Path) -> tuple[int, str]:
    """Stream one file to `part`, and return its size and SHA-256."""
    h, size = hashlib.sha256(), 0
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=120) as r, open(part, "wb") as out:
        while chunk := r.read(CHUNK):
            out.write(chunk)
            h.update(chunk)
            size += len(chunk)
    return size, h.hexdigest()


def fetch(root: Path, fires: list[str] | None = None, check: bool = False, say: Callable[[str], None] = print) -> int:
    """Download the bundle's files for these fires (all of them by default) under `root`, or with `check` only check the ones there.

    Returns 0 when every file asked for is there and intact, 1 when any isn't.
    """
    b = bundle()
    rows = b["files"]
    if fires:
        known = sorted({r["fire"] for r in rows})
        unknown = [f for f in fires if f not in known]
        if unknown:
            raise SystemExit(f"flamelength: {', '.join(unknown)} isn't in the bundle. Its fires are: {', '.join(known)}")
        rows = [r for r in rows if r["fire"] in fires]
    records = b["records"]
    if not check and any(records[r["record"]]["zenodo"] is None for r in rows):
        raise SystemExit("flamelength: the data bundle isn't on Zenodo yet, so there is nothing to download. "
                         "bench/data-manifest.csv lists its files.")
    total = sum(r["bytes"] for r in rows)
    say(f"{len(rows)} files, {total / 1e9:.2f} GB, under {root}")
    if not check:
        used = sorted({r["record"] for r in rows})
        say("from Zenodo: " + ", ".join(f"{k} https://doi.org/{records[k]['doi']}" if records[k]["doi"] else
                                        f"{k} https://zenodo.org/records/{records[k]['zenodo']}" for k in used))
    have = got = 0
    bad: list[str] = []
    for r in rows:
        dest = root / r["path"]
        name = dest.name
        if intact(dest, r):
            have += 1
            continue
        if check:
            bad.append(name)
            say(f"  {name}: {'missing' if not dest.exists() else 'not the bundle file (size or checksum differs)'}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(name + ".part")
        url = URL.format(record=records[r["record"]]["zenodo"], name=name)
        why = ""
        for attempt in range(1, TRIES + 1):
            try:
                size, digest = download(url, part)
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                why = f"download failed: {e}"
            else:
                if size == r["bytes"] and digest == r["sha256"]:
                    os.replace(part, dest)
                    break
                why = f"got {size:,} bytes with SHA-256 {digest[:12]}..., not {r['bytes']:,} bytes with {r['sha256'][:12]}..."
            part.unlink(missing_ok=True)
            if attempt < TRIES:
                time.sleep(2 * attempt)
        else:
            bad.append(name)
            say(f"  {name}: {why} ({TRIES} tries)")
            continue
        got += 1
        say(f"  {name}  {r['bytes'] / 1e6:6.1f} MB")
    say(f"{got} downloaded, {have} already there" + (f", {len(bad)} {'not intact' if check else 'failed'}: {', '.join(bad)}" if bad else
                                                       ", every file intact"))
    return 1 if bad else 0
