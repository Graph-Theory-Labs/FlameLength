"""What the tests need that a plain machine lacks.

A test marked `gpu` needs an NVIDIA GPU and the CUDA compiler nvcc, and is skipped here on a machine without them. A test marked
`data` needs the fire data under FLAMELENGTH_DATA, and skips itself where what it reads is missing. `pytest -m "not gpu and not
data"` runs the rest, which need neither.
"""

import shutil

import pytest


def pytest_collection_modifyitems(config, items):
    if shutil.which("nvidia-smi") is None or shutil.which("nvcc") is None:
        skip = pytest.mark.skip(reason="no NVIDIA GPU with nvcc here")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip)
