"""FlameLength: a wildfire-spread engine for NVIDIA GPUs, with its scorer, its fitting and its input code.

The engine is engine.cu, a narrow-band level set written from the published work, and core.py drives it. cli.py is the `flamelength`
command, which runs one fire or re-scores the fires that have stored scores. The other modules are the research scripts the engine
was fitted and tested with, each run as `python -m flamelength.<module>`. common.py says where the data lives.
"""

__version__ = "0.1.0"
