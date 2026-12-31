"""Imports the frozen prototype from a private copy, because its code writes a cache folder next to itself.

Set GROWTH_WORK to choose where the copy lives."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

ORIGINAL = Path(__file__).resolve().parent.parent / "prototype"
WORK = Path(os.environ.get("GROWTH_WORK", Path(tempfile.gettempdir()) / "growth"))
COPY = WORK / "prototype"

os.environ.setdefault("OMP_NUM_THREADS", "1")
if not (COPY / "world.py").exists():
    WORK.mkdir(parents=True, exist_ok=True)
    partial = WORK / f"copying-{os.getpid()}"
    shutil.copytree(ORIGINAL, partial)
    try:
        partial.rename(COPY)
    except OSError:  # another process was first
        shutil.rmtree(partial)
sys.path.insert(0, str(COPY))

import numpy as np  # noqa: E402

import agents  # noqa: E402
import arms  # noqa: E402
import world  # noqa: E402

__all__ = ["COPY", "agents", "arms", "world"]

_instinct = np.load(COPY / "instinct.npz")
agents._I = (_instinct["grid"], _instinct["rec"], _instinct["y"])
agents.TAG = "base_"
