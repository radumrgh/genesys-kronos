"""The only door to the frozen prototype in ``docs/world/prototype``. Nothing is copied.

The prototype's files import each other by bare names (``world``, ``agents``) and write a
cache next to themselves. Both are contained here: the names are removed again after loading,
and everything the prototype writes goes to a temporary folder that disappears with the process.
"""

from __future__ import annotations

import importlib
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from village_sim.rng import stable_seed

PROTOTYPE = Path(__file__).resolve().parents[3] / "docs" / "world" / "prototype"
_NAMES = ("world", "agents", "sharednet", "rivals_attack", "told_physics", "arms", "go",
          "principles")
STAGE = "base"


def valley_of(seed: int) -> int:
    """The valley behind a lab seed. Craft was tuned on small numbers, so none is used."""
    return stable_seed("craft", "principles", seed)


@lru_cache(maxsize=1)
def prototype() -> SimpleNamespace:
    """The prototype's modules by name, plus ``config``, the frozen world."""
    path, modules, no_bytecode = list(sys.path), {}, sys.dont_write_bytecode
    hidden = {name: sys.modules.pop(name) for name in _NAMES if name in sys.modules}
    sys.path.insert(0, str(PROTOTYPE))
    sys.dont_write_bytecode = True
    try:
        for name in _NAMES:
            modules[name] = importlib.import_module(name)
    finally:
        for name in _NAMES:
            sys.modules.pop(name, None)
        sys.modules.update(hidden)
        sys.path[:] = path
        sys.dont_write_bytecode = no_bytecode
    agents = modules["agents"]
    with np.load(PROTOTYPE / "instinct.npz") as inborn:
        agents._I = (inborn["grid"], inborn["rec"], inborn["y"])
    folder = tempfile.TemporaryDirectory(prefix="craft-")
    agents.HERE, agents.TAG = folder.name, f"{STAGE}_"
    config = modules["world"].Cfg(**modules["arms"].STAGE[STAGE])
    return SimpleNamespace(**modules, config=config, folder=folder)
