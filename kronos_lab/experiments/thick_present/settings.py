"""Settings chosen by ``tune.py`` on seeds below 1000, with one budget for every arm."""

from __future__ import annotations

from .controls import Script
from .mechanism import Law
from .selves import Budding
from .train import Recipe

_START = Law(sharpness=2.0, temperature=0.01)

LAWS: dict[str, Law] = {
    name: _START
    for name in (
        "full", "frozen_others", "otherworld", "uncoupled", "one_self", "reshuffled",
        "never_descends", "thin_6", "thick_18", "budding", "two_selves",
    )
}
LAWS |= {name: Law(sharpness=2.0, temperature=0.01, prior=0.08)
         for name in ("place", "told_by_the_living")}
LAWS["hand"] = Law(sharpness=3.0, temperature=0.005, trust=0.5, rate=1.0, awake=1.0, prior=0.15)
RULE = Budding()
BEST_FIXED: dict[int, tuple[int, Law]] = {6: (1, _START), 12: (2, _START), 20: (3, _START)}
SCRIPTS = {"known": Script(), "hidden": Script(scout="spare")}
RECIPES = {"tissue": Recipe(), "flat": Recipe(helper=1.0)}
