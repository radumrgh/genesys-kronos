"""Settings chosen by ``tune.py`` on seeds below 1000, with one budget for every arm.

The record of what was tried is in ``docs/lab/thick_present.md``.
"""

from __future__ import annotations

from .controls import Script
from .mechanism import Law
from .selves import Budding
from .train import Recipe

LAWS: dict[str, Law] = {
    "full": Law(
        sharpness=1.5, temperature=0.005, cohesion=0.5, trust=0.25, rate=1.0, awake=0.3, prior=0.08,
    ),
    "frozen_others": Law(
        sharpness=3.0, temperature=0.005, cohesion=0.0, trust=0.5, rate=1.0, awake=1.0, prior=0.15,
    ),
    "otherworld": Law(
        sharpness=1.5, temperature=0.01, cohesion=0.25, trust=0.0, rate=0.5, awake=0.3, prior=0.03,
    ),
    "uncoupled": Law(
        sharpness=3.0, temperature=0.005, cohesion=0.0, trust=0.5, rate=1.0, awake=1.0, prior=0.15,
    ),
    "one_self": Law(
        sharpness=3.0, temperature=0.04, cohesion=0.5, trust=0.5, rate=1.0, awake=1.0, prior=0.15,
    ),
    "reshuffled": Law(
        sharpness=2.0, temperature=0.005, cohesion=0.0, trust=0.0, rate=0.3, awake=1.0, prior=0.3,
    ),
    "never_descends": Law(
        sharpness=3.0, temperature=0.005, cohesion=0.0, trust=0.5, rate=1.0, awake=1.0, prior=0.15,
    ),
    "thin_6": Law(
        sharpness=1.5, temperature=0.005, cohesion=0.5, trust=0.25, rate=1.0, awake=0.3, prior=0.08,
    ),
    "thick_18": Law(
        sharpness=1.5, temperature=0.04, cohesion=0.5, trust=0.25, rate=0.3, awake=1.0, prior=0.15,
    ),
    "hand": Law(
        sharpness=3.0, temperature=0.005, cohesion=0.0, trust=0.5, rate=1.0, awake=1.0, prior=0.15,
    ),
    "place": Law(
        sharpness=1.5, temperature=0.005, cohesion=0.25, trust=0.5, rate=0.3, awake=0.6, prior=0.15,
    ),
    "told_by_the_living": Law(
        sharpness=2.0, temperature=0.01, cohesion=0.0, trust=0.25, rate=0.3, awake=1.0, prior=0.08,
    ),
    "two_selves": Law(
        sharpness=1.5, temperature=0.005, cohesion=0.25, trust=0.5, rate=0.3, awake=0.6, prior=0.15,
    ),
    "budding": Law(
        sharpness=1.5, temperature=0.005, cohesion=0.5, trust=0.25, rate=1.0, awake=0.3, prior=0.08,
    ),
}
RULE = Budding(bud=0.25, fuse=0.15, patience=6)
BEST_FIXED: dict[int, tuple[int, Law]] = {
    6: (1, Law(
        sharpness=1.5, temperature=0.005, cohesion=0.25, trust=0.5, rate=0.3, awake=0.6, prior=0.15,
    )),
    12: (4, Law(
        sharpness=2.0, temperature=0.01, cohesion=0.0, trust=0.25, rate=0.3, awake=1.0, prior=0.08,
    )),
    20: (3, Law(
        sharpness=1.5, temperature=0.04, cohesion=0.5, trust=0.25, rate=0.3, awake=1.0, prior=0.15,
    )),
}
SCRIPTS = {
    "known": Script(teams=2, choice="earliest", scout="team", compact=True),
    "hidden": Script(teams=2, choice="earliest", scout="spare", compact=True),
}
# About the same CPU time for both: nine minutes a replicate. The flat automaton sees more ticks.
RECIPES = {
    "tissue": Recipe(ticks=2400, window=20, step=3e-3),
    "flat": Recipe(ticks=3600, lesson=1, step=1e-2, helper=1.0, taught=1.0, shown=True),
}
