"""The inborn mind with three lessons and with none, next to arms of ``principles``."""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from kronos_lab.experiments.principles import arms as unprepared
from kronos_lab.experiments.principles import planner, recipes, valley
from kronos_lab.experiments.principles_inborn.mechanism import Inborn, Newborn

FOLDER = Path(__file__).parent


@lru_cache(maxsize=1)
def chosen() -> tuple[dict, tuple[float, int]]:
    trials = json.loads((FOLDER / "tuning" / "inborn.json").read_text("utf-8"))["trials"]
    return unprepared.best_of(trials)


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    if arm.partition("@")[0] not in ("inborn", "newborn"):
        return unprepared.run(arm, seed, scale)
    if scale == "smoke":
        return live(arm, seed, scale)
    name = f"run-{unprepared.fingerprint(FOLDER)}-{arm}-{seed}"
    return valley.cached(name, lambda: live(arm, seed, scale))


def live(arm: str, seed: int, scale: str) -> dict[str, float]:
    kind, _, source = arm.partition("@")
    started = time.process_time()
    ticks = unprepared.SMOKE_TICKS if scale == "smoke" else valley.TICKS
    lesson = valley.lesson(seed, source or unprepared.LESSON)
    heap, (settings, guard) = valley.heap(lesson), chosen()
    if kind == "newborn":
        plan = planner.planner(Newborn(), heap, 0.0, planner.EVERYTHING if scale == "full" else 0)
        out = valley.village_with(plan, seed, ticks)
    else:
        if scale == "smoke":
            settings = {**settings, "steps": unprepared.SMOKE_STEPS}
        plan = planner.planner(Inborn(heap, seed, settings), heap, *guard)
        out = valley.village_with(plan, seed, ticks, np.unique(recipes.number(lesson.recipe)))
        out["pots"] = float(len(lesson.food))
    out["cpu"] = time.process_time() - started
    return out
