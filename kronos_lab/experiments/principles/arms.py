"""Every arm as a function of (seed, scale). An arm is ``KIND`` or ``KIND@LESSON``.

The lesson is ``village15000`` unless it is named. Rivals and references of the prototype
(``rule``, ``watch``) get no lesson.
"""

from __future__ import annotations

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from kronos_lab.experiments.principles import controls, learners, planner, recipes, valley

FOLDER = Path(__file__).parent
UNPREPARED = ("recurrent", "features", "regimes", "neighbours")  # may become the contender
HINTED = ("small_state", "form_only")
LESSON = "village15000"
SMOKE_TICKS, SMOKE_STEPS = 600, 10


def best_of(trials: list[dict]) -> tuple[dict, tuple[float, int] | None]:
    """The best trial that was run on all seeds: settings, and (caution, reach)."""
    seeds = max(len(trial["rows"]) for trial in trials)
    best = max((t for t in trials if len(t["rows"]) == seeds), key=lambda trial: trial["score"])
    if best["guard"] == "none":
        return best["settings"], None
    caution, reach = best["guard"].split(",")
    return best["settings"], (float(caution), int(reach))


@lru_cache(maxsize=None)
def chosen(kind: str) -> tuple[dict, tuple[float, int] | None]:
    return best_of(json.loads((FOLDER / "tuning" / f"{kind}.json").read_text("utf-8"))["trials"])


def plan_of(kind: str, lesson: valley.Lesson, seed: int, scale: str = "full") -> valley.Plan:
    """What villagers do who were given this lesson and learn in this way."""
    if kind == "told":
        if scale == "smoke":
            return controls.told_plan(valley.physics(seed))
        return controls.told_plan(controls.told_fit(lesson, seed))
    heap = valley.heap(lesson)
    settings, guard = chosen(kind)
    if kind == "recipes":
        return controls.recipe_book(heap, settings)
    if scale == "smoke" and "steps" in settings:
        settings = {**settings, "steps": SMOKE_STEPS}
    learner = learners.LEARNERS[kind](heap, seed, settings)
    return planner.planner(learner, heap, *guard)


def fingerprint(*folders: Path) -> str:
    """Changes with every source file and every tuned setting a result depends on."""
    digest = hashlib.sha256()
    for path in sorted(p for folder in (FOLDER, *folders) for p in folder.rglob("*")
                       if p.suffix in (".py", ".npz") or p.parent.name == "tuning"):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()[:12]


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    """Pure. If ``PRINCIPLES_CACHE`` is set, a finished run of the same code is read back, so that
    a full run can be spread over processes (``spread.py``)."""
    if scale == "smoke":
        return live(arm, seed, scale)
    return valley.cached(f"run-{fingerprint()}-{arm}-{seed}", lambda: live(arm, seed, scale))


def live(arm: str, seed: int, scale: str) -> dict[str, float]:
    started = time.process_time()
    ticks = SMOKE_TICKS if scale == "smoke" else valley.TICKS
    kind, _, source = arm.partition("@")
    if kind in ("rule", "watch"):
        out = valley.village(kind, seed, ticks)
    elif kind == "truth":
        out = valley.village_with(controls.told_plan(valley.physics(seed)), seed, ticks)
    else:
        lesson = valley.lesson(seed, source or LESSON)
        eaten = np.unique(recipes.number(lesson.recipe))
        out = valley.village_with(plan_of(kind, lesson, seed, scale), seed, ticks, eaten)
        out["pots"] = float(len(lesson.food))
    out["cpu"] = time.process_time() - started
    return out
