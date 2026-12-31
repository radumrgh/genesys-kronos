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
CONTENDER = "neighbours"  # by the rule in power.py, from tuning/second.json
UNPREPARED = ("neighbours", "recurrent", "features", "regimes")
HINTED = ("small_state", "form_only")  # told part of the form; told the form without the numbers
ARMS = ("rule", "watch", "truth", "told", "told_careful", "recipes", "recipes@life", CONTENDER,
        f"{CONTENDER}@village1500", f"{CONTENDER}@life", *UNPREPARED[1:], *HINTED)
LESSON = "village15000"
SMOKE_TICKS, SMOKE_STEPS = 600, 10


def read_guard(name: str) -> tuple | None:
    """"caution,reach" or "caution,reach,book" as numbers and whether the book is used."""
    if name == "none":
        return None
    caution, reach, *book = name.split(",")
    return float(caution), int(reach), bool(book)


def best_of(trials: list[dict]) -> tuple[dict, tuple | None]:
    """The best trial that was run on all seeds: settings and guard."""
    seeds = max(len(trial["rows"]) for trial in trials)
    best = max((t for t in trials if len(t["rows"]) == seeds), key=lambda trial: trial["score"])
    return best["settings"], read_guard(best["guard"])


@lru_cache(maxsize=None)
def chosen(kind: str) -> tuple[dict, tuple | None]:
    """From the second search if the learner was in it, else from the first."""
    second = json.loads((FOLDER / "tuning" / "second.json").read_text("utf-8"))
    if kind in second:
        return second[kind]["settings"], read_guard(second[kind]["guard"])
    return best_of(json.loads((FOLDER / "tuning" / f"{kind}.json").read_text("utf-8"))["trials"])


def plan_of(kind: str, lesson: valley.Lesson, seed: int, scale: str = "full") -> valley.Plan:
    """What villagers do who were given this lesson and learn in this way."""
    heap = valley.heap(lesson)
    if kind in ("told", "told_careful"):
        physics = valley.physics(seed) if scale == "smoke" else _told(lesson, seed)
        return (controls.told_plan(physics) if kind == "told"
                else controls.told_but_careful(physics, heap))
    settings, guard = chosen(kind)
    if kind == "recipes":
        return controls.recipe_book(heap, settings)
    if scale == "smoke" and "steps" in settings:
        settings = {**settings, "steps": SMOKE_STEPS}
    learner = learners.LEARNERS[kind](heap, seed, settings)
    return guarded(learner, heap, guard)


def guarded(learner, heap: valley.Heap, guard: tuple) -> valley.Plan:
    caution, reach, with_book = guard
    if with_book:
        learner = controls.WithBook(learner, controls.Book(heap, chosen("recipes")[0]))
    return planner.planner(learner, heap, caution, reach)


_LAST: dict = {}


def _told(lesson: valley.Lesson, seed: int):
    """The fit is slow and two arms use it, so the last one is kept."""
    key = (seed, len(lesson.food), int(lesson.pit[0]), float(lesson.food.sum()))
    if key not in _LAST:
        _LAST.clear()
        _LAST[key] = controls.told_fit(lesson, seed)
    return _LAST[key]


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
