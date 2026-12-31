"""From what a learner promises for every recipe to the one that is cooked.

The best of 271,453 guesses is nearly always a guess that is too high. Two guards, both
settings of the search and not of the world:

``caution``  each promise is lowered by so many standard deviations between the members of the
             ensemble;
``reach``    only recipes within so many changes of one that somebody really ate may be chosen
             (9 means all recipes).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

from kronos_lab.experiments.principles import recipes
from kronos_lab.experiments.principles.valley import Heap, Plan

EVERYTHING = 9


def candidates(heap: Heap, reach: int) -> np.ndarray:
    if reach >= EVERYTHING:
        return np.arange(recipes.COUNT)
    return recipes.within(np.unique(recipes.number(heap.recipe)), reach)


def planner(learner, heap: Heap, caution: float, reach: int) -> Plan:
    return planners(learner, heap, [(caution, reach)])[caution, reach]


def planners(learner, heap: Heap, guards: Iterable[tuple[float, int]],
             rows: np.ndarray | None = None) -> dict[tuple, Plan]:
    """One plan for each (caution, reach). Together they ask the learner once for each look."""
    guards = list(guards)
    if rows is None:
        rows = candidates(heap, max(reach for _, reach in guards))
    ticks = torch.tensor(recipes.ticks()[rows])
    allowed = {reach: torch.tensor(np.isin(rows, candidates(heap, reach)))
               for reach in {reach for _, reach in guards}}
    known: dict[tuple, dict] = {}

    def choose(look):
        food = learner.promises(look, rows)
        mean, spread = food.mean(0), food.std(0) if len(food) > 1 else torch.zeros(len(rows))
        chosen = {}
        for caution, reach in guards:
            safe = mean - caution * spread
            best = int(torch.where(allowed[reach], safe / ticks, -torch.inf).argmax())
            chosen[caution, reach] = recipes.table()[rows[best]], float(safe[best])
        return chosen

    def plan_with(guard):
        def plan(look):
            key = tuple(np.asarray(look).tolist())
            if key not in known:
                known[key] = choose(look)
            return known[key][guard]
        return plan

    return {guard: plan_with(guard) for guard in guards}
