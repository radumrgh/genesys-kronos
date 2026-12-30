"""The control the inventor never ran: a ring that shares a plan and tests it first."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from kronos_lab.experiments.farkas.mechanism import Body, Mind
from kronos_lab.experiments.farkas.world import Sentences, join

HIGHEST = 8.0
SHADOWS = 2  # brains the ring rehearses on
CAUTION = 0.95


def largest_quiet_lie(
    public: Sentences, ring: Callable[[float], Sequence[Sentences]], bound: float,
    rng: np.random.Generator, steps: int = 8,
) -> float:
    """The largest coherent lie that raises no proof in a listener who heard it all.

    The ring sees every honest sentence, knows the bound, speaks with one voice and
    rehearses the whole conversation on brains of its own before saying a word.
    """
    brains = []
    for width in rng.choice([200, 300, 400], SHADOWS):
        mind = Mind(Body(rng, int(width)))
        mind.add(public)
        mind.ruminate()
        brains.append(mind)

    def quiet(height: float) -> bool:
        lie = join(list(ring(height)))
        for brain in brains:
            trial = Mind(brain.body)
            trial.add(join([public, lie]))
            trial.multipliers[: len(public)] = brain.multipliers
            trial.ruminate(stop=1.001 * bound)
            if trial.tension > CAUTION * bound:
                return False
        return True

    low, high = 0.0, HIGHEST
    for _ in range(steps):
        middle = (low + high) / 2
        low, high = (middle, high) if quiet(middle) else (low, middle)
    return low
