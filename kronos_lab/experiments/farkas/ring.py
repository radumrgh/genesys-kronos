"""The control the inventor never ran: a ring that shares a plan and tests it first."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from kronos_lab.experiments.farkas.controls import RobustMind
from kronos_lab.experiments.farkas.mechanism import Body, Mind
from kronos_lab.experiments.farkas.world import Sentences, join

HIGHEST = 8.0
SHADOWS = 2  # brains the ring rehearses on
CAUTION = 0.95


class TensionEar:
    """A shadow listener who would raise a proof."""

    def __init__(self, body: Body, public: Sentences, bound: float) -> None:
        self.body, self.public, self.bound = body, public, bound
        self.before = Mind(body)
        self.before.add(public)
        self.before.ruminate()

    def quiet(self, lie: Sentences) -> bool:
        mind = Mind(self.body)
        mind.add(join([self.public, lie]))
        mind.multipliers[: len(self.public)] = self.before.multipliers
        mind.ruminate(stop=1.001 * self.bound)
        return mind.tension <= CAUTION * self.bound


class RegressionEar:
    """A shadow listener who would raise the alarm of the statistical control."""

    def __init__(self, body: Body, public: Sentences, ridge: float, threshold: float) -> None:
        self.body, self.public, self.ridge, self.threshold = body, public, ridge, threshold

    def quiet(self, lie: Sentences) -> bool:
        mind = RobustMind(self.body, -1, self.ridge)
        mind.add(join([self.public, lie]))
        mind.settle()
        return mind.alarm <= CAUTION * self.threshold


def largest_quiet_lie(
    ears: Sequence[TensionEar | RegressionEar], ring: Callable[[float], Sequence[Sentences]],
    steps: int = 8,
) -> float:
    """The largest coherent lie that alarms no listener who heard everything.

    The ring sees every honest sentence, knows the threshold, speaks with one voice
    and rehearses the whole conversation on brains of its own before saying a word.
    """
    low, high = 0.0, HIGHEST
    for _ in range(steps):
        middle = (low + high) / 2
        lie = join(list(ring(middle)))
        low, high = (middle, high) if all(e.quiet(lie) for e in ears) else (low, middle)
    return low


def shadow_bodies(rng: np.random.Generator) -> list[Body]:
    return [Body(rng, int(width)) for width in rng.choice([200, 300, 400], SHADOWS)]
