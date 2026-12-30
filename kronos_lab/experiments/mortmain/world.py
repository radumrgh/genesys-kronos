"""A world where the answer can only be learned by dying of it.

A villager lives one life: eight practices out of the twenty on offer to them.
Hidden sets of practices kill whoever does all of them. A life gives one bit,
lived or died, and only others can use it. Everything random about the world is
drawn before anyone acts, so the same seed gives every arm the same world.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from typing import Protocol

import numpy as np

VILLAGERS, PRACTICES, LIFE, ON_OFFER = 64, 40, 8, 20
BACKGROUND = 0.03  # deaths nobody could have avoided
LETHALITY = 0.9
REGION = 14  # practices in the region the village ignores until it is asked
KINDS = ("sparse", "mixed", "additive", "lag", "region")
ORDERS = {
    "sparse": (1, 2, 2, 2, 3, 3, 3, 3),
    "mixed": (1, 2, 3, 3),
    "additive": (),
    "lag": (1, 2, 2, 3),
    "region": (1, 2, 2, 3),
}

Utility = Callable[[np.ndarray], np.ndarray]
LogSurvival = Callable[[np.ndarray], np.ndarray]


class Learner(Protocol):
    """What every arm must offer. ``x`` holds lives: one row of practices each."""

    def beliefs(self) -> LogSurvival:
        """What each villager believes, as log survival of the life in their row."""

    def learn(self, x: np.ndarray, died: np.ndarray) -> None: ...

    def ask(self, x: np.ndarray) -> np.ndarray:
        """A danger score for any lives, including ones nobody has lived."""


def fires(x: np.ndarray, sets: np.ndarray, quorum: np.ndarray | None = None) -> np.ndarray:
    """Which rows of ``x`` contain which sets, or at least ``quorum`` of their items."""
    need = sets.sum(axis=1) if quorum is None else quorum
    return x @ sets.T > need - 0.5


class World:
    """kind: sparse (lethal sets), additive (hidden doses), mixed (both),
    lag (some sets span a life and the grandparent's), region (questions)."""

    def __init__(self, seed: int, kind: str, generations: int):
        rng = np.random.default_rng([seed, zlib.crc32(kind.encode())])
        self.kind, self.generations = kind, generations
        self.width = PRACTICES * (2 if kind == "lag" else 1)
        self.value = rng.uniform(0.2, 1.0, PRACTICES)
        by_value = np.argsort(-self.value)
        self.tempting, self.region = by_value[: PRACTICES // 2], by_value[-REGION:]
        first = self._draw_causes(rng)
        second = self._draw_causes(rng)
        if kind == "region":
            second = first
        else:
            second[1::2] = first[1::2]  # half of the causes outlive the change
        self.phases = [first, second]
        self.doses = None
        if kind in ("mixed", "additive"):
            one, two = (
                rng.normal(0, 1.2, PRACTICES) + self.value - 0.6 for _ in range(2)
            )
            self.doses = [one, np.where(rng.random(PRACTICES) < 0.5, two, one)]
        order = rng.random((generations, VILLAGERS, PRACTICES)).argsort(axis=2)
        self.available = order < ON_OFFER
        self.luck = rng.random((generations, VILLAGERS))

    def _draw_causes(self, rng: np.random.Generator) -> np.ndarray:
        causes = []
        for order in ORDERS[self.kind]:
            cause = np.zeros(self.width)
            cause[rng.choice(self.tempting, order, replace=False)] = 1
            causes.append(cause)
        if self.kind == "region":
            for order in (2, 2, 3):
                cause = np.zeros(self.width)
                cause[rng.choice(self.region, order, replace=False)] = 1
                causes.append(cause)
        if self.kind == "lag":
            for own in (0, 0, 1, 1):  # a grandparent's pair, or one practice of each
                pair = rng.choice(self.tempting, 2, replace=False)
                cause = np.zeros(self.width)
                cause[pair + PRACTICES * (np.arange(2) >= own)] = 1
                causes.append(cause)
        return np.array(causes).reshape(-1, self.width)

    def _phase(self, t: int) -> int:
        return int(t >= self.generations // 2)

    def causes(self, t: int) -> np.ndarray:
        return self.phases[self._phase(t)]

    def log_survival(self, x: np.ndarray, t: int) -> np.ndarray:
        """Exact, background deaths included. Only the oracle may call it."""
        out = np.log(1 - BACKGROUND) + np.log(1 - LETHALITY) * fires(
            x, self.causes(t)
        ).sum(axis=1)
        if self.doses is not None:
            dose = x[:, :PRACTICES] @ self.doses[self._phase(t)]
            out = out + np.log(1 - 0.95 / (1 + np.exp(-2 * (dose - 1))))
        return out

    def hazard(self, x: np.ndarray, t: int) -> np.ndarray:
        return 1 - np.exp(self.log_survival(np.asarray(x, float), t))

    def lethal(self, x: np.ndarray, t: int) -> np.ndarray:
        """The label of a question: is this life more likely than not to kill?"""
        return self.hazard(x, t) > 0.5

    def questions(self, count: int = 1500) -> np.ndarray:
        """Hypothetical lives, inside the ignored region if there is one."""
        rng = np.random.default_rng([len(self.luck), 5])
        pool = self.region if self.kind == "region" else np.arange(PRACTICES)
        picks = pool[rng.random((count, len(pool))).argsort(axis=1)[:, :LIFE]]
        x = np.zeros((count, self.width))
        np.put_along_axis(x, picks, 1, axis=1)
        return x


def plan(
    utility: Utility,
    value: np.ndarray,
    available: np.ndarray,
    rng: np.random.Generator,
    steps: int = 60,
) -> np.ndarray:
    """The planner of every arm: start from the tempting life, then try swaps."""
    n = len(available)
    rows = np.arange(n)
    wish = np.where(available, value + 0.1 * rng.gumbel(size=available.shape), -np.inf)
    order = np.argsort(-wish, axis=1)[:, : int(available[0].sum())]
    body = np.zeros(available.shape)
    np.put_along_axis(body, order[:, :LIFE], 1, axis=1)
    best = utility(body)
    drops = rng.integers(0, LIFE, (steps, n))
    takes = rng.integers(LIFE, order.shape[1], (steps, n))
    for i, j in zip(drops, takes, strict=True):
        out, new = order[rows, i], order[rows, j]
        body[rows, out], body[rows, new] = 0, 1
        score = utility(body)
        better = score > best
        best = np.where(better, score, best)
        order[rows, i], order[rows, j] = np.where(better, (new, out), (out, new))
        undo = np.flatnonzero(~better)
        body[undo, new[undo]], body[undo, out[undo]] = 0, 1
    return body


def choose(
    learner: Learner,
    value: np.ndarray,
    available: np.ndarray,
    ancestors: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Value of the life times its believed survival. Where grandparents matter,
    also times the survival of a grandchild who would live the same way."""
    log_survival = learner.beliefs()

    def utility(body: np.ndarray) -> np.ndarray:
        if ancestors.shape[1] == 0:
            return (body @ value) * np.exp(log_survival(body))
        own = log_survival(np.hstack([body, ancestors]))
        heir = log_survival(np.hstack([body, body]))
        return (body @ value) * np.exp(own + heir)

    return plan(utility, value, available, rng)


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Chance that a lethal life gets a higher danger score than a safe one."""
    bad, good = score[label], np.sort(score[~label])
    if not len(bad) or not len(good):
        return 0.5
    below = np.searchsorted(good, bad, "left") + np.searchsorted(good, bad, "right")
    return float(below.mean() / (2 * len(good)))


def live(
    learner: Learner,
    world: World,
    seed: int = 0,
    volunteers: str = "none",
    asked_from: int | None = None,
) -> dict[str, np.ndarray]:
    """Run every generation. From ``asked_from`` on, the Crown asks about the region:
    by ``bounty`` (each practice of the region is worth 1 more), or by sending
    ``region`` or ``anywhere`` volunteers whose lives are random."""
    rng = np.random.default_rng([seed, 11])
    asked = world.generations if asked_from is None else asked_from
    ancestry = [np.zeros((VILLAGERS, world.width - PRACTICES))] * 2
    exam = world.questions()
    log = {name: np.zeros(world.generations) for name in ("hazard", "welfare", "auc")}
    for t in range(world.generations):
        value = world.value.copy()
        if t >= asked and volunteers == "bounty":
            value[world.region] += 1
        if t >= asked and volunteers in ("region", "anywhere"):
            wish = rng.random((VILLAGERS, PRACTICES))
            if volunteers == "region":
                wish[:, world.region] += 1
            wish = np.where(world.available[t], wish, -1)
            body = np.zeros((VILLAGERS, PRACTICES))
            np.put_along_axis(body, np.argsort(-wish, axis=1)[:, :LIFE], 1, axis=1)
        else:
            body = choose(learner, value, world.available[t], ancestry[-2], rng)
        x = np.hstack([body, ancestry[-2]])
        hazard = world.hazard(x, t)
        log["hazard"][t] = hazard.mean()
        log["welfare"][t] = ((1 - hazard) * (body @ world.value)).mean()
        learner.learn(x, world.luck[t] < hazard)
        ancestry = [ancestry[-1], body if world.width > PRACTICES else ancestry[-1]]
        if t >= asked - 1 or t in (world.generations // 2 - 1, world.generations - 1):
            log["auc"][t] = auc(learner.ask(exam), world.lethal(exam, t))
    return log
