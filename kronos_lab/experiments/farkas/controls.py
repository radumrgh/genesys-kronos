"""Controls: ordinary statistics, shared weights, and a rule of a few lines."""

from __future__ import annotations

import numpy as np

from kronos_lab.experiments.farkas.mechanism import Body, FarkasMind, Juror, Ledger, Mind
from kronos_lab.experiments.farkas.world import Sentences, Society, join

ROUNDS = 10  # of reweighting
QUOTE = 13  # as many sentences as the inventor's proofs quoted on average


class RobustMind(Juror, Ledger):
    """Speaker-reweighted ridge regression with an alarm calibrated on honest villages.

    It does everything a Farkas mind does with the same information: alarm, quote
    its evidence to others, choose what to measure, convict, refit. Only the
    statistics are ordinary. An infinite ``scale`` makes it plain ridge regression.
    """

    def __init__(
        self, body: Body, me: int, ridge: float, scale: float = np.inf,
        threshold: float = np.inf,
    ) -> None:
        Ledger.__init__(self, body)
        Juror.__init__(self, me)
        self.ridge, self.scale, self.threshold = ridge, scale, threshold
        self.alarm = 0.0
        self._weights = np.zeros(body.width)
        self._excess = np.zeros(0)

    def _fit(self, held: np.ndarray, trust: np.ndarray) -> np.ndarray:
        gram = self.gram[np.ix_(held, held)]
        alpha = np.linalg.solve(gram + np.diag(self.ridge / trust), self.said.b[held])
        self._weights = alpha @ self.rows[held]
        return np.maximum(np.abs(gram @ alpha - self.said.b[held]) - self.said.eps[held], 0.0)

    def settle(self) -> None:
        held = np.flatnonzero(self.held)
        speakers, voice = np.unique(self.said.author[held], return_inverse=True)
        count = np.bincount(voice)
        excess = self._fit(held, np.ones(len(held)))
        self.alarm = float(np.sqrt((np.bincount(voice, excess**2) / count).max()))
        if np.isfinite(self.scale):
            for _ in range(ROUNDS):
                trust = np.bincount(voice, 1 / (1 + (excess / self.scale) ** 2)) / count
                trust[speakers == self.me] = 1.0
                excess = self._fit(held, trust[voice])
        self._excess = np.zeros(len(self))
        self._excess[held] = excess

    def alarmed(self) -> bool:
        return self.alarm > self.threshold

    def ripe(self) -> bool:
        return self.alarmed()

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.body(x) @ self._weights

    def suspicion(self) -> np.ndarray:
        return self._excess

    def quote(self) -> Sentences:
        return self.said.take(np.argsort(-self._excess)[:QUOTE])

    def receive(self, quote: Sentences) -> bool:
        self.add(self.not_banned(quote))
        self.settle()
        return self.alarmed()


class ProofThenRidge(FarkasMind):
    """Trials run on tension, but behaviour comes from ridge regression.

    This is how the inventor's own lying experiments scored the mechanism. It shows
    whether a loss comes from the proofs or from the projection rule.
    """

    def __init__(self, body: Body, me: int, ridge: float, **options) -> None:
        super().__init__(body, me, **options)
        self.ridge = ridge

    def predict(self, x: np.ndarray) -> np.ndarray:
        held = np.flatnonzero(self.held)
        gram = self.gram[np.ix_(held, held)] + self.ridge * np.eye(len(held))
        return self.body(x) @ (np.linalg.solve(gram, self.said.b[held]) @ self.rows[held])


class NearestRule(Ledger):
    """The simple controller: go where the most similar known places were good.

    A comparison gives its winner half the difference and its loser minus half.
    """

    def __init__(self, body: Body, neighbours: int) -> None:
        super().__init__(body)
        self.neighbours = neighbours

    def settle(self) -> None:
        tasted = self.said.a[:, 1] == 0
        first, second = self.said.x[:, 0], self.said.x[~tasted, 1]
        self._places = np.concatenate([first, second])
        self._worth = np.concatenate([
            np.where(tasted, self.said.b, self.said.b / 2), -self.said.b[~tasted] / 2,
        ])

    def alarmed(self) -> bool:
        return False

    def predict(self, x: np.ndarray) -> np.ndarray:
        distance = ((x[:, None] - self._places[None]) ** 2).sum(2)
        k = min(self.neighbours, len(self._worth))
        return self._worth[np.argpartition(distance, k - 1, axis=1)[:, :k]].mean(1)


def spoken_predictions(society: Society, solo: dict[int, Mind]) -> Sentences:
    """Everybody states their own beliefs about places instead of what they saw."""
    parts = []
    for me, mind in solo.items():
        x = society.sites[me]
        n = len(x)
        parts.append(Sentences(
            np.stack([x, 0 * x], 1), np.stack([np.ones(n), np.zeros(n)], 1), mind.predict(x),
            np.full(n, 0.06), np.full(n, me), np.arange(n) + 10_000 + n * me,
        ))
    return join(parts)


def averaged_weights(solo: dict[int, Mind], width: int) -> np.ndarray:
    """Mean of everybody's weights by position, whatever their bodies mean by it."""
    total = np.zeros(max(len(mind.weights) for mind in solo.values()))
    for mind in solo.values():
        total[: len(mind.weights)] += mind.weights / len(solo)
    return total[:width]


def federated_weights(
    shared: Body, own: dict[int, Sentences], rounds: int, sweeps: int
) -> np.ndarray:
    """FedAvg: local projections from the common mind, then average, again and again."""
    minds = {}
    for me, said in own.items():
        minds[me] = Mind(shared)
        minds[me].add(said)
    common = np.zeros(shared.width)
    for _ in range(rounds):
        for mind in minds.values():
            mind.birth = common
            mind.multipliers = np.zeros(len(mind))
            mind.ruminate(sweeps)
        common = np.mean([mind.weights for mind in minds.values()], axis=0)
    return common
