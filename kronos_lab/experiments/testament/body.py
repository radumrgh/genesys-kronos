"""One Bayesian body for every culture, so that cultures differ only in what they pass on.

A body weighs hypotheses about which prior is right (its own inborn one, or what a culture
offers), how long effects take, and, where private facts can expire, since when its present
garden has held. The last part is exact Bayesian change-point detection on a grid of ticks.
With a library it means: at any time I may have to choose another elder.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from kronos_lab.experiments.zestrea.world import Season

GRID = 4  # a garden may expire at every fourth tick


@dataclass(frozen=True)
class Prior:
    """A Gaussian prior over the worth of a life's cues, or a mixture with one mean per elder."""

    gram: np.ndarray  # (lives, meals, meals)
    guess: np.ndarray  # (lives, meals, elders); one column of zeros if there are no elders
    log_lag: np.ndarray  # (delays,)
    log_weight: float


@dataclass(frozen=True)
class Life:
    """What bodies did and what they came to believe about everything but their gardens."""

    eaten: np.ndarray  # (lives, meals)
    felt: np.ndarray  # (lives, meals)
    lags: np.ndarray  # (lives, delays), belief at death
    parts: np.ndarray  # (lives, priors), belief at death
    cuts: np.ndarray  # (lives, meals), True where the likeliest history starts a new garden


@dataclass
class _Hypotheses:
    """Rows are (life, delay, start of the present garden). Elders are a dense last axis."""

    prior: Prior
    life: np.ndarray
    lag: np.ndarray
    start: np.ndarray
    base: np.ndarray  # log prior and evidence of all earlier gardens
    evidence: np.ndarray  # (rows, elders), of the present garden
    root: np.ndarray  # (rows, meals, meals), inverse Cholesky factor, one row per felt meal
    residual: np.ndarray  # (rows, meals, elders)
    cuts: np.ndarray
    log_elder: float = field(init=False)

    def __post_init__(self) -> None:
        self.log_elder = -np.log(self.prior.guess.shape[2])

    @classmethod
    def at_birth(cls, prior: Prior, lives: int, meals: int) -> _Hypotheses:
        delays, elders = len(prior.log_lag), prior.guess.shape[2]
        lag = np.tile(np.arange(delays), lives)
        rows = len(lag)
        return cls(prior, np.repeat(np.arange(lives), delays), lag, np.zeros(rows, int),
                   prior.log_lag[lag] + prior.log_weight, np.zeros((rows, elders)),
                   np.zeros((rows, meals, meals)), np.zeros((rows, meals, elders)),
                   np.zeros((rows, meals), bool))

    ROWS = ("life", "lag", "start", "base", "evidence", "root", "residual", "cuts")

    def keep(self, chosen: np.ndarray) -> None:
        for name in self.ROWS:
            setattr(self, name, getattr(self, name)[chosen])

    def by_elder(self) -> np.ndarray:
        """Log weight of every row and elder."""
        return self.base[:, None] + self.evidence + self.log_elder

    def _white(self, meal: np.ndarray, bites: np.ndarray, now: int) -> np.ndarray:
        cov = self.prior.gram[self.life, meal, :now] * bites[self.life, :now]
        return np.matmul(self.root[:, :now, :now], cov[..., None])[..., 0]

    def predict(self, t: int, bites: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        white = self._white(np.full(len(self.life), t), bites, t) if t else None
        mean = self.prior.guess[self.life, t]
        variance = self.prior.gram[self.life, t, t]
        if t:
            mean = mean + np.matmul(white[:, None], self.residual[:, :t])[:, 0]
            variance = variance - (white**2).sum(1)
        return mean, np.maximum(variance, 0)

    def observe(self, t: int, felt: np.ndarray, bites: np.ndarray, noise: float) -> None:
        meal = t - self.lag
        born = meal >= 0
        felt = felt[self.life]
        meal = np.maximum(meal, 0)
        bite = bites[self.life, meal] * born
        white = self._white(meal, bites, t + 1) * bite[:, None]
        prior = bite * self.prior.gram[self.life, meal, meal]
        scale = np.sqrt(np.maximum(prior + noise**2 - (white**2).sum(1), 1e-10))
        surprise = felt[:, None] - bite[:, None] * self.prior.guess[self.life, meal]
        surprise = surprise - np.matmul(white[:, None], self.residual[:, : t + 1])[:, 0]
        new = surprise / scale[:, None]
        self.evidence -= 0.5 * new**2 + np.log(scale)[:, None]
        rows = np.flatnonzero(born)
        at, scale = meal[rows], scale[rows]
        back = np.matmul(white[rows, None], self.root[rows, : t + 1, : t + 1])[:, 0]
        self.root[rows, at, : t + 1] = -back / scale[:, None]
        self.root[rows, at, at] = 1 / scale
        self.residual[rows, at] = new[rows]

    def expire(self, t: int, hazard: float, prune: float) -> None:
        """After tick t, all meals before ``t + 1 - lag`` were felt: a new garden may start."""
        start = t + 1 - self.lag
        due = np.flatnonzero((start > 0) & (start % GRID == 0))
        if not len(due):
            return
        everyone = _logsum(self.by_elder(), 1)
        total, top = everyone[due], np.full(self.life.max() + 1, -np.inf)
        np.maximum.at(top, self.life, everyone)
        key = self.life[due] * len(self.prior.log_lag) + self.lag[due]
        _, first, group = np.unique(key, return_index=True, return_inverse=True)
        best = np.full(len(first), -np.inf)
        np.maximum.at(best, group, total)
        mass = np.zeros(len(first))
        np.add.at(mass, group, np.exp(total - best[group]))
        parent = np.zeros(len(first), int)
        likely = np.flatnonzero(total == best[group])
        parent[group[likely]] = due[likely]
        self.base[due] += np.log1p(-hazard)
        base = best + np.log(mass) + np.log(hazard)
        if prune:  # do not build what would be forgotten at once
            worth = base - top[self.life[parent]] > np.log(prune)
            parent, base = parent[worth], base[worth]
        cuts = self.cuts[parent].copy()
        cuts[np.arange(len(parent)), start[parent]] = True
        fresh = {"life": self.life[parent], "lag": self.lag[parent], "start": start[parent],
                 "base": base, "cuts": cuts}
        for name in self.ROWS:
            old = getattr(self, name)
            new = fresh.get(name)
            if new is None:
                new = np.zeros((len(parent), *old.shape[1:]))
            setattr(self, name, np.concatenate([old, new]))


def _logsum(logs: np.ndarray, axis: int) -> np.ndarray:
    top = logs.max(axis, keepdims=True)
    return np.log(np.exp(logs - top).sum(axis)) + np.squeeze(top, axis)


def _weigh(parts: Sequence[_Hypotheses], lives: int) -> list[np.ndarray]:
    """Joint probability of every row and elder, summing to one in each life."""
    logs = [part.by_elder() for part in parts]
    top = np.full(lives, -np.inf)
    for part, log in zip(parts, logs, strict=True):
        np.maximum.at(top, part.life, log.max(1))
    weights = [np.exp(log - top[part.life][:, None])
               for part, log in zip(parts, logs, strict=True)]
    total = np.zeros(lives)
    for part, weight in zip(parts, weights, strict=True):
        total += np.bincount(part.life, weight.sum(1), lives)
    return [weight / total[part.life][:, None]
            for part, weight in zip(parts, weights, strict=True)]


def live(season: Season, priors: Sequence[Prior], noise: float, bonus: float,
         hazard: float = 0.0, prune: float = 1e-4) -> Life:
    """Eat when the expected worth plus a fading bonus for uncertainty is positive."""
    n, meals = season.lives, season.meals
    parts = [_Hypotheses.at_birth(prior, n, meals) for prior in priors]
    eaten, felt = np.zeros((n, meals)), np.zeros((n, meals))
    for t in range(meals):
        weights = _weigh(parts, n)
        if prune and t % 2:
            for i, part in enumerate(parts):
                chosen = weights[i].sum(1) > prune
                part.keep(chosen)
                weights[i] = weights[i][chosen]
        wish, doubt = np.zeros(n), np.zeros(n)
        for part, weight in zip(parts, weights, strict=True):
            mean, variance = part.predict(t, eaten)
            wish += np.bincount(part.life, (weight * mean).sum(1), n)
            doubt += np.bincount(part.life, weight.sum(1) * variance, n)
        eaten[:, t] = wish + bonus * (1 - t / meals) * np.sqrt(doubt) > 0
        felt[:, t] = season.outcome(t, eaten)
        for part in parts:
            part.observe(t, felt[:, t], eaten, noise)
            if hazard and t + 1 < meals:
                part.expire(t, hazard, prune)
    weights = [weight.sum(1) for weight in _weigh(parts, n)]
    delays = len(priors[0].log_lag)
    lags, belief = np.zeros((n, delays)), np.zeros((n, len(parts)))
    cuts, best = np.zeros((n, meals), bool), np.zeros(n)
    for i, (part, weight) in enumerate(zip(parts, weights, strict=True)):
        np.add.at(lags, (part.life, part.lag), weight)
        belief[:, i] = np.bincount(part.life, weight, n)
        for row in np.argsort(weight):
            if weight[row] > best[part.life[row]]:
                best[part.life[row]] = weight[row]
                cuts[part.life[row]] = part.cuts[row]
    return Life(eaten, felt, lags, belief, cuts)
