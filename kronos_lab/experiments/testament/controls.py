"""Strong controls with the same body: a library that can change elder, a central statistician."""

from __future__ import annotations

from collections import deque

import numpy as np

from kronos_lab.experiments.testament.body import Life, Prior, live
from kronos_lab.experiments.testament.mechanism import (
    UNLIKELY, inborn_prior, lag_prior, nobody, regress)
from kronos_lab.experiments.zestrea.controls import cue_features, linear_gram
from kronos_lab.experiments.zestrea.world import Ecology, Season, World


class Library:
    """Culture of facts: what each elder knew, chosen by each newborn's own evidence.

    Stronger than the earlier library in three ways. A body may change elder at any time of
    its life, by exact change-point detection. An elder who knew two gardens leaves two
    memories. With ``reread`` an elder consults the library once more at death, including
    what others left just before, as the dead of the testament do. ``candour`` is the spread
    around elders that it assumes then (a newborn assumes ``spread``). ``pick`` keeps only the
    memories of the best fed.
    """

    def __init__(self, ecology: Ecology, spread: float, stranger: float, bonus: float,
                 memory: int, reread: bool = False, candour: float | None = None,
                 hazard: float = 0.0, pick: int | None = None) -> None:
        self.ecology, self.spread, self.stranger, self.bonus = ecology, spread, stranger, bonus
        self.reread, self.hazard, self.pick = reread, hazard, pick
        self.candour = spread if candour is None else candour
        self.memos: deque[np.ndarray] = deque(maxlen=memory)
        self.votes: deque[np.ndarray] = deque(maxlen=memory)

    @property
    def size(self) -> int:
        return sum(m.size for m in self.memos) + self.ecology.delays

    def live(self, season: Season) -> Life:
        eco, known = self.ecology, bool(self.memos)
        priors = [inborn_prior(season, eco, self.stranger if known else 1.0)]
        if known:
            guess = season.cues @ np.concatenate(self.memos).T
            priors.append(Prior(linear_gram(season.cues, self.spread / eco.cues), guess,
                                lag_prior(np.mean(self.votes, 0)), np.log(1 - self.stranger)))
        return live(season, priors, eco.noise, self.bonus, self.hazard)

    def generation(self, season: Season) -> Life:
        life = self.live(season)
        shelf = np.concatenate(self.memos) if self.memos else np.zeros((0, self.ecology.cues))
        when = np.mean(self.votes, 0) if self.votes else None
        order = np.argsort(-season.food(life.eaten))[: self.pick]
        memos, delays = [], []
        for i in order if self.pick else range(season.lives):
            memo, delay = self._last_words(season.cues[i], life, i, shelf, when)
            memos.append(memo)
            delays.append(delay)
            if self.reread:
                shelf = np.concatenate([shelf, memo])
        self.memos.append(np.concatenate(memos)[: self.pick])
        self.votes.append(np.mean(delays, 0))
        return life

    def _last_words(self, cues, life: Life, i: int, shelf, when):
        eco = self.ecology
        likely = np.flatnonzero(life.lags[i] > UNLIKELY)
        eye = np.eye(eco.cues) / eco.cues**0.5
        lived = (cues, life.eaten[i], life.felt[i], life.cuts[i], likely)
        cases = [regress(*lived, eye, eco.noise)]
        logs = [np.full(len(likely), -np.log(eco.delays))]
        if len(shelf):
            cases.append(regress(*lived, self.candour**0.5 * eye, eco.noise, shelf))
            logs[0] = logs[0] + np.log(self.stranger)
            votes = np.full(eco.delays, 1 / eco.delays) if when is None else when
            logs.append(lag_prior(votes)[likely] + np.log(1 - self.stranger))
        logs = np.array([p + c.log_evidence for p, c in zip(logs, cases, strict=True)])
        chance = np.exp(logs - logs.max())
        chance /= chance.sum()
        delay = np.zeros(eco.delays)
        delay[likely] = chance.sum(0)
        facts = sum(np.einsum("l,lgd->gd", c, case.means)
                    for c, case in zip(chance, cases, strict=True))
        size = np.linalg.norm(facts, axis=1, keepdims=True)
        known = size[:, 0] > 1e-6  # someone who never ate has nothing to tell
        known[-1] |= not known.any()
        return (facts / np.maximum(size, 1e-9))[known], delay


class Statistician:
    """Empirical Bayes done centrally, the textbook version of the testament.

    An office keeps every meal and every outcome of the last ``window`` generations and fits
    the low-rank prior covariance of gardens by expectation maximisation, from scratch each
    time. A life that the inborn prior explains better counts less, so lives from before a
    revolution drop out. Newborns read the estimate exactly as they read a testament.
    ``candour`` is the share of evenness in the prior of the expectation step, as in the
    testament: with a narrow prior the iteration crawls. ``sweeps`` was not tuned before the
    full run, and 4 turned out to be too few (``diagnostics.fair_statistician``).
    """

    def __init__(self, ecology: Ecology, bonus: float, heresy: float, candour: float,
                 stranger: float, window: int, hazard: float = 0.0, sweeps: int = 4) -> None:
        self.ecology, self.bonus, self.sweeps = ecology, bonus, sweeps
        self.heresy, self.candour = heresy, candour
        self.stranger, self.hazard = stranger, hazard
        self.archive: deque[tuple] = deque(maxlen=window)
        self.where, self.when = None, None

    def live(self, season: Season) -> Life:
        eco, known = self.ecology, self.where is not None
        priors = [inborn_prior(season, eco, self.stranger if known else 1.0)]
        if known:
            gram = ((1 - self.heresy) * linear_gram(season.cues @ self.where, 1.0)
                    + linear_gram(season.cues, self.heresy / eco.cues))
            priors.append(Prior(gram, nobody(season), lag_prior(self.when),
                                np.log(1 - self.stranger)))
        return live(season, priors, eco.noise, self.bonus, self.hazard)

    def generation(self, season: Season) -> Life:
        life = self.live(season)
        self.archive.append(self._file(season, life))
        self._fit()
        return life

    def _file(self, season: Season, life: Life) -> tuple:
        """Everything of a generation, one row per garden: plates, outcomes, delay votes."""
        eco, plates, outcomes = self.ecology, [], []
        for i, lag in enumerate(life.lags.argmax(1)):
            garden = np.cumsum(life.cuts[i])
            known = np.arange(season.meals) < season.meals - lag
            felt = np.zeros(season.meals)
            felt[known] = life.felt[i, lag:]
            for g in range(garden[-1] + 1):
                here = known * (garden == g)
                plates.append(season.cues[i] * (life.eaten[i] * here)[:, None])
                outcomes.append(felt * here)
        plates, outcomes = np.array(plates), np.array(outcomes)
        noise = eco.noise**2 * np.eye(season.meals)
        return plates, outcomes, linear_gram(plates, 1 / eco.cues) + noise, life.lags.mean(0)

    def _fit(self) -> None:
        eco = self.ecology
        plates, outcomes, inborn = (np.concatenate([a[j] for a in self.archive])
                                    for j in range(3))
        noise = eco.noise**2 * np.eye(plates.shape[1])

        def explain(where: np.ndarray | None, even: float):
            """Dual weights, evidence, posterior spread and means under one prior."""
            kernel, seen = inborn, None
            if where is not None:
                seen = np.sqrt(1 - even) * plates @ where
                kernel = (np.matmul(seen, seen.transpose(0, 2, 1))
                          + even * (inborn - noise) + noise)
            inverse = np.linalg.inv(kernel)
            alpha = np.matmul(inverse, outcomes[..., None])
            fit = -0.5 * ((outcomes * alpha[..., 0]).sum(1) - np.linalg.slogdet(inverse)[1])
            means = np.matmul(plates.transpose(0, 2, 1), alpha)[..., 0] * even / eco.cues
            if seen is None:
                return fit, means, None
            inner = np.matmul(seen.transpose(0, 2, 1), alpha)[..., 0]
            means = means + np.sqrt(1 - even) * inner @ where.T
            left = np.eye(eco.relevant) - np.matmul(
                seen.transpose(0, 2, 1), np.matmul(inverse, seen))
            return fit, means, left

        alone, means, _ = explain(None, 1.0)
        fresh = means[-len(self.archive[-1][0]):]
        where = _leading(fresh.T @ fresh, eco.relevant)
        for _ in range(self.sweeps):
            fit = explain(where, self.heresy)[0]
            _, means, left = explain(where, self.candour)
            trust = 1 / (1 + self.stranger / (1 - self.stranger)
                         * np.exp(np.clip(alone - fit, -50, 50)))
            moment = (means * trust[:, None]).T @ means + (1 - self.candour) * (
                where @ np.tensordot(trust, left, 1) @ where.T)
            where = _leading(moment, eco.relevant)
        self.where = where
        self.when = self.archive[-1][3]


def _leading(moment: np.ndarray, rank: int) -> np.ndarray:
    """A root of the leading part of a second moment, with trace one."""
    values, axes = np.linalg.eigh(moment)
    root = axes[:, -rank:] * np.sqrt(np.maximum(values[-rank:], 0))
    return root / max(np.linalg.norm(root), 1e-9)


def alone(season: Season, eco: Ecology, bonus: float, hazard: float = 0.0) -> Life:
    """Exact solitary Bayes."""
    return live(season, [inborn_prior(season, eco)], eco.noise, bonus, hazard)


def told_everything(season: Season, world: World, generation: int, bonus: float,
                    hazard: float = 0.0) -> Life:
    """Upper bound: the same body, told the relevant directions and the delay."""
    eco = world.ecology
    gram = linear_gram(cue_features(season, world, generation), 1.0)
    delay = np.full(eco.delays, -1e9)
    delay[season.delay] = 0.0
    return live(season, [Prior(gram, nobody(season), delay, 0.0)], eco.noise, bonus, hazard)
