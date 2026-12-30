"""Strong simple controls: exact solitary Bayes, two cultures of facts, a central pool.

A solitary learner that does not know the delay is an exact Bayesian over the
delay and its garden together. The same filter, given the memories of dead elders
as extra hypotheses, is the strongest culture of facts we could think of: a
newborn asks whose garden looks like mine, and starts from that elder.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from kronos_lab.experiments.zestrea.mechanism import Rule, live, neutral_rule
from kronos_lab.experiments.zestrea.world import Ecology, Season, World, unit_rows


class BeliefFilter:
    """Sequential Gaussian-process regression, one per life, delay and elder.

    ``gram[n, s, t]`` is the prior covariance of the worth of the cues of ticks s
    and t; ``guess[n, t, m]`` is their worth according to elder m. The filter uses
    only entries up to the present tick. ``fade`` below 1 makes old meals and old
    evidence count less, for lives whose garden may change.
    """

    def __init__(self, gram: np.ndarray, guess: np.ndarray, delays: int, noise: float,
                 fade: float = 1.0) -> None:
        n, meals, elders = guess.shape
        self.noise, self.fade = noise, fade
        gram = gram * fade ** np.abs(np.subtract.outer(np.arange(meals), np.arange(meals)))
        # one empty tick at the end stands for every tick before birth
        self.gram = np.pad(gram, ((0, 0), (0, 1), (0, 1)))
        self.guess = np.pad(guess, ((0, 0), (0, 1), (0, 0)))
        source = np.arange(meals) - np.arange(delays)[:, None]  # the meal felt at each tick
        self.source = np.where(source < 0, meals, source)  # (delays, meals)
        self.root = np.zeros((n, delays, meals, meals))  # inverse Cholesky factor
        self.residual = np.zeros((n, delays, meals, elders))
        self.log_evidence = np.zeros((n, delays, elders))

    def _whiten(self, ticks: np.ndarray, now: int, bites: np.ndarray) -> np.ndarray:
        """Whitened prior covariance of cue ``ticks[k]`` with the outcomes felt before ``now``."""
        before = self.source[:, :now]
        cov = bites[:, before] * self.gram[:, before, ticks[:, None]]
        return np.matmul(self.root[:, :, :now, :now], cov[..., None])[..., 0]

    def predict(self, t: int, eaten: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean (lives, delays, elders) and variance (lives, delays) of the worth of cue t."""
        bites = np.pad(eaten, ((0, 0), (0, 1)))
        white = self._whiten(np.full(len(self.source), t), t, bites)
        shift = np.matmul(white[:, :, None, :], self.residual[:, :, :t])[:, :, 0]
        variance = self.gram[:, t, t][:, None] - (white**2).sum(-1)
        return self.guess[:, t][:, None, :] + shift, variance

    def observe(self, t: int, felt: np.ndarray, eaten: np.ndarray) -> None:
        bites = np.pad(eaten, ((0, 0), (0, 1)))
        meal = self.source[:, t]
        bite = bites[:, meal]  # (lives, delays)
        row = self._whiten(meal, t, bites) * bite[..., None]
        prior = bite * self.gram[:, meal, meal]
        scale = np.sqrt(np.maximum(prior + self.noise**2 - (row**2).sum(-1), 1e-10))[..., None]
        surprise = felt[:, None, None] - bite[..., None] * self.guess[:, meal]
        explained = np.matmul(row[:, :, None], self.residual[:, :, :t])[:, :, 0]
        new = (surprise - explained) / scale
        self.residual[:, :, t] = new
        self.root[:, :, t, :t] = (
            -np.matmul(row[:, :, None], self.root[:, :, :t, :t])[:, :, 0] / scale)
        self.root[:, :, t, t] = 1.0 / scale[..., 0]
        self.log_evidence = self.fade * self.log_evidence - (0.5 * new**2 + np.log(scale))


def posterior(filters: list[BeliefFilter], log_priors: list[np.ndarray]) -> list[np.ndarray]:
    """Joint probability of delay and elder, over all filters. Each is (lives, delays, elders)."""
    logs = [f.log_evidence + p for f, p in zip(filters, log_priors, strict=True)]
    top = np.max([part.max((1, 2)) for part in logs], 0)[:, None, None]
    parts = [np.exp(part - top) for part in logs]
    total = sum(part.sum((1, 2)) for part in parts)[:, None, None]
    return [part / total for part in parts]


def bayes_live(
    season: Season, filters: list[BeliefFilter], log_priors: list[np.ndarray], bonus: float
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Eat when the expected worth plus a fading bonus for uncertainty is positive."""
    n, meals = season.lives, season.meals
    eaten = np.zeros((n, meals))
    for t in range(meals):
        belief = posterior(filters, log_priors)
        wish, doubt = np.zeros(n), np.zeros(n)
        for part, weight in zip(filters, belief, strict=True):
            mean, variance = part.predict(t, eaten)
            wish += (weight * mean).sum((1, 2))
            doubt += (weight.sum(2) * np.maximum(variance, 0)).sum(1)
        eaten[:, t] = wish + bonus * (1 - t / meals) * np.sqrt(doubt) > 0
        felt = season.outcome(t, eaten)
        for part in filters:
            part.observe(t, felt, eaten)
    return eaten, posterior(filters, log_priors)


def linear_gram(cues: np.ndarray, variance: float) -> np.ndarray:
    return variance * np.matmul(cues, cues.transpose(0, 2, 1))


def solitary_bayes(season: Season, ecology: Ecology, bonus: float, gram=None,
                   fade: float = 1.0) -> np.ndarray:
    if gram is None:
        gram = linear_gram(season.cues, 1 / ecology.cues)
    nobody = np.zeros((season.lives, season.meals, 1))
    belief = BeliefFilter(gram, nobody, ecology.delays, ecology.noise, fade)
    return bayes_live(season, [belief], [np.zeros((1, 1, 1))], bonus)[0]


def told_everything(season: Season, ecology: Ecology, features: np.ndarray, bonus: float):
    """Upper bound: exact Bayes that is given the relevant features and the delay."""
    gram = linear_gram(features, 1.0)
    belief = BeliefFilter(gram, np.zeros((season.lives, season.meals, 1)),
                          ecology.delays, ecology.noise)
    delay = np.full((1, ecology.delays, 1), -1e9)
    delay[0, season.delay] = 0.0
    return bayes_live(season, [belief], [delay], bonus)[0]


def evidence_of(part: BeliefFilter, weight: np.ndarray, season: Season, eaten: np.ndarray):
    """What a life of outcomes says about its garden at death, averaged over delays.

    Times the prior covariance of gardens, this is the posterior mean of the garden
    minus its prior mean.
    """
    total = np.zeros((season.lives, season.cues.shape[2]))
    age = np.arange(season.meals)[::-1]
    meals = season.cues * (eaten * part.fade**age)[..., None]
    pull = (part.residual * weight[:, :, None, :]).sum(3)
    for k in range(pull.shape[1]):
        dual = np.matmul(part.root[:, k].transpose(0, 2, 1), pull[:, k, :, None])[..., 0][:, k:]
        total += np.matmul(dual[:, None], meals[:, : dual.shape[1]])[:, 0]
    return total


class ElderLibrary:
    """Culture of facts at its best: what elders knew, chosen by each newborn's own evidence.

    Holds the final belief about its garden of every remembered elder, and the
    average belief of those elders about the delay. A stranger hypothesis (an
    ordinary solitary prior) is always kept, so a wrong library can be dropped.
    """

    def __init__(self, ecology: Ecology, spread: float, memory: int, keep: float,
                 stranger: float, bonus: float, delay_votes: bool = True,
                 fade: float = 1.0) -> None:
        self.pass_on_delay = delay_votes  # off: only facts about gardens are inherited
        self.ecology, self.spread, self.bonus = ecology, spread, bonus
        self.keep, self.stranger, self.fade = keep, stranger, fade
        self.memos: deque[np.ndarray] = deque(maxlen=memory)
        self.delay_votes: deque[np.ndarray] = deque(maxlen=memory)

    def generation(self, season: Season) -> np.ndarray:
        eco, n = self.ecology, season.lives
        gram = linear_gram(season.cues, 1 / eco.cues)
        nobody = np.zeros((n, season.meals, 1))
        filters = [BeliefFilter(gram, nobody, eco.delays, eco.noise, self.fade)]
        even = np.full(eco.delays, 1 / eco.delays)
        priors = [np.log(even)[None, :, None]]
        memos = None
        if self.memos:
            memos = np.concatenate(self.memos)
            votes = even
            if self.pass_on_delay:
                votes = 0.8 * np.mean(self.delay_votes, 0) + 0.2 * even
            guess = season.cues @ memos.T
            filters.append(
                BeliefFilter(gram * self.spread, guess, eco.delays, eco.noise, self.fade)
            )
            priors[0] = priors[0] + np.log(self.stranger)
            priors.append(np.log(votes)[None, :, None] + np.log((1 - self.stranger) / len(memos)))
        eaten, belief = bayes_live(season, filters, priors, self.bonus)
        facts = self._final_beliefs(season, eaten, filters, belief, memos)
        best = np.argsort(-season.food(eaten))[: max(1, int(self.keep * n))]
        size = np.linalg.norm(facts[best], axis=1, keepdims=True)
        self.memos.append(facts[best] / np.maximum(size, 1e-9))
        self.delay_votes.append(sum(part.sum(2) for part in belief)[best].mean(0))
        return eaten

    def _final_beliefs(self, season, eaten, filters, belief, memos) -> np.ndarray:
        """Posterior mean of each garden, averaged over delays and elders."""
        eco = self.ecology
        total = np.zeros((season.lives, eco.cues))
        for part, weight, variance in zip(
            filters, belief, (1 / eco.cues, self.spread / eco.cues), strict=False
        ):
            total += variance * evidence_of(part, weight, season, eaten)
        if memos is not None:
            total += belief[1].sum(1) @ memos
        return total


class EliteAverage:
    """The inventor's culture of facts: start from the mean of the best elders.

    It is given the true delay for free.
    """

    def __init__(self, ecology: Ecology, step: float, keep: float) -> None:
        self.ecology, self.step, self.keep = ecology, step, keep
        self.mean = np.zeros(ecology.cues)

    def generation(self, season: Season) -> np.ndarray:
        eco = self.ecology
        rule = Rule(np.eye(eco.cues), np.eye(eco.delays)[season.delay], 1.0, 0.0, self.step)
        birth = np.broadcast_to(self.mean, (season.lives, eco.cues))
        eaten, _, weights = live(season, rule, birth=birth, want_weights=True)
        best = np.argsort(-season.food(eaten))[: max(1, int(self.keep * season.lives))]
        self.mean = weights[best].mean(0)
        return eaten


class CentralPool:
    """Upper bound for culture: keeps every life and is told when a revolution happens."""

    def __init__(self, ecology: Ecology, heresy: float, step: float) -> None:
        self.ecology, self.heresy, self.step = ecology, heresy, step
        self.archive: list[np.ndarray] = []

    def generation(self, season: Season, revolution: bool) -> np.ndarray:
        eco = self.ecology
        if revolution:
            self.archive = []
        rule = neutral_rule(eco, self.step)
        if self.archive:
            everything = np.concatenate(self.archive)
            delay = int(np.argmax((everything**2).sum((0, 2))))
            moments = everything[:, delay].T @ everything[:, delay]
            where = np.linalg.eigh(moments)[1][:, -eco.relevant :]
            rule = Rule(where, np.eye(eco.delays)[delay], 1.0, self.heresy, self.step)
        eaten, evidence = live(season, rule)
        self.archive.append(evidence)
        return eaten


class InbornRule:
    """The same kind of rule, but carried in genomes and improved by selection alone."""

    def __init__(self, ecology: Ecology, heresy: float, step: float, mutation: float,
                 rng: np.random.Generator) -> None:
        self.ecology, self.heresy, self.step = ecology, heresy, step
        self.mutation, self.rng = mutation, rng
        n = ecology.lives
        self.where = rng.standard_normal((n, ecology.cues, ecology.relevant)) / ecology.cues**0.5
        self.when = np.abs(rng.standard_normal((n, ecology.delays)))

    def generation(self, season: Season) -> np.ndarray:
        rule = Rule(np.linalg.qr(self.where)[0], unit_rows(self.when), 1.0,
                    self.heresy, self.step)
        eaten, _ = live(season, rule)
        best = np.argsort(-season.food(eaten))[: season.lives // 4]
        parents = self.rng.choice(best, season.lives)
        self.where = self.where[parents] + self.mutation * self.rng.standard_normal(
            self.where.shape)
        self.when = np.maximum(self.when[parents] + 3 * self.mutation * self.rng.standard_normal(
            self.when.shape), 1e-3)
        return eaten


def cue_features(season: Season, world: World, generation: int) -> np.ndarray:
    """The hidden relevant cues, scaled so that a garden has the right prior variance."""
    basis, _ = world.truth(generation)
    return (season.cues @ basis) / world.ecology.relevant**0.5
