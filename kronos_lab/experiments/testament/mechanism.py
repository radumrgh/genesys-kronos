"""The testament: one small ownerless object, written by each death from what the dead believed.

It holds the second moment of the gardens the dead believed in, cut to a few directions
(``where @ where.T``), and votes on the delay: 104 numbers. Both are counts of evidence, so
their size says how much stands behind them. A newborn reads the object as a Bayesian prior,
is more careful with a young one, and weighs it against its own inborn prior, so it can
refuse it. At death an elder reads the object once more, as it is then, works out what its
own life says under it, and adds its belief. An elder who came to doubt the object first
erases part of it: a doubted object becomes young again and learns fast.

In a statistician's words this is online expectation maximisation for a low-rank prior
covariance (empirical Bayes), with a forgetting rate that grows with the evidence against
the current estimate. Nothing in it needs more than one life at a time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from kronos_lab.experiments.testament.body import Life, Prior, live
from kronos_lab.experiments.zestrea.controls import linear_gram
from kronos_lab.experiments.zestrea.world import Ecology, Season

DOUBT_ABOUT_LAG = 0.2  # share of a culture's belief about the delay that stays even
UNLIKELY = 0.01  # delays less likely than this are not reconsidered at death


@dataclass(frozen=True)
class Regression:
    """Exact posterior of one life's gardens under a Gaussian prior, for given delays."""

    lags: Sequence[int]
    root: np.ndarray  # (cues, m), the prior covariance is root @ root.T
    seen: np.ndarray  # (gardens, meals, m), the eaten meals of each garden times root
    inverse: np.ndarray  # (delays, meals, meals)
    means: np.ndarray  # (delays, gardens, cues)
    log_evidence: np.ndarray  # (delays,), up to a constant

    def spread(self, lag: int, garden: int, first: int | None = None) -> np.ndarray:
        """Posterior covariance in the coordinates of the first columns of ``root``."""
        felt = self.seen.shape[1] - self.lags[lag]  # the last meals are never felt
        seen = self.seen[garden][:felt, :first]
        return np.eye(seen.shape[1]) - seen.T @ self.inverse[lag][:felt, :felt] @ seen

    def covariance(self, lag: int, garden: int) -> np.ndarray:
        return self.root @ self.spread(lag, garden) @ self.root.T


def regress(cues: np.ndarray, eaten: np.ndarray, felt: np.ndarray, cuts: np.ndarray,
            lags: Sequence[int], root: np.ndarray, noise: float,
            elders: np.ndarray | None = None) -> Regression:
    """``cuts`` marks the meals at which a new, independent garden began.

    With ``elders`` the prior is a mixture with one mean per elder, chosen anew in every
    garden.
    """
    meals, garden = len(eaten), np.cumsum(cuts)
    member = np.equal.outer(np.arange(garden[-1] + 1), garden)
    plate = cues * eaten[:, None]
    seen = plate @ root
    kernel = (seen @ seen.T) * (garden[:, None] == garden)
    ticks = np.arange(meals)
    outcome = np.zeros((len(lags), meals))
    system = np.empty((len(lags), meals, meals))
    before = np.empty(len(lags))
    for i, lag in enumerate(lags):
        known = ticks < meals - lag
        outcome[i, known] = felt[lag:]
        system[i] = kernel * np.outer(known, known) + noise**2 * np.eye(meals)
        before[i] = (felt[:lag] ** 2).sum() / noise**2
    inverse = np.linalg.inv(system)
    log_evidence = -0.5 * (before + np.linalg.slogdet(system)[1])
    known = ticks < meals - np.asarray(lags)[:, None]
    guess = np.zeros((len(lags), len(member), cues.shape[1]))
    if elders is None:
        log_evidence -= 0.5 * np.einsum("ls,lst,lt->l", outcome, inverse, outcome)
    else:
        error = outcome[:, :, None] - (plate @ elders.T) * known[:, :, None]
        quad = error * np.matmul(inverse, error)
        logs = -0.5 * np.einsum("gs,lsm->lgm", member.astype(float), quad)
        top = logs.max(2, keepdims=True)
        chance = np.exp(logs - top)
        log_evidence += (np.log(chance.mean(2)) + top[..., 0]).sum(1)
        guess = chance / chance.sum(2, keepdims=True) @ elders
    error = outcome[:, None] - np.einsum("sd,lgd->lgs", plate, guess) * known[:, None]
    pull = np.matmul(error * member, inverse) * member
    means = guess + np.einsum("lgs,sm->lgm", pull, seen) @ root.T
    return Regression(lags, root, seen * member[:, :, None], inverse, means, log_evidence)


def lag_prior(when: np.ndarray) -> np.ndarray:
    return np.log((1 - DOUBT_ABOUT_LAG) * when + DOUBT_ABOUT_LAG / len(when))


def nobody(season: Season) -> np.ndarray:
    return np.zeros((season.lives, season.meals, 1))


def inborn_prior(season: Season, eco: Ecology, weight: float = 1.0) -> Prior:
    """What a body believes without any culture: every direction and delay may matter."""
    even = np.full(eco.delays, -np.log(eco.delays))
    return Prior(linear_gram(season.cues, 1 / eco.cues), nobody(season), even, np.log(weight))


class Testament:
    """An object of the world. No agent owns it and no optimiser updates it.

    ``caution`` is the evidence a newborn adds for "every direction matters equally".
    ``candour`` is the share of the same evenness in the prior under which an elder works out
    its garden at death: read as narrowly as newborns read it, the object would only confirm
    itself. Whether the object is false is judged by the newborn's narrow reading.
    ``inertia`` is the share of the object that every death lets fade, ``doubt`` the further
    share that an elder erases who is certain that the object is false.

    ``pooled`` lets a whole generation write at once, from the object it was born with: an
    upper reference that no village can have. ``doubt`` 0, ``reread`` False and
    ``means_only`` each remove one part. ``where_too`` False leaves only the delay.
    """

    __test__ = False  # its name starts with Test, but it is not one

    def __init__(self, ecology: Ecology, bonus: float, stranger: float, inertia: float,
                 caution: float = 1.0, candour: float = 0.3, doubt: float = 0.0,
                 hazard: float = 0.0, rank: int | None = None, pooled: bool = False,
                 reread: bool = True, means_only: bool = False, where_too: bool = True) -> None:
        self.ecology, self.bonus, self.caution = ecology, bonus, caution
        self.stranger, self.hazard, self.candour = stranger, hazard, candour
        self.inertia, self.doubt = inertia, doubt
        self.pooled, self.reread, self.means_only = pooled, reread, means_only
        self.where_too = where_too
        self.where = np.zeros((ecology.cues, rank or ecology.relevant))
        self.when = np.zeros(ecology.delays)
        self.last_doubt = 1.0  # for the record only, never read

    @property
    def size(self) -> int:
        return self.when.size + (self.where.size if self.where_too else 0)

    # --- birth and life ---

    def _root(self, even_share: float) -> np.ndarray:
        """Root of the inherited prior covariance, mixed with "every direction matters"."""
        eye = np.eye(self.ecology.cues) / self.ecology.cues**0.5
        weight = (self.where**2).sum()
        if weight == 0:
            return eye
        return np.concatenate([np.sqrt((1 - even_share) / weight) * self.where,
                               np.sqrt(even_share) * eye], 1)

    def _narrow(self) -> np.ndarray:
        return self._root(self.caution / ((self.where**2).sum() + self.caution))

    def _priors(self) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """Inborn and inherited prior: weight, root of the covariance, log prior of delays."""
        eco = self.ecology
        eye = np.eye(eco.cues) / eco.cues**0.5
        even = np.full(eco.delays, -np.log(eco.delays))
        if not self.when.any():
            return [(1.0, eye, even)]
        return [(self.stranger, eye, even),
                (1 - self.stranger, self._narrow(), lag_prior(self.when / self.when.sum()))]

    def live(self, season: Season) -> Life:
        eco = self.ecology
        priors = [Prior(linear_gram(season.cues @ root, 1.0), nobody(season), lag, np.log(weight))
                  for weight, root, lag in self._priors()]
        return live(season, priors, eco.noise, self.bonus, self.hazard)

    # --- death ---

    def generation(self, season: Season) -> Life:
        """All lives of a season, then their deaths, one after the other."""
        life = self.live(season)
        at_birth = self._priors(), self._root(self.candour)
        beliefs = []
        for i in range(season.lives):
            read = (at_birth if self.pooled or not self.reread
                    else (self._priors(), self._root(self.candour)))
            beliefs.append(self.last_words(season.cues[i], life, i, *read))
            if not self.pooled:
                self.write(*beliefs[-1])
        if self.pooled:
            self.write(np.concatenate([b[0] for b in beliefs], 1), sum(b[1] for b in beliefs),
                       *(b[2] for b in beliefs))
        self.last_doubt = float(np.mean([b[2] for b in beliefs]))
        return life

    def last_words(self, cues: np.ndarray, life: Life, i: int,
                   priors: list[tuple[float, np.ndarray, np.ndarray]], open_root: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, float]:
        """One elder's belief: a root of the second moment of its gardens, delay, doubt."""
        likely = np.flatnonzero(life.lags[i] > UNLIKELY)
        lived = (cues, life.eaten[i], life.felt[i], life.cuts[i])
        noise = self.ecology.noise
        cases = [regress(*lived, likely, root, noise) for _, root, _ in priors]
        logs = np.array([np.log(weight) + lag[likely] + case.log_evidence
                         for (weight, _, lag), case in zip(priors, cases, strict=True)])
        chance = np.exp(logs - logs.max())
        chance /= chance.sum()  # (priors, likely delays)
        delay = np.zeros(self.ecology.delays)
        delay[likely] = chance.sum(0)
        doubt = min(float(chance[0].sum()), 1.0)  # rounding may put certainty above one
        if not self.where_too:
            return np.zeros((self.ecology.cues, 1)), delay, doubt
        at, rank = int(chance.sum(0).argmax()), self.where.shape[1]
        gardens = cases[0].means.shape[1]
        columns = [np.sqrt(doubt) * cases[0].means[at].T]
        if len(priors) > 1:
            case = regress(*lived, likely[at : at + 1], open_root, noise)
            columns.append(np.sqrt(1 - doubt) * case.means[0].T)
            if not self.means_only and self.where.any():
                for g in range(gardens):  # what it could not find out, it leaves as it was
                    values, axes = np.linalg.eigh(case.spread(0, g, rank))
                    kept = axes * np.sqrt(np.maximum(values, 0))
                    columns.append(np.sqrt(1 - doubt) * case.root[:, :rank] @ kept)
        return np.concatenate(columns, 1) / gardens**0.5, delay, doubt

    def write(self, belief: np.ndarray, delay: np.ndarray, *doubts: float) -> None:
        """Fade, add one belief, keep the leading directions. The object never grows."""
        kept = np.prod([(1 - self.inertia) * (1 - self.doubt * d) for d in doubts])
        self.when = kept * self.when + delay
        if self.where_too:
            both = np.concatenate([np.sqrt(kept) * self.where, belief], 1)
            axes, sizes, _ = np.linalg.svd(both, full_matrices=False)
            rank = self.where.shape[1]
            self.where = axes[:, :rank] * sizes[:rank]
