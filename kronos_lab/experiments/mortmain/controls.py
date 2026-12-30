"""What Mortmain must beat. Every arm uses the same planner and sees the same lives.

Oracle     knows the true hazard: the upper bound.
Ignorant   believes nothing kills: the lower bound.
Evolution  inherited taboo lists, improved by selection alone.
Taboo      the plain controller: count, blame the best suspect of each death, avoid.
Central    one pooled model with a weight for every set of up to three practices.
Detective  searches every subset of each dead life for its best explanation (added
           by the independent review, after the full run).
Networks   a bootstrap ensemble of shared neural networks with Thompson sampling.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
from scipy.sparse import csr_matrix

from kronos_lab.experiments.mortmain.world import (
    BACKGROUND,
    LIFE,
    PRACTICES,
    VILLAGERS,
    LogSurvival,
    World,
    fires,
)


class Ignorant:
    def beliefs(self) -> LogSurvival:
        return lambda x: np.zeros(len(x))

    def learn(self, x: np.ndarray, died: np.ndarray) -> None:
        pass

    def ask(self, x: np.ndarray) -> np.ndarray:
        return np.zeros(len(x))


class Oracle:
    def __init__(self, world: World):
        self.world, self.t = world, 0

    def beliefs(self) -> LogSurvival:
        return lambda x: self.world.log_survival(x, self.t)

    def learn(self, x: np.ndarray, died: np.ndarray) -> None:
        self.t += 1

    def ask(self, x: np.ndarray) -> np.ndarray:
        return self.world.hazard(x, self.t - 1)


class Evolution:
    def __init__(
        self,
        value: np.ndarray,
        width: int,
        rng: np.random.Generator,
        taboos: int = 12,
        mutation: float = 0.03,
        strength: float = 2.3,
    ):
        self.value, self.rng = value, rng
        self.mutation, self.strength = mutation, strength
        self.genes = self._draw((VILLAGERS, taboos), width)

    def _draw(self, shape: tuple[int, ...], width: int) -> np.ndarray:
        rank = self.rng.random((*shape, width)).argsort(axis=-1)
        return (rank < self.rng.integers(1, 4, (*shape, 1))).astype(float)

    def beliefs(self) -> LogSurvival:
        genes, size = self.genes, self.genes.sum(axis=2)
        return lambda x: -self.strength * (
            np.matmul(genes, x[:, :, None])[:, :, 0] > size - 0.5
        ).sum(axis=1)

    def learn(self, x: np.ndarray, died: np.ndarray) -> None:
        fitness = np.where(died, 0, x[:, :PRACTICES] @ self.value) + 1e-9
        parents = self.rng.choice(VILLAGERS, VILLAGERS, p=fitness / fitness.sum())
        fresh = self._draw(self.genes.shape[:2], self.genes.shape[2])
        mutant = self.rng.random((*self.genes.shape[:2], 1)) < self.mutation
        self.genes = np.where(mutant, fresh, self.genes[parents])

    def ask(self, x: np.ndarray) -> np.ndarray:
        return fires(x, self.genes.reshape(-1, x.shape[1])).sum(axis=1)


@lru_cache
def conjunctions(order: int) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Every set of up to ``order`` practices, and a fast list of those in a life."""
    sets = [c for n in range(1, order + 1) for c in combinations(range(PRACTICES), n)]
    table = np.zeros((len(sets), PRACTICES), np.float32)
    lookup = np.zeros((PRACTICES + 1,) * 3, np.int32)
    for k, c in enumerate(sets):
        table[k, list(c)] = 1
        lookup[c + (PRACTICES,) * (3 - len(c))] = k
    slots = [c for n in range(1, order + 1) for c in combinations(range(LIFE), n)]
    pick = np.array([c + (LIFE,) * (3 - len(c)) for c in slots])

    def index(x: np.ndarray) -> np.ndarray:
        practices = np.nonzero(x)[1].reshape(len(x), LIFE)
        practices = np.hstack([practices, np.full((len(x), 1), PRACTICES)])
        return lookup[tuple(practices[:, pick[:, i]] for i in range(3))]

    return table, index


class Taboo:
    """Remember recent lives. Blame each death on the set of practices in it that
    has killed most reliably. Avoid what was blamed. Ignore a taboo now and then."""

    def __init__(
        self,
        rng: np.random.Generator,
        order: int = 3,
        memory: int = 20,
        doubt: float = 1.0,
        deaf: float = 0.05,
        least: float = 0.0,
        strength: float = 2.3,
    ):
        self.rng, self.memory, self.doubt = rng, memory, doubt
        self.deaf, self.least, self.strength = deaf, least, strength
        self.sets, self.index = conjunctions(order)
        self.past: list[tuple[np.ndarray, np.ndarray]] = []
        self.blamed = np.zeros(0, int)
        self.guilt = np.zeros(len(self.sets))

    def learn(self, x: np.ndarray, died: np.ndarray) -> None:
        self.past = [*self.past, (self.index(x), died)][-self.memory :]
        inside = np.concatenate([p[0] for p in self.past])
        dead = np.concatenate([p[1] for p in self.past])
        deaths = np.bincount(inside[dead].ravel(), minlength=len(self.sets))
        lives = np.bincount(inside.ravel(), minlength=len(self.sets))
        self.guilt = deaths / (lives + self.doubt)
        suspects = inside[dead]
        worst = self.guilt[suspects].argmax(axis=1)
        blamed = np.unique(suspects[np.arange(len(suspects)), worst])
        self.blamed = blamed[self.guilt[blamed] > self.least]

    def beliefs(self) -> LogSurvival:
        sets = self.sets[self.blamed]
        heard = self.rng.random((VILLAGERS, len(sets))) >= self.deaf
        return lambda x: -self.strength * (heard & fires(x, sets)).sum(axis=1)

    def ask(self, x: np.ndarray) -> np.ndarray:
        return fires(x, self.sets[self.blamed]) @ self.guilt[self.blamed]


class Central:
    """The model Mortmain approximates, fitted in one place on everybody's data.

    ``explore``: "bootstrap" (each villager trusts one of several resampled fits),
    "deaf" (misses each rule with chance ``deaf``) or "gossip" (hears ``hear`` rules
    in proportion to their weight, exactly as in Mortmain)."""

    listen = 0.05  # rules with less weight are not passed on

    def __init__(
        self,
        rng: np.random.Generator,
        explore: str = "bootstrap",
        fits: int = 4,
        deaf: float = 0.05,
        hear: int = 96,
        memory: int = 8,
        rate: float = 0.15,
        cost: float = 1.0,
        prior: float = 0.01,
        rounds: int = 15,
        strength: float | None = None,
    ):
        self.rng, self.explore = rng, explore
        self.deaf, self.hear, self.strength = deaf, hear, strength
        self.memory, self.rate, self.cost, self.rounds = memory, rate, cost, rounds
        self.sets, self.index = conjunctions(3)
        fits = fits if explore == "bootstrap" else 1
        self.weight = np.full((len(self.sets), fits), prior)
        self.past: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def learn(self, x: np.ndarray, died: np.ndarray) -> None:
        shape = (len(x), self.weight.shape[1])
        copies = self.rng.poisson(1, shape) if shape[1] > 1 else np.ones(shape)
        self.past = [*self.past, (self.index(x), died, copies)][-self.memory :]
        inside, dead, copies = map(np.concatenate, zip(*self.past, strict=True))
        n, per_life = inside.shape
        covers = csr_matrix(
            (np.ones(n * per_life), inside.ravel(), np.arange(n + 1) * per_life),
            shape=(n, len(self.sets)),
        )
        back = covers.T.tocsr()
        for _ in range(self.rounds):
            p = 1 - (1 - BACKGROUND) * np.exp(-(covers @ self.weight))
            cash = np.where(dead[:, None], (1 - p) / p, -1.0) * copies
            step = np.clip(self.rate * (back @ cash - self.cost), -1, 1)
            self.weight = np.clip(self.weight * np.exp(step), 1e-3, 3)

    def beliefs(self) -> LogSurvival:
        known = np.flatnonzero(self.weight.max(axis=1) > self.listen)
        sets, weight = self.sets[known], self.weight[known]
        trusted = weight[:, self.rng.integers(0, weight.shape[1], VILLAGERS)].T
        if self.strength is not None:
            trusted = self.strength * (trusted > self.listen)
        if self.explore == "deaf":
            trusted = trusted * (self.rng.random(trusted.shape) >= self.deaf)
        if self.explore == "gossip" and len(known):
            share = weight[:, 0] / weight[:, 0].sum()
            tales = self.rng.choice(len(known), (VILLAGERS, self.hear), p=share)
            heard = np.zeros(trusted.shape)
            np.put_along_axis(heard, tales, 1, axis=1)
            trusted = trusted * heard
        return lambda x: -np.einsum("vs,vs->v", trusted, fires(x, sets))

    def ask(self, x: np.ndarray) -> np.ndarray:
        return fires(x, self.sets) @ self.weight.mean(axis=1)


class Detective:
    """For each recent death, score all 255 subsets of that life as its cause: how much
    likelier are the lives on record if this set kills? The best set that beats chance
    becomes a rule, the deaths it covers are explained, and so on. For each death still
    unexplained, every villager draws a culprit of their own, in proportion to its
    odds (Thompson sampling). Old lives count for less, and old
    survivors for much less, because a practice may have become lethal since.

    Told no more than Mortmain: the background risk, and a lethality of 0.9 (Mortmain's
    ``strength`` of 2.3 is the same number). It is not told how large causes are."""

    cases, most_rules, keep = 96, 24, 0.05

    def __init__(
        self,
        rng: np.random.Generator,
        fade: float = 0.9,
        fade_safe: float = 0.5,
        cost: float = 0.5,
        temper: float = 1.0,
        strength: float = 2.3,
        recent: int = 2,
        deaf: float = 0.0,
    ):
        self.rng, self.fade, self.temper, self.strength = rng, fade, temper, strength
        self.recent, self.deaf, self.fade_safe = recent, deaf, fade_safe
        kills = 1 - (1 - BACKGROUND) * np.exp(-2.3)
        self.gain = np.log(kills / BACKGROUND)  # a covered death
        self.loss = np.log((1 - kills) / (1 - BACKGROUND))  # a covered survivor
        self.memory = max(1, int(np.log(self.keep) / np.log(fade)))
        size = np.array([bin(code).count("1") for code in range(2**LIFE)])
        self.prior = -cost * np.log([comb(PRACTICES, k) for k in size])
        self.prior[0] = -np.inf
        self.past: list[tuple[np.ndarray, np.ndarray]] = []
        self.sets, self.odds = np.zeros((0, PRACTICES)), np.zeros(0)
        self.hunches = np.zeros((VILLAGERS, 0, PRACTICES))  # one per open case

    def learn(self, x: np.ndarray, died: np.ndarray) -> None:
        self.past = [*self.past, (x, died)][-self.memory :]
        lives = np.concatenate([p[0] for p in self.past])
        dead = np.concatenate([p[1] for p in self.past])
        age = np.repeat(np.arange(len(self.past))[::-1], [len(p[1]) for p in self.past])
        weight = np.where(
            dead, self.gain * self.fade**age, self.loss * self.fade_safe**age
        )
        cases = np.flatnonzero(dead)[-self.cases :]
        practices = np.nonzero(lives[cases])[1].reshape(len(cases), LIFE)
        shared = lives.T[practices].transpose(0, 2, 1) @ (1 << np.arange(LIFE))
        shared = shared.astype(int)  # which of the dead one's practices each life had
        sets, odds, score = [], [], np.zeros((0, 2**LIFE))
        while len(cases):
            score = self._score(shared, weight)
            case, code = np.unravel_index(score.argmax(), score.shape)
            if score[case, code] <= 0 or len(sets) == self.most_rules:
                break
            sets.append(self._decode(practices[case], np.array(code)))
            odds.append(score[case, code])
            covered = fires(lives, sets[-1][None])[:, 0]
            weight = np.where(covered & dead, 0.0, weight)
            left = ~covered[cases]
            cases, practices, shared = cases[left], practices[left], shared[left]
        self.sets = np.array(sets).reshape(-1, PRACTICES)
        self.odds = np.array(odds)
        fresh = age[cases] < self.recent
        self._suspect(practices[fresh], score[: len(cases)][fresh])

    def _score(self, shared: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Log odds of every subset of every open case (cases x 256)."""
        n = len(shared)
        cells = shared + 2**LIFE * np.arange(n)[:, None]
        score = np.bincount(cells.ravel(), np.tile(weight, n), n * 2**LIFE)
        score = score.reshape(n, 2**LIFE)
        for bit in 1 << np.arange(LIFE):  # add up over all supersets
            has = np.flatnonzero(np.arange(2**LIFE) & bit)
            score[:, has ^ bit] += score[:, has]
        return score + self.prior

    @staticmethod
    def _decode(practices: np.ndarray, code: np.ndarray) -> np.ndarray:
        out = np.zeros((*code.shape, PRACTICES))
        bits = (code[..., None] >> np.arange(LIFE)) & 1
        np.put_along_axis(out, np.broadcast_to(practices, bits.shape), bits, axis=-1)
        return out

    def _suspect(self, practices: np.ndarray, score: np.ndarray) -> None:
        score = np.where(np.isfinite(score), self.temper * score, 0.0)  # 0: bad luck
        noise = self.rng.gumbel(size=(VILLAGERS, *score.shape))
        code = (score + noise).argmax(axis=2)
        self.hunches = self._decode(practices[None], code)

    def _trust(self) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(self.temper * self.odds, -30, 30)))

    def beliefs(self) -> LogSurvival:
        sets, hunches = self.sets, self.hunches
        trust = self._trust() * (1 - self.deaf)
        held = self.rng.random((VILLAGERS, len(sets))) < trust
        size = hunches.sum(axis=2)
        need = np.where(size > 0, size, np.inf) - 0.5  # an empty hunch never fires

        def log_survival(x: np.ndarray) -> np.ndarray:
            known = (held & fires(x, sets)).sum(axis=1)
            guess = np.matmul(hunches, x[:, :, None])[:, :, 0] > need
            return -self.strength * (known + guess.any(axis=1))

        return log_survival

    def ask(self, x: np.ndarray) -> np.ndarray:
        guess = fires(x, self.hunches.reshape(-1, PRACTICES)).sum(axis=1) / VILLAGERS
        empty = (self.hunches.sum(axis=2) == 0).sum() / VILLAGERS
        return fires(x, self.sets) @ self._trust() + guess - empty


class Networks:
    """Two hidden layers, minibatch replay, AdamW. Written in NumPy because the
    layers are small enough that a framework spends most of its time on overhead.

    ``head``: "sigmoid", or "hazard" for the same known background risk and
    additive log-hazard form that Mortmain is given."""

    batch = 128

    def __init__(
        self,
        width: int,
        rng: np.random.Generator,
        fits: int = 4,
        hidden: int = 64,
        memory: int = 8,
        rounds: int = 40,
        rate: float = 3e-3,
        decay: float = 1e-2,
        head: str = "sigmoid",
    ):
        self.rng, self.fits, self.head = rng, fits, head
        self.memory, self.rounds, self.rate, self.decay = memory, rounds, rate, decay
        shapes = [(width, hidden), (hidden, hidden), (hidden, 1)]
        self.shapes = [s for r, c in shapes for s in ((fits, r, c), (fits, 1, c))]
        self.flat = np.zeros(sum(np.prod(s) for s in self.shapes), np.float32)
        self.layers = self._split(self.flat)
        for k, scale in enumerate((0.2, 0.12, 0.1)):
            self.layers[2 * k][:] = scale * rng.normal(size=self.layers[2 * k].shape)
        self.layers[5][:] = -2.0  # start by believing in few deaths
        self.mean, self.square = np.zeros_like(self.flat), np.zeros_like(self.flat)
        self.steps = 0
        self.past: list[tuple[np.ndarray, ...]] = []

    def _split(self, flat: np.ndarray) -> list[np.ndarray]:
        parts, start = [], 0
        for shape in self.shapes:
            size = int(np.prod(shape))
            parts.append(flat[start : start + size].reshape(shape))
            start += size
        return parts

    def loss_and_gradient(
        self, x: np.ndarray, died: np.ndarray, copies: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """``copies`` (fits x lives) is how often each fit resampled each life."""
        a, b, c, d, e, f = self.layers
        one = np.maximum(x @ a + b, 0)
        two = np.maximum(one @ c + d, 0)
        score = (two @ e + f)[..., 0]
        chance = 1 / (1 + np.exp(-score))
        soft = np.logaddexp(0, score)
        if self.head == "sigmoid":
            loss, slope = np.where(died, soft - score, soft), chance - died
        else:
            risk = soft - np.log(1 - BACKGROUND)
            p = -np.expm1(-risk)
            loss = np.where(died, -np.log(p), risk)
            slope = np.where(died, -(1 - p) / p, 1.0) * chance
        scale = copies / copies.size
        gradient = np.zeros_like(self.flat)
        ga, gb, gc, gd, ge, gf = self._split(gradient)
        up = (slope * scale)[..., None].astype(self.flat.dtype)
        ge[:], gf[:] = two.transpose(0, 2, 1) @ up, up.sum(axis=1, keepdims=True)
        up = (up @ e.transpose(0, 2, 1)) * (two > 0)
        gc[:], gd[:] = one.transpose(0, 2, 1) @ up, up.sum(axis=1, keepdims=True)
        up = (up @ c.transpose(0, 2, 1)) * (one > 0)
        ga[:], gb[:] = x.T @ up, up.sum(axis=1, keepdims=True)
        return float((loss * scale).sum()), gradient

    def learn(self, x: np.ndarray, died: np.ndarray) -> None:
        copies = self.rng.poisson(1, (len(x), self.fits))
        self.past = [*self.past, (x.astype(np.float32), died, copies)][-self.memory :]
        lives, dead, copies = map(np.concatenate, zip(*self.past, strict=True))
        for _ in range(self.rounds):
            pick = self.rng.integers(0, len(lives), self.batch)
            _, g = self.loss_and_gradient(lives[pick], dead[pick], copies[pick].T)
            self.steps += 1
            self.mean += 0.1 * (g - self.mean)
            self.square += 0.001 * (g * g - self.square)
            size = np.sqrt(self.square / (1 - 0.999**self.steps)) + 1e-8
            self.flat *= 1 - self.rate * self.decay
            self.flat -= self.rate / (1 - 0.9**self.steps) * self.mean / size

    def _log_survival(self, x: np.ndarray, layers: list[np.ndarray]) -> np.ndarray:
        a, b, c, d, e, f = layers
        hidden = np.maximum(np.maximum(x @ a + b, 0) @ c + d, 0)
        extra = np.log(1 - BACKGROUND) if self.head == "hazard" else 0.0
        return extra - np.logaddexp(0, (hidden @ e + f)[..., 0])

    def beliefs(self) -> LogSurvival:
        trusted = self.rng.integers(0, self.fits, VILLAGERS)
        groups = [
            (np.flatnonzero(trusted == k), [part[k] for part in self.layers])
            for k in range(self.fits)
        ]

        def log_survival(x: np.ndarray) -> np.ndarray:
            x, out = x.astype(np.float32), np.zeros(len(x))
            for rows, layers in groups:
                out[rows] = self._log_survival(x[rows], layers)
            return out

        return log_survival

    def ask(self, x: np.ndarray) -> np.ndarray:
        return -self._log_survival(x.astype(np.float32), self.layers).mean(axis=0)
