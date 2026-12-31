"""Instrument 1: the principles worked out from a set of pots by somebody told their form.

This is a measuring device and not a villager. It knows the equations of the valley, what
treatments do in general and how large luck and batch differences are. It does not know the
78 numbers of this valley or the hidden condition of a pit.

The noise is the world's own. Luck multiplies the food. A batch differs a little from its
pit, and how much that matters depends on the recipe. So one more pot of a known recipe
always teaches what it teaches in the world, and nothing caps it. Repeats are added up only
because, with this noise, count, mean and scatter lose nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kronos_lab.experiments.price_of_copying.craft import (
    HIDDEN, MEAN_ROOT, SETTINGS, STRENGTHS, TREATMENTS, Pots, world,
)

K, H = TREATMENTS, HIDDEN
NUMBERS = 3 * K * H + K  # the 78 principles
PRIOR_MEAN = np.concatenate([world.B0.ravel(), world.B1.ravel(), world.G0.ravel(), world.H0])
PRIOR_SD = np.concatenate([np.full(3 * K * H, SETTINGS.phys * 0.7), np.full(K, SETTINGS.phys * 0.5)])
DOSE = world.DOSE.astype(float)
NARROW = 1 / (1 / SETTINGS.spread**2 + 1 / SETTINGS.see**2)
ROOT_SD = np.array([NARROW**0.5] * 2 + [SETTINGS.spread] * 2)
HOPELESS = 15  # misfit above the best at which a hop is given up after five steps
UNLIKELY = 12  # accounts this much worse than the best get no draws
# eight points that carry the mean and spread of the batch noise
CORNERS = np.concatenate([np.eye(H), -np.eye(H)]) * SETTINGS.batch * H**0.5


def root_guess(look: np.ndarray) -> np.ndarray:
    """What the look of a pit says about its hidden condition."""
    seen = (MEAN_ROOT[:2] / SETTINGS.spread**2 + np.asarray(look) / SETTINGS.see**2) * NARROW
    return np.concatenate([seen, MEAN_ROOT[2:]])


def unpack(numbers: np.ndarray):
    """B, B2, unit G, H and the length of the raw G, over any leading axes."""
    lead, size = numbers.shape[:-1], K * H
    b, b2, g = (numbers[..., i * size:(i + 1) * size].reshape(*lead, K, H) for i in range(3))
    length = np.linalg.norm(g, axis=-1, keepdims=True)
    return b, b2, g / length, numbers[..., 3 * size:], length


def truth(physics) -> np.ndarray:
    return np.concatenate([physics.B.ravel(), physics.B2.ravel(), physics.G.ravel(), physics.H]
                          ).astype(float)


def log_food(x: np.ndarray) -> np.ndarray:
    return np.log(SETTINGS.base + (1 + (x * x).sum(-1) / SETTINGS.width**2) ** -2)


def _plan(recipes: np.ndarray):
    """Treatment and strength of every step; no step is a treatment of strength 0."""
    codes = np.moveaxis(recipes, -1, 0)
    treatment = np.maximum(codes, 0) // STRENGTHS
    return treatment, np.where(codes >= 0, DOSE[np.maximum(codes, 0) % STRENGTHS], 0.0)


def _gate(lean, line):
    return 1 / (1 + np.exp(np.clip(SETTINGS.beta * (line - lean), -40, 40)))


def cook(numbers: np.ndarray, x: np.ndarray, recipes: np.ndarray) -> np.ndarray:
    """Log food for roots ``x`` (..., 4) and recipes broadcast against them."""
    return _cook(numbers, x, _plan(recipes))


def _cook(numbers, x, plan) -> np.ndarray:
    b, b2, g, h, _ = unpack(numbers)
    x = [x[..., i] for i in range(H)]
    for k, dose in zip(*plan):
        gate = _gate(sum(g[:, i][k] * x[i] for i in range(H)), h[k])
        one, two = dose * gate, dose * (1 - gate)
        x = [x[i] + one * b[:, i][k] + two * b2[:, i][k] for i in range(H)]
    far = 1 + sum(v * v for v in x) / SETTINGS.width**2
    return np.log(SETTINGS.base + 1 / (far * far))


def slopes(numbers: np.ndarray, x: np.ndarray, recipes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log food, and how it changes with the 78 numbers and with the root itself."""
    b, b2, g, h, length = unpack(numbers)
    x, size, trace = x.astype(float), K * H, []
    for k, dose in zip(*_plan(recipes)):
        lean = (g[k] * x).sum(-1)
        gate = _gate(lean, h[k])
        trace.append((k, dose, x, lean, gate))
        x = x + (dose * gate)[:, None] * b[k] + (dose * (1 - gate))[:, None] * b2[k]
    far = 1 + (x * x).sum(-1) / SETTINGS.width**2
    food = SETTINGS.base + far**-2
    pull = -4 * x / SETTINGS.width**2 * (far**-3 / food)[:, None]  # slope along the condition
    out, rows = np.zeros((len(x), NUMBERS + H)), np.arange(len(x))
    for k, dose, before, lean, gate in reversed(trace):
        turn = SETTINGS.beta * dose * gate * (1 - gate) * (pull * (b[k] - b2[k])).sum(-1)
        column = k[:, None] * H + np.arange(H)
        out[rows[:, None], column] += (dose * gate)[:, None] * pull
        out[rows[:, None], size + column] += (dose * (1 - gate))[:, None] * pull
        out[rows[:, None], 2 * size + column] += (
            turn[:, None] * (before - lean[:, None] * g[k]) / length[k])
        out[rows, 3 * size + k] -= turn
        pull = pull + turn[:, None] * g[k]
    out[:, NUMBERS:] = pull
    return np.log(food), out


@dataclass(frozen=True)
class Evidence:
    """Pots added up per pit and recipe: how many, mean log food, scatter around it."""

    pits: np.ndarray  # number of each pit
    guess: np.ndarray  # what its look says
    pit: np.ndarray  # row of each distinct pot in ``pits``
    recipe: np.ndarray
    count: np.ndarray
    mean: np.ndarray
    scatter: np.ndarray


def add_up(pots: Pots, looks) -> Evidence:
    pits, where = np.unique(pots.pit, return_inverse=True)
    table, inverse, count = np.unique(np.column_stack([where, pots.recipe]), axis=0,
                                      return_inverse=True, return_counts=True)
    inverse, value = inverse.ravel(), np.log(pots.food) + SETTINGS.luck**2 / 2
    mean = np.bincount(inverse, value) / count
    scatter = np.bincount(inverse, (value - mean[inverse]) ** 2)
    guess = np.array([root_guess(looks[int(pit)]) for pit in pits])
    return Evidence(pits, guess, table[:, 0], table[:, 1:], count.astype(float), mean, scatter)


@dataclass(frozen=True)
class Fit:
    numbers: np.ndarray  # the best guess
    cloud: np.ndarray  # draws from what the pots leave possible
    misfit: float  # lower is better
    starts: np.ndarray  # misfit reached by every random start


class Fitter:
    def __init__(self, evidence: Evidence, floor: float = 0.0) -> None:
        self.e, self.floor = evidence, floor
        self.size = NUMBERS + H * len(evidence.pits)
        self.mean = np.concatenate([PRIOR_MEAN, evidence.guess.ravel()])
        self.sd = np.concatenate([PRIOR_SD, np.tile(ROOT_SD, len(evidence.pits))])
        self.plan = _plan(evidence.recipe)
        self.columns = NUMBERS + evidence.pit[:, None] * H + np.arange(H)

    def _roots(self, point):
        return point[NUMBERS:].reshape(-1, H)[self.e.pit]

    def expected(self, point):
        """Mean and variance of log food, over batches and luck."""
        spread = _cook(point[:NUMBERS], self._roots(point) + CORNERS[:, None], self.plan)
        centre = spread.mean(0)
        return centre, SETTINGS.luck**2 + ((spread - centre) ** 2).mean(0)

    def misfit(self, point, heat: float = 1.0) -> float:
        """Minus the log of prior times likelihood. ``heat`` below 1 weakens the pots."""
        e = self.e
        centre, variance = self.expected(point)
        if self.floor:  # an error that repeats cannot average away
            variance = variance + e.count * self.floor**2
        pots = (e.count * np.log(variance) + (e.scatter + e.count * (e.mean - centre) ** 2)
                / variance).sum() / 2
        return heat * pots + (((point - self.mean) / self.sd) ** 2).sum() / 2

    def curvature(self, point):
        """Slope of the misfit, and the information of pots and prior together."""
        e = self.e
        centre, variance = self.expected(point)
        if self.floor:
            variance = variance + e.count * self.floor**2
        _, short = slopes(point[:NUMBERS], self._roots(point), e.recipe)
        full = np.zeros((len(e.pit), self.size))
        full[:, :NUMBERS] = short[:, :NUMBERS]
        full[np.arange(len(e.pit))[:, None], self.columns] = short[:, NUMBERS:]
        weight = e.count / variance
        return full.T @ (weight * (centre - e.mean)), (full * weight[:, None]).T @ full

    def descend(self, point, steps: int, heat: float = 1.0):
        """Damped Gauss-Newton until nothing is gained any more."""
        damping, now = 1.0, self.misfit(point, heat)
        slope = info = None
        for _ in range(steps):
            if slope is None:
                pull, info = self.curvature(point)
                slope = heat * pull + (point - self.mean) / self.sd**2
                info = heat * info
            scale = 1 / self.sd**2
            step = np.linalg.solve(info + np.diag(scale * (1 + damping)), slope)
            trial = point - step
            value = self.misfit(trial, heat)
            if value < now:
                gained, point, now, slope = now - value, trial, value, None
                damping = max(damping / 4, 1e-3)
                if gained < 0.01:
                    break
            else:
                damping *= 5
                if damping > 1e6:
                    break
        return point, now

    def start(self, rng: np.random.Generator | None):
        """Average physics, or a random valley of the known kind."""
        if rng is None:
            return self.mean.copy()
        return self.mean + 0.6 * self.sd * rng.standard_normal(self.size)

    def hop(self, rng: np.random.Generator, point, value):
        """Forget all about one treatment and work it out again."""
        k, size = rng.integers(K), K * H
        forget = np.concatenate([np.arange(H) + k * H + i * size for i in range(3)] + [[3 * size + k]])
        trial = point.copy()
        trial[forget] = self.mean[forget] + self.sd[forget] * rng.standard_normal(len(forget))
        trial, _ = self.descend(trial, 8, heat=0.1)
        trial, reached = self.descend(trial, 5)
        if reached > value + HOPELESS:
            return trial, reached
        trial, reached = self.descend(trial, 40)
        return trial, reached

    def fit(self, seed: int, starts: int = 6, hops: int = 20, draws: int = 32) -> Fit:
        """The best of several random starts, then a few attempts to leave its hollow.

        Pots often leave two or more accounts of the valley open. All accounts that were
        found are kept, each with the weight that the pots and the prior give it.
        """
        rng = np.random.default_rng([seed, 31])
        found = []
        for i in range(starts):
            point = self.start(rng if i else None)
            for heat in (0.01, 0.03, 0.1, 0.3):  # let the pots speak up slowly
                point, _ = self.descend(point, 8, heat)
            found.append(self.descend(point, 50))
        starts_reached = np.array([z[1] for z in found])
        best = min(found, key=lambda z: z[1])
        for _ in range(hops):
            found.append(self.hop(rng, *best))
            best = min(best, found[-1], key=lambda z: z[1])
        return Fit(best[0][:NUMBERS], self.accounts(found, draws, rng), best[1], starts_reached)

    def accounts(self, found, draws: int, rng) -> np.ndarray:
        """Draws from all accounts, in proportion to how well each explains the pots."""
        least = min(z[1] for z in found)
        likely = [z for z in found if z[1] < least + UNLIKELY]
        apart: list = []  # the same account is often found many times
        for point, value in sorted(likely, key=lambda z: z[1]):
            if all(np.abs((point - other) / self.sd)[:NUMBERS].max() > 0.05 for other, _ in apart):
                apart.append((point, value))
        weight = []
        for point, value in apart:
            info = self.curvature(point)[1] + np.diag(1 / self.sd**2)
            weight.append(-value - np.linalg.slogdet(info)[1] / 2)
        weight = np.exp(np.array(weight) - max(weight))
        share = rng.multinomial(draws, weight / weight.sum())
        return np.concatenate([self.cloud(point, n, rng) for (point, _), n in zip(apart, share) if n])

    def fit_from(self, point, seed: int, draws: int = 32) -> Fit:
        """Start from the truth: shows what the pots hold when finding it is no problem."""
        point, reached = self.descend(point, 50)
        rng = np.random.default_rng([seed, 32])
        return Fit(point[:NUMBERS], self.cloud(point, draws, rng), reached, np.array([reached]))

    def doubt_left(self, point) -> np.ndarray:
        """Covariance of the 78 numbers after these pots, near ``point``."""
        info = self.curvature(point)[1] + np.diag(1 / self.sd**2)
        return np.linalg.inv(info)[:NUMBERS, :NUMBERS]

    def cloud(self, point, draws: int, rng) -> np.ndarray:
        cover = np.linalg.cholesky(self.curvature(point)[1] + np.diag(1 / self.sd**2))
        noise = np.linalg.solve(cover.T, rng.standard_normal((self.size, draws)))
        return point[:NUMBERS] + noise[:NUMBERS].T
