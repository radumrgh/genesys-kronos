"""Sets of pots that differ only in the choice of recipe, and simple measures of coverage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache

import numpy as np

from kronos_lab.experiments.price_of_copying.craft import (
    CODES, HIDDEN, SETTINGS, STEPS, STRENGTHS, TREATMENTS, Pots, agents, physics_at,
)
from kronos_lab.experiments.price_of_copying.fitter import cook, truth
from kronos_lab.experiments.price_of_copying.score import random_recipes

GOOD_FOOD = 0.25  # a raw pot gives 0.03, the best about 1


# --- the same pits, the same number of pots at each ---------------------------------


def quotas(runs: Sequence[Pots], total: int) -> dict[int, int]:
    """Pots to take from every pit, so that every village can fill the quota."""
    counts = [dict(zip(*np.unique(run.pit, return_counts=True))) for run in runs]
    pits = sorted(set.intersection(*(set(c) for c in counts)))
    least = np.array([min(c[p] for c in counts) for p in pits], float)
    total = min(total, int(least.sum()))  # villages that share few pits share few pots
    ideal = least * total / least.sum()
    take = np.floor(ideal).astype(int)
    take[np.argsort(take - ideal)[: total - take.sum()]] += 1
    return {int(p): int(n) for p, n in zip(pits, take) if n}


def matched(pots: Pots, quota: Mapping[int, int], rng: np.random.Generator) -> Pots:
    rows = [rng.choice(np.flatnonzero(pots.pit == pit), n, replace=False)
            for pit, n in quota.items()]
    return pots.take(np.sort(np.concatenate(rows)))


# --- pots that nobody cooked: controls ------------------------------------------------


def boil(seed: int, pit: np.ndarray, recipe: np.ndarray, rng) -> Pots:
    """Cook these recipes in the real valley, with its batches and its luck."""
    physics = physics_at(seed, 0, False)
    roots = np.array([physics.pit(int(p))[0] for p in pit]).astype(float)
    roots = roots + SETTINGS.batch * rng.standard_normal((len(pit), HIDDEN))
    luck = SETTINGS.luck * rng.standard_normal(len(pit)) - SETTINGS.luck**2 / 2
    return Pots(pit, recipe, np.exp(cook(truth(physics), roots, recipe) + luck))


def at_random_null(seed: int, like: Pots, rng) -> Pots:
    """Random recipes where every pit has its own principles."""
    recipe, food = random_recipes(rng, len(like)), np.empty(len(like))
    for pit in np.unique(like.pit):
        here = like.pit == pit
        root = physics_at(seed, 0, False).pit(int(pit))[0].astype(float)
        roots = root + SETTINGS.batch * rng.standard_normal((here.sum(), HIDDEN))
        luck = SETTINGS.luck * rng.standard_normal(here.sum()) - SETTINGS.luck**2 / 2
        food[here] = np.exp(cook(truth(physics_at(seed, int(pit), True)), roots, recipe[here]) + luck)
    return Pots(like.pit, recipe, food)


def names(recipe: np.ndarray) -> np.ndarray:
    return (recipe + 1) @ agents.PW


def distinct_per_pit(pots: Pots) -> dict[int, int]:
    return {int(p): len(np.unique(names(pots.recipe[pots.pit == p]))) for p in np.unique(pots.pit)}


def at_random(seed: int, like: Pots, rng) -> Pots:
    """Random recipes at the same pits."""
    return boil(seed, like.pit, random_recipes(rng, len(like)), rng)


def narrow(seed: int, village: Pots, rng) -> Pots:
    """Repeated exactly as the village repeats, but the recipes themselves are random."""
    recipe = village.recipe.copy()
    for pit in np.unique(village.pit):
        here = np.flatnonzero(village.pit == pit)
        _, which = np.unique(names(village.recipe[here]), return_inverse=True)
        fresh = {}
        while len(fresh) <= which.max():
            fresh.setdefault(tuple(random_recipes(rng, 1)[0]))
        recipe[here] = np.array(list(fresh))[which.ravel()]
    return boil(seed, village.pit, recipe, rng)


def changed(seed: int, village: Pots, varied: Mapping[int, int], rng) -> Pots:
    """The village's pots, repeats altered at random until as many are distinct as in ``varied``."""
    recipe, touched = village.recipe.copy(), np.zeros(len(village), bool)
    for pit, target in varied.items():
        here = np.flatnonzero(village.pit == pit)
        count: dict[tuple, int] = {}
        for i in here:
            count[tuple(recipe[i])] = count.get(tuple(recipe[i]), 0) + 1
        while len(count) < min(target, len(here)):
            i = rng.choice(here)
            old, new = tuple(recipe[i]), tuple(agents.mutate(recipe[i], rng))
            if count[old] > 1:
                count[old] -= 1
                count[new] = count.get(new, 0) + 1
                recipe[i], touched[i] = new, True
    fresh = boil(seed, village.pit, recipe, rng)
    return Pots(village.pit, recipe, np.where(touched, fresh.food, village.food))


def varied_and_good(seed: int, village: Pots, varied: Mapping[int, int], rng) -> Pots:
    """As many distinct pots as in ``varied``, but as successful as the village's.

    Every pot of the village is replaced by another recipe that promises the same food at
    that pit, with the same number of steps where one is left. This uses the true
    principles: it is a control and nobody in the valley could do it.
    """
    physics, recipe = physics_at(seed, 0, False), village.recipe.copy()
    table = every_recipe()
    steps = (table >= 0).sum(1)
    for pit, target in varied.items():
        here = np.flatnonzero(village.pit == pit)
        promise = promises(seed, int(pit))
        wanted = cook(truth(physics), physics.pit(int(pit))[0].astype(float)[None],
                      village.recipe[here])
        order = np.argsort(promise + 1e-9 * rng.random(len(promise)))
        free = np.ones(len(table), bool)
        chosen = rng.permutation(len(here))
        first, rest = chosen[:target], chosen[target:]
        for i in first:
            middle = np.searchsorted(promise[order], wanted[i])
            window = order[max(middle - 400, 0):middle + 400]
            near = window[free[window] & (np.abs(promise[window] - wanted[i]) < 0.1)]
            same = near[steps[near] == (village.recipe[here[i]] >= 0).sum()]
            pool = same if len(same) else near
            if not len(pool):
                open_ = window[free[window]]
                pool = open_[np.argsort(np.abs(promise[open_] - wanted[i]))[:1]]
            pick = rng.choice(pool)
            free[pick] = False
            recipe[here[i]] = table[pick]
        for i in rest:  # the few repeats that random cooking has as well
            twin = first[np.abs(wanted[first] - wanted[i]).argmin()]
            recipe[here[i]] = recipe[here[twin]]
    return boil(seed, village.pit, recipe, rng)


@lru_cache(maxsize=16)
def promises(seed: int, pit: int) -> np.ndarray:
    """Log food of every recipe at one pit, without batch or luck."""
    physics = physics_at(seed, 0, False)
    return cook(truth(physics), physics.pit(pit)[0].astype(float)[None], every_recipe())


_EVERY: list[np.ndarray] = []


def every_recipe() -> np.ndarray:
    if not _EVERY:
        parts = []
        for n in range(STEPS + 1):
            grid = np.indices((CODES,) * n).reshape(n, -1).T if n else np.zeros((1, 0), int)
            parts.append(np.pad(grid, ((0, 0), (0, STEPS - n)), constant_values=-1))
        _EVERY.append(np.concatenate(parts))
    return _EVERY[0]


# --- simple measures of coverage ------------------------------------------------------

MEASURES = ("pots", "distinct pots", "pits", "pots per pit", "spread of treatments",
            "order pairs", "good pots")


def effective(kinds: np.ndarray) -> float:
    """How many kinds there would be if all were equally common (exponent of the entropy)."""
    share = np.unique(kinds, return_counts=True)[1] / len(kinds) if len(kinds) else np.ones(1)
    return float(np.exp(-(share * np.log(share)).sum()))


def coverage(pits: np.ndarray, recipes: np.ndarray, kinds: np.ndarray, pairs: np.ndarray,
             good: float) -> np.ndarray:
    """What somebody could count who knows nothing about how treatments work."""
    distinct = len(np.unique(np.column_stack([pits, recipes]), axis=0))
    where = len(np.unique(pits))
    return np.array([np.log(len(pits)), np.log(distinct), np.log(where),
                     np.log(len(pits) / where), np.log(effective(kinds)),
                     np.log(effective(pairs)), good])


def craft_coverage(pots: Pots) -> np.ndarray:
    codes = pots.recipe
    treatment = codes // STRENGTHS
    follows = (codes[:, :-1] >= 0) & (codes[:, 1:] >= 0)
    pairs = (treatment[:, :-1] * TREATMENTS + treatment[:, 1:])[follows]
    return coverage(pots.pit, codes, codes[codes >= 0], pairs,
                    float((pots.food > GOOD_FOOD).mean()))


def as_list(measures: np.ndarray) -> list[float]:
    return [float(v) for v in measures]
