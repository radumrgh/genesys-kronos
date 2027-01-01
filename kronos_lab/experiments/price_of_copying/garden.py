"""A second world, linear, where what a set of pots teaches can be calculated.

A pit has a visible condition c of 8 numbers. A recipe sets each of 12 treatments to weak
or strong (-1 or 1). Its food is c.W.r plus noise. The 8 x 12 matrix W is the principle of
the valley: the same at every pit, for ever. As in Craft, a part of W is the same in all
valleys. Everybody is born knowing that part, and cooks by it at first. With normal numbers
and normal noise the belief about W after any set of pots is exact, and so is the food of a
reader at a new pit.

The reader takes the sign of what it expects of each treatment. Its expectation of one
effect is normal around the inborn one, with the variance that the pots took away. So the
expected food is the mean of the absolute value of that normal number. That is
``calculated`` below. It uses which recipes were cooked where, and not one result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erf

from kronos_lab.experiments.price_of_copying.pots import coverage
from village_sim.rng import stable_seed

SIGHT, TREATMENTS = 8, 12
PEOPLE, OPEN_PITS, LIFE = 50, 6, 150
STOCK = 4500
UNSEEN = 400
INBORN = 0.3  # share of the variance of W that is common to all valleys
OWN = (1 - INBORN) / SIGHT  # prior variance of each local number
EVERYWHERE = (INBORN / SIGHT) ** 0.5 * np.random.default_rng(424242).standard_normal((SIGHT, TREATMENTS))
TRY, WATCH, WANDER = 0.12, 0.10, 0.10  # as in Craft: vary, watch, go to another pit


@dataclass(frozen=True)
class Garden:
    noise: float = 6.0  # random recipes then leave as large a gap as in Craft (tuning valleys)
    ticks: int = 375  # pots per person, two and a half lives
    null: bool = False


class Valley:
    def __init__(self, seed: int, garden: Garden) -> None:
        self.seed, self.garden = stable_seed("garden", "price_of_copying", seed), garden
        self.common = self._draw(1)

    def _draw(self, *key: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, *key])
        return EVERYWHERE + OWN**0.5 * rng.standard_normal((SIGHT, TREATMENTS))

    def look(self, pit: int) -> np.ndarray:
        return np.random.default_rng([self.seed, 2, pit]).standard_normal(SIGHT)

    def stock(self, pit: int) -> int:
        rng = np.random.default_rng([self.seed, 3, pit])
        return int(STOCK * rng.uniform(0.5, 1.5) * (rng.random() if pit < OPEN_PITS else 1))

    def effects(self, pit: int) -> np.ndarray:
        """What each treatment adds to the food at this pit."""
        rule = self._draw(4, pit) if self.garden.null else self.common
        return self.look(pit) @ rule


def instinct(look: np.ndarray) -> np.ndarray:
    """What everybody is born to cook at a pit that looks like this."""
    return np.where(look @ EVERYWHERE >= 0, 1, -1)


@dataclass(frozen=True)
class Harvest:
    pit: np.ndarray
    recipe: np.ndarray  # (pots, TREATMENTS) of -1 and 1
    food: np.ndarray
    share: float = 0.0  # food as a share of the oracle's

    def take(self, rows) -> Harvest:
        return Harvest(self.pit[rows], self.recipe[rows], self.food[rows], self.share)


def live(valley: Valley, share: float, whom: str = "best fed") -> Harvest:
    """The same habits as in Craft: repeat the best, vary it a little, some watch others."""
    g = valley.garden
    rng = np.random.default_rng([valley.seed, 5])
    copies = np.zeros(PEOPLE, bool)
    copies[np.random.default_rng([valley.seed, 6]).permutation(PEOPLE)[: round(share * PEOPLE)]] = True
    opened = OPEN_PITS
    pits = np.arange(OPEN_PITS)
    left = np.array([valley.stock(p) for p in pits], float)
    effects = np.array([valley.effects(p) for p in pits])
    age = rng.integers(0, LIFE, PEOPLE)
    everyone = np.arange(PEOPLE)

    inborn = np.array([instinct(valley.look(p)) for p in pits])
    best = np.tile(inborn, (PEOPLE, 1, 1))  # each person's recipe at each open pit
    total, count = np.zeros((PEOPLE, OPEN_PITS)), np.zeros((PEOPLE, OPEN_PITS))
    fed = np.zeros(PEOPLE)
    last = np.full((PEOPLE, OPEN_PITS, TREATMENTS), 0)
    where, what, food, got, could = [], [], [], 0.0, 0.0
    for _ in range(g.ticks):
        hope = total / (count + 1)
        at = hope.argmax(1)
        wander = rng.random(PEOPLE) < WANDER
        at = np.where(wander, rng.integers(0, OPEN_PITS, PEOPLE), at)
        recipe = best[everyone, at].copy()
        draw = rng.random(PEOPLE)
        varies = draw < TRY
        flips = rng.integers(0, TREATMENTS, PEOPLE)
        recipe[varies, flips[varies]] *= -1
        shown = rng.integers(0, PEOPLE, (PEOPLE, 6))
        model = shown[:, 0] if whom == "anybody" else shown[everyone, fed[shown].argmax(1)]
        seen = last[model, at]
        watches = copies & (draw > 1 - WATCH) & (seen[:, 0] != 0) & (model != everyone)
        recipe[watches] = seen[watches]
        value = (effects[at] * recipe).sum(1)
        eaten = value + g.noise * rng.standard_normal(PEOPLE)
        got += value.sum()
        could += PEOPLE * np.abs(effects).sum(1).max()
        where.append(pits[at])
        what.append(recipe)
        food.append(eaten)
        # a new recipe that gave more than the old one is expected to give replaces it
        new = (recipe != best[everyone, at]).any(1)
        better = new & (eaten > hope[everyone, at])
        best[better, at[better]] = recipe[better]
        total[better, at[better]], count[better, at[better]] = eaten[better], 1
        same = ~new
        total[same, at[same]] += eaten[same]
        count[same, at[same]] += 1
        last[everyone, at] = recipe
        fed = 0.9 * fed + 0.1 * eaten
        np.subtract.at(left, at, 1)
        age += 1
        for i in np.flatnonzero(age >= LIFE):
            best[i], total[i], count[i] = inborn, 0, 0
            age[i], fed[i], last[i] = 0, 0, 0
        for q in np.flatnonzero(left <= 0):
            pits[q], left[q] = opened, valley.stock(opened)
            effects[q], inborn[q] = valley.effects(opened), instinct(valley.look(opened))
            best[:, q], total[:, q], count[:, q] = inborn[q], 0, 0
            last[:, q] = 0
            opened += 1
    return Harvest(np.concatenate(where), np.concatenate(what), np.concatenate(food), got / could)


# --- controls, as in Craft ------------------------------------------------------------

WEIGHTS = 1 << np.arange(TREATMENTS)


def names(recipe: np.ndarray) -> np.ndarray:
    return (recipe > 0) @ WEIGHTS


def spell(name: np.ndarray) -> np.ndarray:
    return np.where((np.asarray(name)[..., None] & WEIGHTS) > 0, 1, -1)


def boil(valley: Valley, pit: np.ndarray, recipe: np.ndarray, rng) -> Harvest:
    effects = {int(p): valley.effects(int(p)) for p in np.unique(pit)}
    value = np.array([effects[int(p)] @ r for p, r in zip(pit, recipe)])
    return Harvest(pit, recipe, value + valley.garden.noise * rng.standard_normal(len(pit)))


def at_random(valley: Valley, like: Harvest, rng) -> Harvest:
    return boil(valley, like.pit, rng.choice([-1, 1], (len(like.pit), TREATMENTS)), rng)


def narrow(valley: Valley, village: Harvest, rng) -> Harvest:
    recipe = village.recipe.copy()
    for pit in np.unique(village.pit):
        here = np.flatnonzero(village.pit == pit)
        _, which = np.unique(names(village.recipe[here]), return_inverse=True)
        recipe[here] = spell(rng.permutation(1 << TREATMENTS)[: which.max() + 1])[which.ravel()]
    return boil(valley, village.pit, recipe, rng)


def varied_and_good(valley: Valley, village: Harvest, varied: Harvest, rng) -> Harvest:
    recipe, table = village.recipe.copy(), spell(np.arange(1 << TREATMENTS))
    for pit in np.unique(village.pit):
        here = rng.permutation(np.flatnonzero(village.pit == pit))
        target = len(np.unique(names(varied.recipe[varied.pit == pit])))
        promise = table @ valley.effects(int(pit))
        wanted = village.recipe[here] @ valley.effects(int(pit))
        free = np.ones(len(table))
        for i in range(target):
            pick = (np.abs(promise - wanted[i]) + 1e9 * (free == 0)).argmin()
            free[pick] = 0
            recipe[here[i]] = table[pick]
        for i in range(target, len(here)):
            recipe[here[i]] = recipe[here[np.abs(wanted[:target] - wanted[i]).argmin()]]
    return boil(valley, village.pit, recipe, rng)


def changed(valley: Valley, village: Harvest, varied: Harvest, rng) -> Harvest:
    recipe, touched = village.recipe.copy(), np.zeros(len(village.pit), bool)
    for pit in np.unique(village.pit):
        here = np.flatnonzero(village.pit == pit)
        target = len(np.unique(names(varied.recipe[varied.pit == pit])))
        count = dict(zip(*np.unique(names(recipe[here]), return_counts=True)))
        while len(count) < target:
            i = rng.choice(here)
            old = int(names(recipe[i]))
            new = old ^ (1 << int(rng.integers(TREATMENTS)))
            if count[old] > 1:
                count[old] -= 1
                count[new] = count.get(new, 0) + 1
                recipe[i], touched[i] = spell(new), True
    fresh = boil(valley, village.pit, recipe, rng)
    return Harvest(village.pit, recipe, np.where(touched, fresh.food, village.food))


# --- what the pots teach, exactly -------------------------------------------------------


def lesson(valley: Valley, pots: Harvest) -> dict[str, float]:
    """Knowledge as measured with the results, and as calculated without them."""
    looks = {int(p): valley.look(int(p)) for p in np.unique(pots.pit)}
    sight = np.array([looks[int(p)] for p in pots.pit]).reshape(-1, SIGHT)
    design = (sight[:, :, None] * pots.recipe[:, None, :]).reshape(len(sight), -1)
    precision = design.T @ design / valley.garden.noise**2 + np.eye(SIGHT * TREATMENTS) / OWN
    cover = np.linalg.inv(precision)
    news = pots.food - design @ EVERYWHERE.ravel()
    rule = EVERYWHERE + (cover @ (design.T @ news) / valley.garden.noise**2).reshape(
        SIGHT, TREATMENTS)
    new = 1_000_000 + np.arange(UNSEEN)
    sights = np.array([valley.look(int(p)) for p in new])
    real = np.array([valley.effects(int(p)) for p in new])
    eaten = (real * np.where(sights @ rule >= 0, 1, -1)).sum(1)
    blocks = cover.reshape(SIGHT, TREATMENTS, SIGHT, TREATMENTS)
    open_ = np.einsum("pi,itjt,pj->pt", sights, blocks, sights)
    length, inborn = (sights**2).sum(1)[:, None], sights @ EVERYWHERE
    learned = np.clip(OWN * length - open_, 0, None)
    return {
        "knowledge": float(eaten.sum() / np.abs(real).sum()),
        "calculated": float(_size(inborn, learned).sum() / _size(inborn, OWN * length).sum()),
        "inborn": float((real * np.where(inborn >= 0, 1, -1)).sum() / np.abs(real).sum()),
    }


def _size(mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Mean absolute value of a normal number."""
    sd = np.sqrt(np.maximum(variance, 1e-12))
    ratio = mean / sd
    return sd * (2 / np.pi) ** 0.5 * np.exp(-(ratio**2) / 2) + mean * erf(ratio / 2**0.5)


def garden_coverage(pots: Harvest) -> np.ndarray:
    level = (pots.recipe > 0).astype(int)
    kinds = level + 2 * np.arange(TREATMENTS)
    pairs = 4 * np.arange(TREATMENTS - 1) + 2 * level[:, :-1] + level[:, 1:]
    half = 0.5 * np.quantile(pots.food, 0.95)
    return coverage(pots.pit, level, kinds.ravel(), pairs.ravel(), float((pots.food > half).mean()))
