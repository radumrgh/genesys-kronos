"""What somebody who holds only principles eats at pits nobody has seen.

The reader sees the look of a pit and nothing else, and cooks one recipe there. Its score
is the true expected food per tick of work, as a share of the oracle's at the same pit.
Besides the free choice among all recipes, two menus are scored: 40 recipes near good food
and 40 odd ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from kronos_lab.experiments.price_of_copying.craft import (
    CODES, HIDDEN, SETTINGS, STEPS, agents, physics_at, ticks, world,
)
from kronos_lab.experiments.price_of_copying.fitter import (
    NUMBERS, ROOT_SD, cook, root_guess, slopes, truth, unpack,
)

UNSEEN = 5000  # numbers of pits that no run of any length can reach
MENU = 40


def random_recipes(rng: np.random.Generator, how_many: int) -> np.ndarray:
    """Recipes as the prototype's random cook makes them."""
    return np.array([agents.tidy(rng.integers(0, CODES, rng.integers(0, STEPS + 1)))
                     for _ in range(how_many)])


@dataclass(frozen=True)
class Exam:
    """Unseen pits of one valley. Only the looks are shown to the reader."""

    looks: np.ndarray
    roots: np.ndarray
    truths: np.ndarray  # principles that rule at each pit
    best: np.ndarray  # the oracle's food per tick
    near: np.ndarray  # menus, (pits, MENU, STEPS)
    odd: np.ndarray


@lru_cache(maxsize=4)
def exam(seed: int, pits: int = 16, null: bool = False) -> Exam:
    looks, roots, truths, best, near, odd = [], [], [], [], [], []
    rng = np.random.default_rng([seed, 41])
    common = physics_at(seed, 0, False)
    for i in range(pits):
        root, look = common.pit(UNSEEN + i)
        physics = physics_at(seed, UNSEEN + i, null)
        recipe, _, rate = world.best_recipe(physics, root)
        menu = {}
        while len(menu) < MENU:
            changed = agents.mutate(recipe, rng)
            for _ in range(rng.integers(0, 3)):
                changed = agents.mutate(changed, rng)
            menu[tuple(changed)] = None
        looks.append(look)
        roots.append(root)
        truths.append(truth(physics))
        best.append(rate)
        near.append(list(menu))
        odd.append(random_recipes(rng, MENU))
    return Exam(*(np.array(z) for z in (looks, roots, truths, best, near, odd)))


def true_rate(test: Exam, pit: int, recipes: np.ndarray) -> np.ndarray:
    """Expected food per tick at one unseen pit, averaged over batches."""
    batch = SETTINGS.batch * np.random.default_rng(0).standard_normal((64, 1, HIDDEN))
    food = np.exp(cook(test.truths[pit], test.roots[pit] + batch, recipes[None])).mean(0)
    return food / ticks(recipes)


def leaders(numbers: np.ndarray, root: np.ndarray, top: int = 60) -> np.ndarray:
    """The best of all 271,453 recipes for one root, if the principles were ``numbers``."""
    b, b2, g, h, _ = unpack(numbers.astype("f4"))
    beta, base, scale = np.float32(SETTINGS.beta), np.float32(SETTINGS.base), np.float32(SETTINGS.width**-2)
    level, found = root.astype("f4")[None], []
    for step in range(STEPS + 1):
        far = 1 + (level * level).sum(-1) * scale
        rate = (base + 1 / (far * far)) / np.float32(SETTINGS.t_gather + 1 + step)
        for q in np.argpartition(-rate, min(top, len(rate) - 1))[:top]:
            found.append((rate[q], step, q))
        if step < STEPS:
            gate = 1 / (1 + np.exp(np.clip(beta * (h - level @ g.T), -40, 40)))  # (roots, treatments)
            push = gate[..., None] * (b - b2) + b2
            after = level[:, None, None] + push[:, :, None] * world.DOSE[:, None]
            level = after.reshape(-1, HIDDEN)
    recipes = []
    for _, step, q in sorted(found, key=lambda z: -z[0])[:top]:
        recipe = [-1] * STEPS
        for j in range(step - 1, -1, -1):
            recipe[j], q = q % CODES, q // CODES
        recipes.append(recipe)
    return np.array(recipes)


def opening(numbers: np.ndarray, cloud: np.ndarray, test: Exam, seed: int = 0) -> dict[str, float]:
    """Scores of a reader who holds ``cloud``, draws of what the principles may be."""
    rng, share = np.random.default_rng([seed, 51]), {"free": [], "near": [], "odd": []}
    for pit, look in enumerate(test.looks):
        guess = root_guess(look)
        roots = guess + ROOT_SD * rng.standard_normal((len(cloud), HIDDEN))
        pools = {
            "free": np.unique(np.concatenate([leaders(numbers, guess),
                                              leaders(cloud[-1], roots[0])]), axis=0),
            "near": test.near[pit], "odd": test.odd[pit],
        }
        menu = np.concatenate(list(pools.values()))
        hoped = np.mean([np.exp(cook(z, x[None], menu)) for z, x in zip(cloud, roots)], 0)
        rate, real = hoped / ticks(menu), true_rate(test, pit, menu) / test.best[pit]
        begin = 0
        for name, pool in pools.items():
            part = slice(begin, begin + len(pool))
            share[name].append(real[part][rate[part].argmax()])
            begin += len(pool)
    return {name: float(np.mean(v)) for name, v in share.items()}


def openness(cover: np.ndarray, test: Exam) -> dict[str, float]:
    """How much is still open about the food of new recipes at new pits (direct measure).

    What one more pot there would teach about the principles, in nats per pot, at the true
    principles and roots: 0 when the food is known up to luck. Food cannot tell a rotated
    hidden state from the real one, so this is asked of food and never of the 78 numbers.
    """
    out = {}
    for name, menus in (("near", test.near), ("odd", test.odd)):
        total = []
        for pit, menu in enumerate(menus):
            _, move = slopes(test.truths[pit], np.repeat(test.roots[pit][None], MENU, 0), menu)
            move = move[:, :NUMBERS]
            open_ = np.einsum("in,nm,im->i", move, cover, move)
            total.append(np.log1p(open_ / SETTINGS.luck**2).mean() / 2)
        out[name] = float(np.mean(total))
    return out
