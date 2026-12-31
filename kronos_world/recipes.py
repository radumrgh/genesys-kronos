"""Handling recipes, and the instinct every learner is born with."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from typing import NamedTuple

import numpy as np

from kronos_world.physics import CODES, MAX_STEPS, NOTHING, STRENGTHS

_PLACES = [(1 + CODES) ** place for place in range(MAX_STEPS)]


def recipe_number(recipe) -> int:
    """One number per recipe, to look it up by."""
    return sum((int(code) + 1) * place for code, place in zip(recipe, _PLACES))


def count_steps(recipe) -> int:
    return sum(1 for code in recipe if code >= 0)


def tidy(recipe) -> np.ndarray:
    """The steps moved to the front, the rest filled with ``NOTHING``."""
    steps = [code for code in recipe if code >= 0][:MAX_STEPS]
    return np.array(steps + [NOTHING] * (MAX_STEPS - len(steps)))


def vary(recipe, random: np.random.Generator) -> np.ndarray:
    """A neighbour: another strength, treatment or order, a step more or a step less."""
    steps = [code for code in recipe if code >= 0]
    choice = random.random()
    if steps and choice < 0.35:
        place = random.integers(len(steps))
        strength = (steps[place] % STRENGTHS + random.integers(1, STRENGTHS)) % STRENGTHS
        steps[place] = steps[place] // STRENGTHS * STRENGTHS + strength
    elif steps and choice < 0.6:
        code = random.integers(CODES)
        steps[random.integers(len(steps))] = code
    elif steps and choice < 0.7 and len(steps) > 1:
        place = random.integers(len(steps) - 1)
        steps[place], steps[place + 1] = steps[place + 1], steps[place]
    elif choice < 0.9 and len(steps) < MAX_STEPS:
        place = random.integers(len(steps) + 1)
        steps.insert(place, random.integers(CODES))
    elif steps:
        steps.pop(random.integers(len(steps)))
    return tidy(steps)


class Instinct(NamedTuple):
    recipe: np.ndarray
    food: float
    number: int
    steps: int


@lru_cache(maxsize=1)
def _instinct_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with files("kronos_world").joinpath("instinct.npz").open("rb") as handle:
        table = np.load(handle)
        return table["grid"], table["rec"], table["y"]


@lru_cache(maxsize=4096)
def _instinct(first: float, second: float) -> Instinct:
    grid, recipes, food = _instinct_table()
    nearest = ((grid - np.array([first, second], "f4")) ** 2).sum(1).argmin()
    recipe = recipes[nearest]
    recipe.flags.writeable = False  # everyone is born with the same object
    return Instinct(recipe, float(food[nearest]), recipe_number(recipe), count_steps(recipe))


def instinct(look) -> Instinct:
    """The best recipe for a root of this look if nothing is known of this valley.

    Optimised over 40 other valleys by ``make_instinct.py`` of the prototype.
    """
    return _instinct(float(look[0]), float(look[1]))
