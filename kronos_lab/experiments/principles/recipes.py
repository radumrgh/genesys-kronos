"""Every recipe there is, as a tree: the children of recipe ``m`` are ``m`` plus one treatment.

There are 271,453 recipes of up to five steps out of twelve treatment-strengths. Row ``i`` of
``ALL`` is recipe ``i``; steps that are not taken are -1. The recipes of one length follow each
other, and within a length the last step changes fastest. So a model that carries a state from
step to step computes the state of every recipe once.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

STEPS, MOVES = 5, 12
FIRST = np.cumsum([0] + [MOVES**n for n in range(STEPS + 1)])  # where each length begins
COUNT = int(FIRST[-1])
FETCH_AND_EAT = 6  # ticks a pot takes besides its treatments


@lru_cache(maxsize=1)
def table() -> np.ndarray:
    """All recipes, one row each."""
    out = np.full((COUNT, STEPS), -1, np.int64)
    for n in range(1, STEPS + 1):
        code = np.arange(MOVES**n)
        for j in range(n):
            out[FIRST[n]:FIRST[n + 1], j] = code // MOVES ** (n - 1 - j) % MOVES
    return out


@lru_cache(maxsize=1)
def ticks() -> np.ndarray:
    return FETCH_AND_EAT + (table() >= 0).sum(1)


def number(recipes: np.ndarray) -> np.ndarray:
    """The row of each recipe in ``table()``; steps must come first and -1 last."""
    recipes = np.atleast_2d(recipes)
    length = (recipes >= 0).sum(1)
    code = np.zeros(len(recipes), np.int64)
    for j in range(STEPS):
        code = np.where(j < length, code * MOVES + recipes[:, j], code)
    return FIRST[length] + code


def one_change(rows: np.ndarray) -> np.ndarray:
    """Every recipe that one change away from ``rows``: a step replaced, added, dropped,
    or two neighbouring steps swapped. The rows themselves are included."""
    recipes, found = table()[rows], [np.asarray(rows)]
    length = (recipes >= 0).sum(1)
    for j in range(STEPS):
        has = recipes[length > j]
        for move in range(MOVES):
            changed = has.copy()
            changed[:, j] = move
            found.append(number(changed))
            room = recipes[(length >= j) & (length < STEPS)]
            found.append(number(np.insert(room, j, move, axis=1)[:, :STEPS]))
        shorter = np.delete(has, j, axis=1)
        found.append(number(np.pad(shorter, ((0, 0), (0, 1)), constant_values=-1)))
        if j:
            swapped = has.copy()
            swapped[:, [j - 1, j]] = swapped[:, [j, j - 1]]
            found.append(number(swapped))
    return np.unique(np.concatenate(found))


def within(rows: np.ndarray, changes: int) -> np.ndarray:
    """Every recipe at most ``changes`` changes away from one of ``rows``."""
    for _ in range(changes):
        rows = one_change(rows)
    return np.unique(rows)


class Paths:
    """The beginnings that a set of recipes shares, so that each is walked only once.

    ``levels[n]`` holds the parents (positions in level ``n - 1``) and the last steps of all
    beginnings of length ``n + 1`` that are needed. ``place`` finds each recipe in the row of
    all levels put after each other, the empty recipe first.
    """

    def __init__(self, rows: np.ndarray):
        chosen = table()[rows]
        length = (chosen >= 0).sum(1)
        below, self.levels, start = np.zeros(1, np.int64), [], 1
        self.place = np.zeros(len(rows), np.int64)
        for n in range(1, STEPS + 1):
            long = length >= n
            starts = np.where(np.arange(STEPS) < n, chosen, -1)
            code = number(starts)
            here = np.unique(code[long])
            parent = np.searchsorted(below, FIRST[n - 1] + (here - FIRST[n]) // MOVES)
            self.levels.append((parent, (here - FIRST[n]) % MOVES))
            ends = length == n
            self.place[ends] = start + np.searchsorted(here, code[ends])
            below, start = here, start + len(here)
