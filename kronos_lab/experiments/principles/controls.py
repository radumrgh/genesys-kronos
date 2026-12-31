"""What the learners are compared with: recipes without principles, and principles that are told."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from kronos_lab.experiments.principles import recipes
from kronos_lab.experiments.principles.adapter import prototype, valley_of
from kronos_lab.experiments.principles.valley import Heap, Lesson, Plan


PLAIN = 0.06  # food of a pot nobody knows anything about; the prototype's learners use the same


class Book:
    """Average food of every recipe that was eaten, seen from a pit with a given look.

    A pit counts by how much it looks like this one (``sight``; near 0 only the nearest pit
    counts), a pot by one. ``prior`` pots of poor food (``PLAIN``) are added, so that one lucky
    pot does not win. It only stores what was eaten.
    """

    def __init__(self, heap: Heap, settings: Mapping):
        self.heap, self.s = heap, settings
        self.rows, self.where = np.unique(recipes.number(heap.recipe), return_inverse=True)

    def food(self, look: np.ndarray) -> np.ndarray:
        gap = ((self.heap.look - look) ** 2).sum(1)
        alike = np.exp(-(gap - gap.min()) / (2 * self.s["sight"] ** 2))
        pots = np.bincount(self.where, alike * self.heap.count, len(self.rows))
        food = np.bincount(self.where, alike * self.heap.count * self.heap.food, len(self.rows))
        return (food + self.s["prior"] * PLAIN) / (pots + self.s["prior"])


def recipe_book(heap: Heap, settings: Mapping) -> Plan:
    """The control: the best average recipe, chosen by the look of the pit."""
    book = Book(heap, settings)
    ticks = recipes.ticks()[book.rows]

    def plan(look):
        food = book.food(look)
        best = int((food / ticks).argmax())
        return recipes.table()[book.rows[best]], float(food[best])

    return plan


class WithBook:
    """A learner that also keeps the book. What it promises is halfway between the two."""

    def __init__(self, learner, book: Book):
        self.learner, self.book = learner, book

    def promises(self, look, rows):
        stored = np.full(len(rows), PLAIN, np.float32)
        stored[np.searchsorted(rows, self.book.rows)] = self.book.food(look)
        return (self.learner.promises(look, rows) + torch.tensor(stored)) / 2


def _root(c, shift: np.ndarray, look: np.ndarray) -> np.ndarray:
    """The average root that looks like this, for someone who knows where roots usually lie."""
    root = c.raw * shift
    trust = 1 / (1 / c.spread**2 + 1 / c.see**2)
    root[:2] = trust * (root[:2] / c.spread**2 + look / c.see**2)
    return root.astype("f4")


def told_plan(physics) -> Plan:
    """What the prototype's ``told_prior`` villagers do with a physics, as a plan."""
    proto = prototype()
    c, shift = proto.config, np.array([1.3, -1.1, 0.9, -0.8])

    def plan(look):
        recipe, food, _ = proto.world.best_recipe(physics, _root(c, shift, look))
        return recipe, float(food)

    return plan


def told_but_careful(physics, heap: Heap) -> Plan:
    """The same villagers, but they cook only recipes that somebody ate."""
    proto = prototype()
    c, shift = proto.config, np.array([1.3, -1.1, 0.9, -0.8])
    rows = np.unique(recipes.number(heap.recipe))
    table, ticks = recipes.table()[rows], recipes.ticks()[rows]

    def plan(look):
        root = _root(c, shift, look)
        food = physics.cook(np.tile(root, (len(rows), 1)), table)
        best = int((food / ticks).argmax())
        return table[best], float(food[best])

    return plan


def told_fit(lesson: Lesson, seed: int):
    """The prototype's fitter. It is told the equations, and more: what treatments do on
    average over all valleys, how far valleys stray from that, and where pits lie on average."""
    pots = list(zip(lesson.pit.tolist(), lesson.recipe, lesson.food.tolist(), strict=True))
    return prototype().principles.fit(pots, lesson.looks, prototype().config,
                                      seed=valley_of(seed))[0]
