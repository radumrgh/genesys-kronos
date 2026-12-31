"""What the learners are compared with: recipes without principles, and principles that are told."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from kronos_lab.experiments.principles import recipes
from kronos_lab.experiments.principles.adapter import prototype, valley_of
from kronos_lab.experiments.principles.valley import Heap, Lesson, Plan


def recipe_book(heap: Heap, settings: Mapping) -> Plan:
    """The best average recipes, chosen by the look of the pit. It only stores what was eaten.

    The food of a recipe is its average over the pits where it was eaten. A pit counts by how
    much it looks like this one (``sight``; near 0 it is the nearest pit alone), a pot by one.
    ``prior`` pots of poor food (``PLAIN``) are added, so that one lucky pot does not win.
    """
    rows, where = np.unique(recipes.number(heap.recipe), return_inverse=True)
    ticks = recipes.ticks()[rows]

    def plan(look):
        gap = ((heap.look - look) ** 2).sum(1)
        alike = np.exp(-(gap - gap.min()) / (2 * settings["sight"] ** 2))
        pots = np.bincount(where, alike * heap.count, len(rows))
        food = np.bincount(where, alike * heap.count * heap.food, len(rows))
        food = (food + settings["prior"] * PLAIN) / (pots + settings["prior"])
        best = int((food / ticks).argmax())
        return recipes.table()[rows[best]], float(food[best])

    return plan


PLAIN = 0.06  # food of a pot nobody knows anything about; the prototype's learners use the same


def told_plan(physics) -> Plan:
    """What the prototype's ``told_prior`` villagers do with a physics, as a plan."""
    proto = prototype()
    c, shift = proto.config, np.array([1.3, -1.1, 0.9, -0.8])

    def plan(look):
        root = c.raw * shift
        trust = 1 / (1 / c.spread**2 + 1 / c.see**2)
        root[:2] = trust * (root[:2] / c.spread**2 + look / c.see**2)
        recipe, food, _ = proto.world.best_recipe(physics, root.astype("f4"))
        return recipe, float(food)

    return plan


def told_fit(lesson: Lesson, seed: int):
    """The prototype's fitter. It is told the equations, and more: what treatments do on
    average over all valleys, how far valleys stray from that, and where pits lie on average."""
    pots = list(zip(lesson.pit.tolist(), lesson.recipe, lesson.food.tolist(), strict=True))
    return prototype().principles.fit(pots, lesson.looks, prototype().config,
                                      seed=valley_of(seed))[0]
