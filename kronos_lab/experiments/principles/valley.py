"""One valley: the pots people ate in it, and how well villagers eat who cook by a given plan.

A plan is a function from the look of a pit to a recipe and the food it promises. Villagers with
a plan remember nothing: neither pits, nor pots, nor each other. This is how the reference
``told_prior`` of the prototype uses a fitted physics, so the scores are comparable.
"""

from __future__ import annotations

import os
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from kronos_lab.experiments.principles.adapter import prototype, valley_of
from kronos_lab.experiments.principles.recipes import FETCH_AND_EAT, number

Plan = Callable[[np.ndarray], tuple[np.ndarray, float]]
SOURCES = {  # what a learner is given: whose pots, and at most how many
    "life": ("alone", 150), "village1500": ("watch", 1500), "village15000": ("watch", 15000)}
LIVES_UNTIL, VILLAGE_UNTIL = 10_000, 3_300  # ticks watched to collect them
TICKS, SCORED_FROM = 10_000, 4_000
FRESH_PITS = range(200, 224)  # pit numbers no village reaches
FIRST_POTS = 100


@dataclass(frozen=True)
class Lesson:
    """Pots in the order they were eaten, and the look of every pit. This is all a learner gets."""

    pit: np.ndarray
    recipe: np.ndarray
    food: np.ndarray
    looks: dict[int, np.ndarray]


@dataclass(frozen=True)
class Heap:
    """A lesson with equal pots put together: one row per pit and recipe."""

    look: np.ndarray
    pit: np.ndarray  # 0, 1, ... in the order of pit numbers
    recipe: np.ndarray
    count: np.ndarray
    food: np.ndarray  # mean
    log_food: np.ndarray  # mean of the logarithm


def heap(lesson: Lesson) -> Heap:
    keys, where, count = np.unique(np.column_stack([lesson.pit, lesson.recipe]), axis=0,
                                   return_inverse=True, return_counts=True)
    where = where.ravel()

    def average(values):
        return np.bincount(where, values, len(keys)) / count

    names, pit = np.unique(keys[:, 0], return_inverse=True)
    looks = np.array([lesson.looks[int(name)] for name in names], np.float64)
    return Heap(looks[pit], pit, keys[:, 1:], count, average(lesson.food),
                average(np.log(lesson.food)))


def cached(name: str, make: Callable[[], object]):
    """Slow facts about a valley are kept on disk if ``PRINCIPLES_CACHE`` names a folder."""
    folder = os.environ.get("PRINCIPLES_CACHE")
    if not folder:
        return make()
    path = Path(folder) / f"{name}.pkl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}")
        part.write_bytes(pickle.dumps(make()))
        part.replace(path)
    return pickle.loads(path.read_bytes())


@lru_cache(maxsize=4)
def _pots(seed: int, who: str) -> tuple[list, dict]:
    proto, lonely = prototype(), who == "alone"
    until = LIVES_UNTIL if lonely else VILLAGE_UNTIL
    return cached(f"pots-{who}-{seed}", lambda: proto.principles.pots(
        who, valley_of(seed), proto.config, until, lonely))


def lesson(seed: int, source: str) -> Lesson:
    who, most = SOURCES[source]
    pots, looks = _pots(seed, who)
    pits, recipes, food = zip(*pots[:most], strict=True)
    return Lesson(np.array(pits), np.array(recipes), np.array(food),
                  {p: looks[p] for p in set(pits)})


@lru_cache(maxsize=64)
def physics(seed: int):
    """The true principles of the valley. Only references and scores may use them."""
    return prototype().world.Physics(valley_of(seed), prototype().config)


def rate(food: float, recipe: np.ndarray) -> float:
    return food / (FETCH_AND_EAT + (np.asarray(recipe) >= 0).sum())


class _Diary:
    """Passes everything on to the villagers and notes who ate what from which pit."""

    def __init__(self, villagers):
        self.villagers, self.meals = villagers, {}

    def act(self):
        return self.villagers.act()

    def after(self, news, born):
        self.villagers.after(news, born)
        for event in news:
            if event[1] == "ate":
                self.meals.setdefault(int(event[4]), []).append(rate(event[6], event[5]))


def followers(plan: Plan):
    """Villagers who cook what the plan says at the pit where it promises most."""
    agents = prototype().agents

    class Followers(agents.Base):
        def setup(self):
            self.known = {}

        def decide(self, person):
            for name, look in zip(self.w.pit_id, self.w.look, strict=True):
                if name not in self.known:
                    recipe, food = plan(look.copy())
                    self.known[name] = (rate(food, recipe), recipe)
            offers = [self.known[name] for name in self.w.pit_id]
            best = max(range(len(offers)), key=lambda i: offers[i][0])
            return self.make(best, offers[best][1])

    return Followers


def _live(make, seed: int, ticks: int) -> tuple[float, dict]:
    proto, diary = prototype(), []

    def start(world, valley):
        diary.append(_Diary(make(world, valley)))
        return diary[0]

    result = proto.agents.run(start, valley_of(seed), T=ticks, burn=ticks * SCORED_FROM // TICKS,
                              c=proto.config)
    return result["food"], diary[0].meals


def _named(arm: str):
    kind, settings = prototype().arms.ARMS[arm]
    return lambda world, valley: kind(world, valley, **dict(settings))


@lru_cache(maxsize=64)
def _scale(seed: int, ticks: int) -> tuple[float, float]:
    """Food per place and tick of random cooks and of people who know everything."""
    return cached(f"scale-{seed}-{ticks}", lambda: tuple(
        _live(_named(arm), seed, ticks)[0] for arm in ("random", "oracle")))


@lru_cache(maxsize=4096)
def _best_rate(seed: int, pit: int) -> float:
    def find():
        truth = physics(seed)
        return float(prototype().world.best_recipe(truth, truth.pit(pit)[0])[2])
    return cached(f"best-{seed}-{pit}", find)


@lru_cache(maxsize=1)
def _luck() -> np.ndarray:
    return prototype().config.batch * np.random.default_rng(1).normal(size=(256, 4))


def true_rate(seed: int, pit: int, recipe: np.ndarray) -> float:
    """What a recipe really gives there per tick, averaged over batches of root."""
    truth = physics(seed)
    roots = (truth.pit(pit)[0] + _luck()).astype("f4")
    return rate(float(truth.cook(roots, np.tile(recipe, (256, 1))).mean()), recipe)


def evaluate(make, seed: int, ticks: int = TICKS, plan: Plan | None = None,
             eaten: np.ndarray | None = None) -> dict[str, float]:
    """``score``: food, 0 for random cooks and 1 for people who know everything.

    ``opening``: food in the first 100 pots at pits that opened after the lessons ended, as a
    share of the best recipe there. Missing if no such pit was used 100 times; ``opened`` says how
    many were.
    ``fresh``: the same for 24 pits nobody has seen, asked of the plan directly. Every pit
    counts, also those where the villagers would not have dug. ``promise``: food promised at
    those pits per food received. ``new``: share of those recipes that were not in the lesson
    (``eaten``, as numbers of recipes).
    """
    food, meals = _live(make, seed, ticks)
    low, high = _scale(seed, ticks)
    taught = max(_pots(seed, "watch")[1])
    openings = [np.mean(rates[:FIRST_POTS]) / _best_rate(seed, pit)
                for pit, rates in meals.items() if pit > taught and len(rates) >= FIRST_POTS]
    out = {"score": (food - low) / (high - low), "opened": len(openings)}
    if openings:
        out["opening"] = float(np.mean(openings))
    if plan is not None:
        truth, shares, promised, received, new = physics(seed), [], 0.0, 0.0, []
        for pit in FRESH_PITS:
            recipe, hoped = plan(truth.pit(pit)[1])
            got = true_rate(seed, pit, recipe)
            shares.append(got / _best_rate(seed, pit))
            promised, received = promised + rate(hoped, recipe), received + got
            if eaten is not None:
                new.append(number(recipe)[0] not in eaten)
        out["fresh"] = float(np.mean(shares))
        out["promise"] = promised / received
        if new:
            out["new"] = float(np.mean(new))
    return {name: float(value) for name, value in out.items()}


def village(arm: str, seed: int, ticks: int = TICKS) -> dict[str, float]:
    """A rival or reference of the prototype that needs no plan of ours."""
    return evaluate(_named(arm), seed, ticks)


def village_with(plan: Plan, seed: int, ticks: int = TICKS,
                 eaten: np.ndarray | None = None) -> dict[str, float]:
    kind = followers(plan)
    return evaluate(lambda world, valley: kind(world, valley), seed, ticks, plan, eaten)


def forecast(plan: Plan, seed: int) -> float:
    """A quick stand-in for ``score``, used by the search only: no people, only the pits.

    Fifty cooks always dig where most is promised. A pit closes when it is empty or its flood day
    comes and the next one opens, exactly as in the world.
    """
    truth, c = physics(seed), prototype().config
    low, high = _scale(seed, TICKS)
    pits, day, made = [], 0.0, 0.0

    def dig(pit, first):
        own = np.random.default_rng([truth.seed, 7, pit])
        stock = c.stock * own.uniform(0.5, 1.5)
        flood = day + own.geometric(c.flood)
        if first:
            stock *= own.random()
        recipe, promise = plan(truth.pit(pit)[1])
        return [rate(promise, recipe), pit, stock, flood, recipe]

    opened = 0
    for _ in range(c.S):
        pits.append(dig(opened, True))
        opened += 1
    real: dict[int, float] = {}
    while day < TICKS:
        best = max(range(len(pits)), key=lambda i: pits[i][0])
        _, name, stock, _, recipe = pits[best]
        if name not in real:
            real[name] = true_rate(seed, name, recipe)
        pace = c.N / (FETCH_AND_EAT + (np.asarray(recipe) >= 0).sum())
        until = min(TICKS, day + stock / pace, *(pit[3] for pit in pits))
        until = max(until, day + 1.0)
        made += real[name] * max(0.0, until - max(day, SCORED_FROM))
        pits[best][2] -= pace * (until - day)
        day = until
        for i, pit in enumerate(pits):
            if pit[2] <= 1e-6 or day >= pit[3]:
                pits[i] = dig(opened, False)
                opened += 1
    return (made / (TICKS - SCORED_FROM) - low) / (high - low)
