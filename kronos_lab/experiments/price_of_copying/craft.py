"""Craft, loaded from the frozen prototype, and the villages of this experiment.

Nothing in ``docs/world/prototype`` is changed. The prototype's modules are imported under
their own short names, which are taken out of ``sys.modules`` again at once. Its oracle is
not used, so it writes no cache.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from village_sim.rng import stable_seed

PROTOTYPE = Path(__file__).resolve().parents[3] / "docs" / "world" / "prototype"
KEY = "price_of_copying"


def _load():
    names = ("world", "agents")
    kept = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    writes, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    sys.path.insert(0, str(PROTOTYPE))
    try:
        modules = tuple(importlib.import_module(name) for name in names)
    finally:
        sys.path.remove(str(PROTOTYPE))
        sys.dont_write_bytecode = writes
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(kept)
    return modules


world, agents = _load()
STEPS, CODES, STRENGTHS = world.L, world.NA, world.D
TREATMENTS, HIDDEN = world.K, world.DIM
SETTINGS = world.Cfg(fixed_pits=True)
DIG_AND_EAT = SETTINGS.t_gather + 1
MEAN_ROOT = SETTINGS.raw * np.array([1.3, -1.1, 0.9, -0.8])


def valley(seed: int) -> int:
    """The valley behind a lab seed."""
    return stable_seed("craft", KEY, seed)


def ticks(recipes: np.ndarray) -> np.ndarray:
    """Work that one pot of each recipe takes."""
    return DIG_AND_EAT + (np.asarray(recipes) >= 0).sum(-1)


# --- a valley without principles -------------------------------------------------


class NullPhysics(world.Physics):
    """The same kind of valley, but every pit's roots answer treatments in their own way."""

    def __init__(self, seed: int, settings) -> None:
        super().__init__(seed, settings)
        self.rows = None  # pit of every root about to be treated

    @lru_cache(maxsize=None)  # noqa: B019 - one short-lived valley
    def at(self, pit: int):
        return world.Physics(stable_seed("null pit", self.seed, int(pit)), self.c)

    def apply(self, x, codes):
        out = np.empty_like(x)
        for pit in np.unique(self.rows):
            here = self.rows == pit
            out[here] = self.at(int(pit)).apply(x[here], codes[here])
        return out


class NullValley(world.Craft):
    def __init__(self, seed: int, settings) -> None:
        super().__init__(seed, settings)
        self.ph = NullPhysics(seed, settings)

    def step(self, kind, arg, note=None):
        works = self.alive & (self.busy == 0) & (kind == world.WORK) & (self.hold >= 0)
        self.ph.rows = self.hold[works & (self.nw < STEPS)]
        return super().step(kind, arg, note)


def physics_at(seed: int, pit: int, null: bool):
    """How treatments work at one pit."""
    return NullPhysics(seed, SETTINGS).at(pit) if null else world.Physics(seed, SETTINGS)


# --- villagers -------------------------------------------------------------------


class Villager(agents.Learner):
    """The prototype's learner. Only some may watch, and they watch whom ``whom`` says.

    A person who may not watch behaves exactly like the prototype's lonely learner.
    """

    pwatch, ywatch = 0.1, 0.5
    share_of_copiers = 1.0
    whom = "best fed"

    def setup(self) -> None:
        super().setup()
        places = self.w.c.N
        order = np.random.default_rng([self.seed, 21]).permutation(places)
        self.copies = np.zeros(places, bool)
        self.copies[order[: round(self.share_of_copiers * places)]] = True

    def decide(self, i):
        self.hermits = 0 if self.copies[i] else 1  # the prototype's switch, for this person
        plan = super().decide(i)
        if plan[0][0] == world.WATCH and self.whom == "anybody":
            w = self.w
            seen = w.alive & (w.last_src >= 0)
            seen[i] = False
            plan = [(world.WATCH, int(self.g.choice(np.flatnonzero(seen))))]
        return plan


@dataclass(frozen=True)
class Pots:
    """What was eaten: pit, recipe and food of every pot, in order."""

    pit: np.ndarray
    recipe: np.ndarray
    food: np.ndarray

    def __len__(self) -> int:
        return len(self.pit)

    def take(self, rows) -> Pots:
        return Pots(self.pit[rows], self.recipe[rows], self.food[rows])


@dataclass(frozen=True)
class Run:
    pots: Pots
    looks: dict[int, np.ndarray]  # what the root of each pit looks like
    food: float  # food made per place and tick
    best: float  # what the best recipe at the best open pit gives per tick, on average
    watching: float  # share of living time spent watching
    alive: float


@lru_cache(maxsize=4096)
def best_rate(seed: int, pit: int, null: bool = False) -> float:
    physics = physics_at(seed, pit, null)
    return float(world.best_recipe(physics, physics.pit(pit)[0] if not null else
                                   world.Physics(seed, SETTINGS).pit(pit)[0])[2])


def live(seed: int, length: int, share: float, whom: str = "best fed", null: bool = False) -> Run:
    """A village of ``share`` copiers for ``length`` ticks."""
    make = NullValley if null else world.Craft
    place = make(seed, SETTINGS)
    people = Villager(place, seed, share_of_copiers=share, whom=whom)
    looks, eaten, made, best, watched, alive = {}, [], 0.0, 0.0, 0, 0
    for _ in range(length):
        for q, pit in enumerate(place.pit_id):
            looks.setdefault(int(pit), place.look[q].copy())
        best += max(best_rate(seed, int(pit), null) for pit in place.pit_id)
        kind, arg, note = people.act()
        watched += int(((kind == world.WATCH) & place.alive & (place.busy == 0)).sum())
        news, born = place.step(kind, arg, note)
        people.after(news, born)
        made += place.made.sum()
        alive += int(place.alive.sum())
        eaten += [(e[4], e[5], e[6]) for e in news if e[1] == "ate"]
    pots = Pots(np.array([e[0] for e in eaten]), np.array([e[1] for e in eaten]),
                np.array([e[2] for e in eaten]))
    places = SETTINGS.N * length
    return Run(pots, looks, made / places, best / length, watched / max(alive, 1), alive / places)
