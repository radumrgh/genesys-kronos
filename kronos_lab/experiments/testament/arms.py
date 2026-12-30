"""Every arm in every world as a function of (settings, seed), and the ranges of its settings."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from kronos_lab.core import HELD_OUT_SEED
from kronos_lab.experiments.testament import controls
from kronos_lab.experiments.testament.mechanism import Testament
from kronos_lab.experiments.zestrea.arms import FOOD_ARMS as OLD_ARMS
from kronos_lab.experiments.zestrea.world import Ecology, World

TUNING_FILE = Path(__file__).parent / "tuning.json"
FIRST_SEED = 6000  # seeds from 1000 and from 5000 were seen by the earlier work on this world
WORLDS = {
    "base": Ecology(),
    "expiry": Ecology(gardens=2, generations=60),  # private facts expire in mid-life
    "colour": Ecology(colour=1.0, generations=60),  # cue variances fall as 1 / rank
}
SMOKE = {"generations": 8, "era": 4, "lives": 8}

CULTURES = ("testament", "testament_pooled", "delay_only", "library", "library_two",
            "statistician", "loom", "loom_bayes", "bayes", "oracle")
ABLATIONS = ("testament_no_doubt", "testament_no_reread", "testament_means")
LARGE = tuple(arm for arm in CULTURES if arm not in ("delay_only", "library_two"))
PLAN = {"base": (*CULTURES, *ABLATIONS), "expiry": LARGE, "colour": LARGE}
ARMS = (*CULTURES, *ABLATIONS, "testament_foreign")

WILL = {"bonus": (0.05, 1.0), "caution": (0.1, 10.0), "candour": (0.05, 1.0),
        "stranger": (0.02, 0.5), "inertia": (0.003, 0.1)}
DOUBT = {"doubt": (0.03, 1.0)}
SHELF = {"spread": (0.03, 1.0), "candour": (0.1, 1.0), "stranger": (0.02, 0.5), "bonus": (0.05, 1.0)}
SPACES = {
    "testament": {**WILL, **DOUBT},
    "testament_pooled": {**WILL, **DOUBT},
    "testament_no_doubt": WILL,
    "testament_no_reread": {**WILL, **DOUBT},
    "testament_means": {**WILL, **DOUBT},
    "delay_only": {"bonus": (0.05, 1.0), "stranger": (0.02, 0.5), "inertia": (0.003, 0.1)},
    "library": {**SHELF, "memory": [1, 2, 3]},
    "library_two": SHELF,
    "statistician": {"bonus": (0.05, 1.0), "heresy": (0.003, 0.3), "candour": (0.05, 1.0),
                     "stranger": (0.02, 0.5), "window": [1, 2, 3]},
    "loom": OLD_ARMS["loom"][1],
    "loom_bayes": OLD_ARMS["loom_bayes"][1],
    "bayes": {"bonus": (0.05, 1.0)},
    "oracle": {"bonus": (0.05, 1.0)},
}
HAZARD = {"hazard": (0.01, 0.3)}  # chance that the garden expires, at every fourth meal
FIXED = {
    "testament_pooled": {"pooled": True},
    "testament_no_reread": {"reread": False},
    "testament_means": {"means_only": True},
    "delay_only": {"where_too": False},
    "library": {"reread": True},
    "library_two": {"reread": True, "memory": 1, "pick": 2},
}


def space(arm: str, world: str) -> dict:
    """Where facts expire every Bayesian body may know it; elsewhere none is burdened with it."""
    if world != "expiry" or arm == "loom":
        return SPACES[arm]
    extra = {"fade": [1.0, 0.98, 0.95, 0.9]} if arm == "loom_bayes" else HAZARD
    return {**SPACES[arm], **extra}


def first_settings(arm: str, world: str) -> dict:
    """The middle of every range, for tests."""
    arm = "testament" if arm == "testament_foreign" else arm
    return {name: allowed[0] if isinstance(allowed, list) else float(np.sqrt(np.prod(allowed)))
            for name, allowed in space(arm, world).items()}


def curve(arm: str, eco: Ecology, seed: int, settings: Mapping) -> np.ndarray:
    """Mean true worth of the meals eaten, for every generation."""
    if arm in ("loom", "loom_bayes"):
        return OLD_ARMS[arm][0](eco, seed, settings)
    world = World(eco, seed)
    settings = {**FIXED.get(arm, {}), **settings}
    if arm == "bayes":
        def eat(g, season):
            return controls.alone(season, eco, **settings).eaten
    elif arm == "oracle":
        def eat(g, season):
            return controls.told_everything(season, world, g, **settings).eaten
    elif arm == "testament_foreign":  # grown by an unrelated people, read by ours
        will, abroad = Testament(eco, **settings), World(eco, seed, stream=1)

        def eat(g, season):
            eaten = will.live(season).eaten
            will.generation(abroad.season(g))
            return eaten
    elif arm in ("library", "library_two"):
        shelf = controls.Library(eco, **settings)

        def eat(g, season):
            return shelf.generation(season).eaten
    elif arm == "statistician":
        office = controls.Statistician(eco, **settings)

        def eat(g, season):
            return office.generation(season).eaten
    else:
        will = Testament(eco, **settings)

        def eat(g, season):
            return will.generation(season).eaten
    food = []
    for g in range(eco.generations):
        season = world.season(g)
        food.append(season.food(eat(g, season)).mean())
    return np.array(food)


def summary(food: np.ndarray, world: str, era: int) -> dict[str, float]:
    """``after_k``: food k generations after a revolution. ``settled``: second half of an era."""
    if world != "base":
        return {f"{world}_food": float(food.mean())}
    eras = food.reshape(-1, era)
    later = eras[1:] if len(eras) > 1 else eras
    third = max(era // 3, 2)
    settled = later[:, era // 2:].mean()
    out = {"food": food.mean(), "settled": settled,
           "back": later[:, third // 2 : third].mean() / max(settled, 0.005)}
    for k in range(min(era, 6)):
        out[f"after_{k}"] = later[:, k].mean()
    return {name: float(value) for name, value in out.items()}


def play(arm: str, world: str, seed: int, scale: str, settings: Mapping) -> dict[str, float]:
    eco = WORLDS[world] if scale == "full" else replace(WORLDS[world], **SMOKE)
    return summary(curve(arm, eco, seed, settings), world, eco.era)


@lru_cache(maxsize=1)
def tuned() -> dict[str, dict[str, dict]]:
    record = json.loads(TUNING_FILE.read_text(encoding="utf-8"))
    return {world: {arm: entry["chosen"] for arm, entry in entries.items()}
            for world, entries in record.items()}


def world_seed(seed: int, scale: str) -> int:
    """The contract numbers full runs from 1000; the worlds behind them start at 6000."""
    if scale != "full":
        return seed
    if seed < HELD_OUT_SEED:
        raise ValueError(f"a full run may not use tuning seed {seed}")
    return seed - HELD_OUT_SEED + FIRST_SEED


@lru_cache(maxsize=None)
def played(arm: str, seed: int, scale: str) -> dict[str, float]:
    metrics = {"world_seed": float(world_seed(seed, scale))}
    if arm == "testament_foreign":
        settings = tuned()["base"]["testament"]  # the same newborns, another people's object
        return {**metrics, **play(arm, "base", world_seed(seed, scale), scale, settings)}
    for world, chosen in tuned().items():
        if arm in chosen:
            metrics.update(play(arm, world, world_seed(seed, scale), scale, chosen[arm]))
    return metrics


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    return dict(played(arm, seed, scale))
