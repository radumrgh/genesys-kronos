"""Which arms exist, in which worlds they live, and what is measured."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from kronos_lab.experiments.mortmain.controls import (
    Central,
    Detective,
    Evolution,
    Ignorant,
    Networks,
    Oracle,
    Taboo,
)
from kronos_lab.experiments.mortmain.mechanism import Mortmain, Settings
from kronos_lab.experiments.mortmain.world import VILLAGERS, Learner, World, live

TUNING = Path(__file__).with_name("tuning.json")
GENERATIONS = {"smoke": 30, "full": 120}
ASKED_FROM = {"smoke": 10, "full": 40}
ASK_FOR, EXAM_AFTER, PASS = 30, 12, 0.85

# What makes each variant of Mortmain different from the full mechanism.
VARIANTS: dict[str, dict] = {
    "mortmain": {},
    "frozen_wealth": {"market": False},
    "no_eviction": {"evict": 0},
    "no_schism": {"prune": False},
    "broadcast": {"gossip": False},
    "broadcast_deaf": {"gossip": False},  # its deafness is tuned
    "shuffled": {"shuffle": True},
    "council": {},  # depth: its share of councils is tuned
    "tolerant": {},  # not the inventor's: creeds that some survivors contradict
    "no_registry": {"registry": False},
}
WORLDS: dict[str, tuple[str, ...]] = {
    "oracle": ("sparse", "mixed", "additive", "lag"),
    "ignorant": ("sparse", "mixed", "additive", "lag"),
    "mortmain": ("sparse", "mixed", "additive", "lag"),
    "frozen_wealth": ("sparse",),
    "no_eviction": ("sparse",),
    "no_schism": ("sparse",),
    "broadcast": ("sparse",),
    "broadcast_deaf": ("sparse",),
    "shuffled": ("sparse",),
    "council": ("mixed", "additive"),
    "tolerant": ("mixed", "additive"),
    "no_registry": ("lag",),
    "evolution": ("sparse",),
    "taboo": ("sparse",),
    "central": ("sparse",),
    "detective": ("sparse", "mixed"),  # added by the review, after the full run
    "networks": ("sparse", "mixed", "additive"),
}
# Question arms: who answers, and who goes to find out.
QUESTIONS: dict[str, tuple[str, str]] = {
    "ask_bounty": ("mortmain", "bounty"),
    "ask_region_volunteers": ("mortmain", "region"),
    "ask_random_volunteers": ("mortmain", "anywhere"),
    "ask_nobody": ("mortmain", "none"),
    "ask_central_bounty": ("central", "bounty"),
    "ask_networks_bounty": ("networks", "bounty"),
    "ask_detective_bounty": ("detective", "bounty"),
}
# An arm that was not tuned on its own takes the settings of another.
BORROWS = {"shuffled": "mortmain", "no_registry": "mortmain"}
TUNED_ON = {"sparse": "sparse", "mixed": "mixed", "additive": "mixed"}


def tuned(arm: str, kind: str) -> dict:
    if arm in ("oracle", "ignorant") or not TUNING.exists():
        return {}
    source = f"{TUNED_ON.get(kind, 'sparse')}/{BORROWS.get(arm, arm)}"
    return json.loads(TUNING.read_text(encoding="utf-8"))[source]["best"]


def build(arm: str, world: World, seed: int, config: Mapping) -> Learner:
    rng = np.random.default_rng([seed, 7])
    if arm in VARIANTS:
        return Mortmain(world.width, rng, Settings(**{**config, **VARIANTS[arm]}))
    if arm == "oracle":
        return Oracle(world)
    if arm == "evolution":
        return Evolution(world.value, world.width, rng, **config)
    if arm == "taboo":
        return Taboo(rng, **config)
    if arm == "central":
        return Central(rng, **config)
    if arm == "detective":
        return Detective(rng, **config)
    if arm == "networks":
        return Networks(world.width, rng, **config)
    return Ignorant()


def life_metrics(arm: str, kind: str, seed: int, generations: int, config: Mapping) -> dict:
    world = World(seed, kind, generations)
    log = live(build(arm, world, seed, config), world, seed)
    half = generations // 2
    deaths, welfare = 1000 * log["hazard"].mean(), log["welfare"].mean()
    return {
        "deaths": deaths,
        "log_deaths": np.log(deaths),
        "welfare": welfare,
        "log_welfare": np.log(welfare),
        "auc": (log["auc"][half - 1] + log["auc"][-1]) / 2,
        "deaths_after_change": 1000 * log["hazard"][half : half + 30].mean(),
    }


def question_metrics(arm: str, seed: int, scale: str, config: Mapping) -> dict:
    """Deaths are counted from the question until the answer first passes the exam,
    or until the end if it never does."""
    learner, volunteers = QUESTIONS[arm]
    start = ASKED_FROM[scale]
    world = World(seed, "region", start + ASK_FOR)
    log = live(build(learner, world, seed, config), world, seed, volunteers, start)
    score = log["auc"][start:]
    passed = np.flatnonzero(score >= PASS)
    needed = passed[0] + 1 if len(passed) else ASK_FOR
    lost = VILLAGERS * np.cumsum(log["hazard"][start:])
    return {
        "ask_auc_before": log["auc"][start - 1],
        "ask_auc": score[EXAM_AFTER - 1],
        "ask_deaths_by_exam": lost[EXAM_AFTER - 1],
        "ask_deaths": lost[needed - 1],
        "ask_log_deaths": np.log(lost[needed - 1]),
        "ask_answered": float(len(passed) > 0),
    }


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    if arm in QUESTIONS:
        config = tuned(QUESTIONS[arm][0], "sparse")
        return question_metrics(arm, seed, scale, config)
    out = {}
    for kind in WORLDS[arm]:
        config = tuned(arm, kind)
        found = life_metrics(arm, kind, seed, GENERATIONS[scale], config)
        prefix = "" if kind == "sparse" else f"{kind}_"
        out |= {prefix + name: float(value) for name, value in found.items()}
    return out
