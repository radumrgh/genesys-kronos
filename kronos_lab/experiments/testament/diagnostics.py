"""Where the result would change. Tuning seeds, settings tuned for the three worlds, no verdict.

    python -m kronos_lab.experiments.testament.diagnostics
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from kronos_lab.experiments.testament.arms import WORLDS, curve, tuned
from kronos_lab.experiments.zestrea.arms import _score
from kronos_lab.experiments.zestrea.review import BeliefLoom
from kronos_lab.experiments.zestrea.world import Ecology, World

SEEDS = range(20, 24)  # below 1000; design choices were made on these, tuning was not
CHANGES = {
    "base": {},
    "4 relevant directions": {"relevant": 4},
    "8 relevant directions": {"relevant": 8},
    "revolution every 10": {"era": 10},
    "8 lives per generation": {"lives": 8},
    "20 meals": {"meals": 20},
}


def show(name: str, food: list[np.ndarray]) -> None:
    means = [f.mean() for f in food]
    print(f"{name}: {np.mean(means):.3f} (sd {np.std(means, ddof=1):.3f})", flush=True)


def score(name: str, arm: str, eco: Ecology, world: str = "base", **changes) -> None:
    settings = {**tuned()[world][arm], **changes}
    show(name, [curve(arm, eco, seed, settings) for seed in SEEDS])


def reviewers(eco: Ecology, seed: int, settings: dict) -> np.ndarray:
    """The writer that gave the lead, with the settings its author found."""
    loom = BeliefLoom(eco, seed, **settings)
    return _score(World(eco, seed), range(eco.generations), lambda g, s: loom.generation(s))


def main() -> None:
    base = replace(WORLDS["base"], generations=60)
    for name, change in CHANGES.items():
        for arm in ("testament", "statistician", "library", "bayes", "oracle"):
            score(f"{name}, {arm}", arm, replace(base, **change))
    score("4 relevant, object told 2", "testament", replace(base, relevant=4), rank=2)
    score("2 relevant, object told 4", "testament", base, rank=4)
    for name, settings in {
        "reviewer's writer, one by one": {
            "bonus": 0.60768, "heresy": 0.05078, "stranger": 0.05746, "writing": 0.32724},
        "reviewer's writer, pooled": {
            "bonus": 0.23273, "heresy": 0.05694, "stranger": 0.08082, "archive": 1},
    }.items():
        show(name, [reviewers(base, seed, settings) for seed in SEEDS])
    for arm in ("testament", "library"):
        score(f"expiry, {arm} that cannot notice", arm, WORLDS["expiry"], "expiry", hazard=0.0)
    # no generations at all: every newborn comes after one more death, 640 deaths an era
    alone = replace(base, lives=1, era=640, generations=1280)
    score("one birth per death, testament", "testament", alone)
    score("one birth per death, library of 64", "library", alone, memory=64)
    score("one birth per death, solitary Bayes", "bayes", alone)
    score("one birth per death, oracle", "oracle", alone)


if __name__ == "__main__":
    main()
