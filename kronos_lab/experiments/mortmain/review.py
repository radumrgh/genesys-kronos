"""python -m kronos_lab.experiments.mortmain.review [SEEDS]

The independent review's worlds, on fresh seeds from 5000. Nothing here feeds the
verdict. Every arm keeps the settings it was tuned to in the unchanged world.

plague    in one generation out of six, 40% die whatever they do; nobody is told
antidote  every lethal set of two or three practices spares whoever also does one
          particular tempting practice, so risk no longer only grows with practices
weak      a lethal set kills half of those who do all of it, instead of 90%
"""

from __future__ import annotations

import json
import sys

import numpy as np

from kronos_lab.experiments.mortmain.arms import GENERATIONS, build, tuned
from kronos_lab.experiments.mortmain.world import BACKGROUND, LETHALITY, World, fires, live

FIRST_SEED = 5000
ARMS = ("oracle", "mortmain", "networks", "central", "taboo", "detective", "broadcast")


class ReviewWorld(World):
    """The sparse world of the same seed, with one thing changed."""

    def __init__(self, seed: int, change: str, generations: int):
        super().__init__(seed, "sparse", generations)
        rng = np.random.default_rng([seed, 99])
        self.change = change
        self.plague = rng.random(generations) < 1 / 6
        self.antidote = []
        for causes in self.phases:
            cure = np.zeros_like(causes)
            for row, cause in zip(cure, causes, strict=True):
                if cause.sum() > 1:
                    row[rng.choice(self.tempting[cause[self.tempting] == 0])] = 1
            self.antidote.append(cure)
        # A cause that outlives the change keeps its antidote.
        self.antidote[1][1::2] = self.antidote[0][1::2]

    def log_survival(self, x: np.ndarray, t: int) -> np.ndarray:
        struck = fires(x, self.causes(t))
        lethality = 0.5 if self.change == "weak" else LETHALITY
        if self.change == "antidote":
            struck = struck & ~(x @ self.antidote[self._phase(t)].T > 0.5)
        background = 0.4 if self.change == "plague" and self.plague[t] else BACKGROUND
        return np.log(1 - background) + np.log(1 - lethality) * struck.sum(axis=1)


def measure(arm: str, seed: int, change: str, generations: int = GENERATIONS["full"]):
    world = ReviewWorld(seed, change, generations)
    log = live(build(arm, world, seed, tuned(arm, "sparse")), world, seed)
    return {
        "log_deaths": float(np.log(1000 * log["hazard"].mean())),
        "log_welfare": float(np.log(log["welfare"].mean())),
    }


def main(seeds: int) -> None:
    for seed in range(FIRST_SEED, FIRST_SEED + seeds):
        for change in ("plague", "antidote", "weak"):
            for arm in ARMS:
                found = measure(arm, seed, change)
                print(json.dumps([change, arm, seed, found]), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
