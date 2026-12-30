"""python -m kronos_lab.experiments.shared_fate.tuning

Trains the repairability predictor of each arm and picks its settings, using only
seeds below 1000. Every tuned arm gets 12 settings on the same worlds, and every
arm with a predictor gets the same training lives. The result is memory.json.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from . import HAND_WRITTEN, SHARED_RULE
from .mechanism import FEATURES, Policy, Village
from .world import REGIMES, World, make_world

PREDICTORS = 5  # independent training runs per arm
TRAIN_GENS, TUNE_GENS = 150, 180
TUNE_SEEDS = range(500, 506)
RIDGE = 1.0


def grid(**axes: tuple) -> list[dict]:
    return [dict(zip(axes, values, strict=True)) for values in product(*axes.values())]


CODING = grid(worth=(0.1, 0.2, 0.4), horizon=(0.3, 1.0), hold=(0.0, 1.0))
GRIDS = {
    "full": CODING,
    "blind": CODING,
    "inside": CODING,
    "outside": CODING,
    "copy": grid(worth=(0.025, 0.05, 0.1, 0.2, 0.4, 0.8), horizon=(0.3, 1.0)),
    "specialists": grid(worth=(0.03, 0.06, 0.12, 0.25), spare=(0.02, 0.1, 0.3)),
    "storage_rule": grid(partners=(2, 3, 4), layers=(1, 3), restless=(False, True)),
}


class Apprentice(Village):
    """A village that notes which circles survived each loss, and sometimes guesses."""

    def __init__(self, world: World, policy: Policy, explore: float) -> None:
        super().__init__(world, policy)
        self.explore = explore
        self.examples: list[tuple[np.ndarray, bool]] = []

    def lose(self, lost: np.ndarray) -> None:
        gone = set(lost.tolist())
        for circle in self.circles:
            hits = len(gone.intersection(circle))
            if hits:
                self.examples.append((self.describe(circle[0], circle[1:]), hits == 1))
        super().lose(lost)

    def grow(self, cell: int, risk: np.ndarray) -> tuple[float, list[int]]:
        if self.rng.random() >= self.explore:
            return super().grow(cell, risk)
        free = np.flatnonzero(self.allowed(cell))
        if not len(free):
            return 0.0, []
        k = min(int(self.rng.integers(1, self.policy.max_partners + 1)), len(free))
        partners = self.rng.choice(free, k, replace=False).tolist()
        return (np.inf, partners) if self.mix(partners)[1] else (0.0, [])


def watch_losses(policy: Policy, seeds, gens: int, explore: float) -> tuple[np.ndarray, np.ndarray]:
    """Labelled circles from the target and the shifting world."""
    examples = []
    for seed, name in product(seeds, ("target", "shifting")):
        world = make_world(replace(REGIMES[name], gens=gens), seed)
        village = Apprentice(world, policy, explore)
        for t in range(gens):
            village.step(t)
        examples += village.examples
    phi, repaired = zip(*examples, strict=True)
    return np.array(phi), np.array(repaired, dtype=float)


def fit_predictor(phi: np.ndarray, repaired: np.ndarray) -> np.ndarray:
    """Logistic regression with a ridge, by Newton's method."""
    theta = np.zeros(FEATURES)
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-phi @ theta))
        slope = phi.T @ (repaired - p) - RIDGE * theta
        curve = (phi * (p * (1 - p))[:, None]).T @ phi + RIDGE * np.eye(FEATURES)
        theta += np.linalg.solve(curve, slope)
    return theta


def train(arm: str, draw: int) -> list[float]:
    """Two rounds: watch a mostly random village, then one that uses what was learned."""
    policy, seen = Policy(**SHARED_RULE[arm]), []
    for round_, explore in enumerate((0.6, 0.3)):
        seeds = [100 + 10 * draw + 2 * round_ + i for i in range(2)]
        seen.append(watch_losses(policy, seeds, TRAIN_GENS, explore))
        theta = fit_predictor(*(np.concatenate(part) for part in zip(*seen, strict=True)))
        policy = replace(policy, theta=tuple(theta.tolist()))
    return [round(x, 4) for x in policy.theta]


def score(arm: str, config: dict, thetas: list[list[float]]) -> float:
    """Mean net energy over the target and the shifting world."""
    total = []
    for seed, name in product(TUNE_SEEDS, ("target", "shifting")):
        world = make_world(replace(REGIMES[name], gens=TUNE_GENS), seed)
        if arm in HAND_WRITTEN:
            village, settings = HAND_WRITTEN[arm]
            total.append(village(world, settings(**config)).run()["net"])
        else:
            theta = tuple(thetas[seed % PREDICTORS])
            policy = Policy(**SHARED_RULE[arm], **config, theta=theta)
            total.append(Village(world, policy).run()["net"])
    return float(np.mean(total))


def main() -> None:
    memory: dict[str, dict] = {"configs": {}, "thetas": {}, "tuning": {}}
    for arm, settings in GRIDS.items():
        thetas = []
        if arm in SHARED_RULE:
            thetas = memory["thetas"][arm] = [train(arm, d) for d in range(PREDICTORS)]
        scores = [round(score(arm, config, thetas), 4) for config in settings]
        memory["configs"][arm] = settings[int(np.argmax(scores))]
        memory["tuning"][arm] = scores
        print(arm, max(scores), memory["configs"][arm], scores, file=sys.stderr, flush=True)
    path = Path(__file__).with_name("memory.json")
    path.write_text(json.dumps(memory, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
