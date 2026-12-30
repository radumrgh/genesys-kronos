"""Where the result would change. Tuning seeds, tuned settings, no verdict.

    python -m kronos_lab.experiments.zestrea.diagnostics
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from kronos_lab.experiments.zestrea.arms import FOOD_ARMS, LINEAR, tuned

SEEDS = range(20, 24)  # below 1000, and not used for tuning
CULTURES = ("loom", "loom_bayes", "library", "library_two")
WORLDS = {
    "base": {},
    "4 relevant cues": {"relevant": 4},
    "8 relevant cues": {"relevant": 8},
    "16 relevant cues": {"relevant": 16},
    "8 lives per generation": {"lives": 8},
    "revolution every 10": {"era": 10},
    "20 meals": {"meals": 20},
}


def score(arm: str, ecology, **changes) -> str:
    function = FOOD_ARMS[arm][0]
    settings = {**tuned()[arm], **changes}
    food = [function(ecology, seed, settings).mean() for seed in SEEDS]
    return f"{np.mean(food):.3f} (sd {np.std(food, ddof=1):.3f})"


def main() -> None:
    base = LINEAR["full"]
    for name, change in WORLDS.items():
        world = replace(base, **change)
        cells = [f"{arm} {score(arm, world)}" for arm in (*CULTURES, "bayes", "oracle")]
        print(f"{name}: " + ", ".join(cells), flush=True)
    print("loom of rank 4 in a world of 2:", score("loom", base, rank=4), flush=True)
    print("library that passes on no delay:", score("library", base, delay_votes=False), flush=True)
    print("rl2 told the true food:", score("rl2", base, signal="told"), flush=True)
    longer = replace(base, era=300, generations=300)
    print("one era of 300 generations: rl2", score("rl2", longer), "loom",
          score("loom", longer), flush=True)


if __name__ == "__main__":
    main()
