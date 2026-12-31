"""What happens if a learner may cook recipes that nobody ate. Run after the result was known.

    python -m kronos_lab.experiments.principles.diagnostics neighbours

Seeds 100 to 111, the quick stand-in for the village (``valley.forecast``). ``reach`` 0 keeps to
recipes somebody ate, 1 also allows one change to such a recipe, 9 allows all 271,453.
"""

from __future__ import annotations

import json
import sys

from kronos_lab.experiments.principles import arms, controls, learners, planner, power, valley

CAUTIONS, REACHES = (0.5, 1.0, 2.0, 4.0), (0, 1, 9)


def scores(kind: str, seed: int) -> dict[str, float]:
    heap = valley.heap(valley.lesson(seed, arms.LESSON))
    mind = learners.LEARNERS[kind](heap, seed, arms.chosen(kind)[0])
    book = controls.recipe_book(heap, arms.chosen("recipes")[0])
    out = {"seed": seed, "book": round(float(valley.forecast(book, seed)), 4)}
    for reach in REACHES:
        plans = planner.planners(mind, heap, [(caution, reach) for caution in CAUTIONS])
        out |= {f"{caution},{reach}": round(float(valley.forecast(plan, seed)), 4)
                for (caution, _), plan in plans.items()}
    return out


if __name__ == "__main__":
    for seed in power.SEEDS:
        print(json.dumps(scores(sys.argv[1], seed)), flush=True)
