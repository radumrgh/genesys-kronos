"""Random search with the same budget for every arm, on seeds below 1000.

    python -m kronos_lab.experiments.zestrea.tune [ARM ...]
    python -m kronos_lab.experiments.zestrea.tune extra

The second form gives the recurrent net, the control the idea fears most, six more
trials around its best region, because its best learning rate was at the edge.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from kronos_lab.experiments.zestrea.arms import ARMS, SPACES, TUNING_FILE, play

TRIALS = 16
SEEDS = (0, 1, 2, 3)
EXTRA_ARM = "rl2"
EXTRA = [
    {"signal": "predict", "products": True, "updates": 8,
     "rate": rate, "decay": decay, "hidden": hidden, "memory": memory}
    for rate, decay, hidden, memory in (
        (0.03, 1.0, 64, 4), (0.06, 1.0, 64, 4), (0.015, 1.0, 64, 8),
        (0.06, 0.1, 32, 8), (0.015, 1.0, 128, 4), (0.03, 1.0, 64, 8))
]
GOAL = ("food", "nonlinear_food", "final_food")


def draw(space: dict, rng: np.random.Generator) -> dict:
    out = {}
    for name, allowed in space.items():
        if isinstance(allowed, list):
            out[name] = allowed[rng.integers(len(allowed))]
        else:
            out[name] = round(float(np.exp(rng.uniform(*np.log(allowed)))), 5)
    return out


def attempt(arm: str, settings: dict) -> dict:
    results = [play(arm, seed, "full", settings) for seed in SEEDS]
    if not all(np.isfinite(v) for r in results for v in r.values()):
        raise ValueError(f"{arm} with {settings} is not finite")
    goal = next(name for name in GOAL if name in results[0])
    return {"settings": settings, "score": round(float(np.mean([r[goal] for r in results])), 4)}


def tune(arm: str, before: dict | None = None) -> dict:
    """The generator depends only on the trial, so arms with equal ranges try equal settings."""
    started = time.process_time()
    if before:
        proposals, trials, spent = EXTRA, before["trials"], before["cpu_seconds"]
    else:
        count = TRIALS if SPACES[arm] else 1
        proposals = [draw(SPACES[arm], np.random.default_rng([i, 77])) for i in range(count)]
        trials, spent = [], 0.0
    trials = trials + [attempt(arm, settings) for settings in proposals]
    best = max(trials, key=lambda t: t["score"])
    return {"chosen": best["settings"], "score": best["score"], "seeds": list(SEEDS),
            "cpu_seconds": round(spent + time.process_time() - started, 1), "trials": trials}


def main(arms: list[str]) -> None:
    record = json.loads(TUNING_FILE.read_text("utf-8")) if TUNING_FILE.exists() else {}
    extra = arms == ["extra"]
    for arm in [EXTRA_ARM] if extra else arms or [a for a in ARMS if a not in record]:
        record[arm] = tune(arm, record[arm] if extra else None)
        ordered = {a: record[a] for a in ARMS if a in record}
        TUNING_FILE.write_text(json.dumps(ordered, indent=1) + "\n", encoding="utf-8")
        entry = record[arm]
        print(f"{arm:16s} {entry['score']:.4f} {entry['chosen']} {entry['cpu_seconds']}s",
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
