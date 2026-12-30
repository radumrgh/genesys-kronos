"""The same search for every arm in every world, on seeds below 1000.

    python -m kronos_lab.experiments.testament.tune [WORLD ...]     # skips what is recorded

Sixteen random settings, then eight steps around the best one so far. The base world is
tuned on two eras instead of three.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from kronos_lab.experiments.testament.arms import PLAN, TUNING_FILE, WORLDS, curve, space
from kronos_lab.experiments.zestrea.tune import draw

RANDOM, LOCAL = 16, 8
SEEDS = (0, 1, 2)
GENERATIONS = 60


def step(best: Mapping, allowed: Mapping, rng: np.random.Generator) -> dict:
    """Numbers move by about a third and stay in range; a choice changes one time in four."""
    out = {}
    for name, choice in allowed.items():
        if isinstance(choice, list):
            out[name] = choice[rng.integers(len(choice))] if rng.random() < 0.25 else best[name]
        else:
            out[name] = round(float(np.clip(best[name] * np.exp(rng.normal(0, 0.35)), *choice)), 5)
    return out


def tune(arm: str, world: str) -> dict:
    allowed, eco = space(arm, world), replace(WORLDS[world], generations=GENERATIONS)
    started, trials = time.process_time(), []
    for i in range(RANDOM + LOCAL):
        rng = np.random.default_rng([i, 78])
        settings = (draw(allowed, rng) if i < RANDOM
                    else step(max(trials, key=lambda t: t["score"])["settings"], allowed, rng))
        food = [float(curve(arm, eco, seed, settings).mean()) for seed in SEEDS]
        if not np.isfinite(food).all():
            raise ValueError(f"{arm} in {world} with {settings} is not finite")
        trials.append({"settings": settings, "score": round(float(np.mean(food)), 5)})
    best = max(trials, key=lambda t: t["score"])
    return {"chosen": best["settings"], "score": best["score"], "seeds": list(SEEDS),
            "cpu_seconds": round(time.process_time() - started, 1), "trials": trials}


def main(worlds: list[str]) -> None:
    for world in worlds or WORLDS:
        for arm in PLAN[world]:
            record = json.loads(TUNING_FILE.read_text("utf-8")) if TUNING_FILE.exists() else {}
            if arm in record.get(world, {}):
                continue
            entry = tune(arm, world)
            # read again: another process may have tuned another world in the meantime
            record = json.loads(TUNING_FILE.read_text("utf-8")) if TUNING_FILE.exists() else {}
            entries = {**record.get(world, {}), arm: entry}
            record[world] = {a: entries[a] for a in PLAN[world] if a in entries}
            record = {w: record[w] for w in WORLDS if w in record}
            TUNING_FILE.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
            print(f"{world} {arm:20s} {entry['score']:.4f} {entry['chosen']} "
                  f"{entry['cpu_seconds']}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
