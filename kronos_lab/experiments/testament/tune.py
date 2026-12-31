"""The same search for every arm in every world, on seeds below 1000.

    python -m kronos_lab.experiments.testament.tune [WORLD ...]     # skips what is recorded
    python -m kronos_lab.experiments.testament.tune more [WORLD ...]
    python -m kronos_lab.experiments.testament.tune refusal         # writes refusal.json

Sixteen random settings, then eight steps around the best one so far. The base world is
tuned on two eras instead of three. ``more`` gives the arms that matter most, the
testament, the library and the statistician, eight further steps each, with curiosity
allowed up to 2, because the library's best value was near the edge of its range.
``refusal`` measures what a newborn's first suspicion costs and what it saves when the object
is false. The search above only ever offered true objects, so it could not see this.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from kronos_lab.experiments.testament.arms import (
    PLAN, TUNING_FILE, WORLDS, curve, space, tuned)
from kronos_lab.experiments.zestrea.tune import draw

RANDOM, LOCAL = 16, 8
SEEDS = (0, 1, 2)
GENERATIONS = 60
FINALISTS = ("testament", "library", "statistician")


def step(best: Mapping, allowed: Mapping, rng: np.random.Generator) -> dict:
    """Numbers move by about a third and stay in range; a choice changes one time in four."""
    out = {}
    for name, choice in allowed.items():
        if isinstance(choice, list):
            out[name] = choice[rng.integers(len(choice))] if rng.random() < 0.25 else best[name]
        else:
            out[name] = round(float(np.clip(best[name] * np.exp(rng.normal(0, 0.35)), *choice)), 5)
    return out


def tune(arm: str, world: str, before: Mapping | None = None) -> dict:
    allowed, eco = space(arm, world), replace(WORLDS[world], generations=GENERATIONS)
    started, trials = time.process_time(), list(before["trials"]) if before else []
    if before:
        allowed = {**allowed, "bonus": (allowed["bonus"][0], 2.0)}
    for i in range(len(trials), len(trials) + LOCAL if before else RANDOM + LOCAL):
        rng = np.random.default_rng([i, 78])
        settings = (draw(allowed, rng) if i < RANDOM
                    else step(max(trials, key=lambda t: t["score"])["settings"], allowed, rng))
        food = [float(curve(arm, eco, seed, settings).mean()) for seed in SEEDS]
        if not np.isfinite(food).all():
            raise ValueError(f"{arm} in {world} with {settings} is not finite")
        trials.append({"settings": settings, "score": round(float(np.mean(food)), 5)})
    best = max(trials, key=lambda t: t["score"])
    spent = time.process_time() - started + (before["cpu_seconds"] if before else 0)
    return {"chosen": best["settings"], "score": best["score"], "seeds": list(SEEDS),
            "cpu_seconds": round(spent, 1), "trials": trials}


def refusal() -> None:
    table: dict[str, list] = {}
    for world, eco in WORLDS.items():
        eco, chosen = replace(eco, generations=GENERATIONS), tuned()[world]
        alone = [curve("bayes", eco, seed, chosen["bayes"]) for seed in SEEDS]
        for stranger in (0.03, 0.1, 0.35, 0.5, 0.7):
            settings = {**chosen["testament"], "stranger": stranger}
            own, foreign = ([curve(arm, eco, seed, settings) for seed in SEEDS]
                            for arm in ("testament", "testament_foreign"))
            table.setdefault(world, []).append({
                "stranger": stranger, "food": round(float(np.mean(own)), 4),
                "false_object_against_alone": round(float(np.mean(foreign) - np.mean(alone)), 4)})
            print(world, table[world][-1], flush=True)
    path = TUNING_FILE.with_name("refusal.json")
    path.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")


def main(worlds: list[str]) -> None:
    if worlds == ["refusal"]:
        refusal()
        return
    more = worlds[:1] == ["more"]
    for world in worlds[more:] or WORLDS:
        for arm in FINALISTS if more else PLAN[world]:
            record = json.loads(TUNING_FILE.read_text("utf-8")) if TUNING_FILE.exists() else {}
            before = record.get(world, {}).get(arm)
            if len(before["trials"]) > RANDOM + LOCAL if more else before:
                continue
            entry = tune(arm, world, before)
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
