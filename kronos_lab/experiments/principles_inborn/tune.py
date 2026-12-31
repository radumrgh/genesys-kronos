"""Search for the inborn mind on seeds 0 to 7, then a comparison on seeds 0 to 31.

    python -m kronos_lab.experiments.principles_inborn.tune          # skips recorded trials
    python -m kronos_lab.experiments.principles_inborn.tune compare

Eight random settings and four steps around the best, as for the references of ``principles``.
Every trial is scored with all cautions, three ways: the mind alone, halfway between it and the
recipe book, and corrected by memory. Only recipes that somebody ate are cooked.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from kronos_lab.experiments.principles import arms, controls, planner, valley
from kronos_lab.experiments.principles.tune import CAUTIONS, best_guard, draw, step
from kronos_lab.experiments.principles_inborn.mechanism import Corrected, Inborn

SPACE = {"members": [8, 16], "keep": [4], "steps": [300, 600], "batch": [256],
         "rate": (0.02, 0.2), "doubt": (0.05, 0.5), "prior": (0.1, 10.0), "scatter": (0.1, 1.0)}
FILE = Path(__file__).parent / "tuning.json"
RANDOM, LOCAL = 8, 4


def scores(settings: dict, seed: int) -> dict[str, float]:
    heap = valley.heap(valley.lesson(seed, "village15000"))
    mind, rows = Inborn(heap, seed, settings), planner.candidates(heap, 0)
    book = controls.Book(heap, arms.chosen("recipes")[0])
    ways = {"alone": mind, "book": controls.WithBook(mind, book),
            "memory": Corrected(mind, heap, arms.chosen("neighbours")[0])}
    return {f"{caution},{way}": valley.forecast(plan, seed)
            for way, whole in ways.items()
            for (caution, _), plan in planner.planners(
                whole, heap, [(c, 0) for c in CAUTIONS], rows).items()}


def search() -> None:
    trials = json.loads(FILE.read_text("utf-8"))["trials"] if FILE.exists() else []
    for i in range(len(trials), RANDOM + LOCAL):
        started, rng = time.process_time(), np.random.default_rng([i, 93])
        settings = (draw(SPACE, rng) if i < RANDOM else
                    step(max(trials, key=lambda t: t["score"])["settings"], SPACE, rng))
        rows = [scores(settings, seed) for seed in range(8)]
        guard, score = best_guard(rows)
        trials.append({"settings": settings, "guard": guard, "score": round(score, 4),
                       "guards": {g: round(float(np.mean([r[g] for r in rows])), 4) for g in rows[0]},
                       "cpu": round(time.process_time() - started, 1)})
        FILE.write_text(json.dumps({"trials": trials}, indent=1) + "\n", encoding="utf-8")
        print(i, guard, round(score, 4), settings, trials[-1]["guards"], flush=True)


def compare() -> None:
    record = json.loads(FILE.read_text("utf-8"))
    settings = max(record["trials"], key=lambda t: t["score"])["settings"]
    rows = []
    for seed in range(32):
        rows.append(scores(settings, seed))
        print(seed, {g: round(float(v), 3) for g, v in rows[-1].items()}, flush=True)
    guard, score = best_guard(rows)
    record["compare"] = {"settings": settings, "guard": guard, "score": round(score, 4),
                         "rows": [{g: round(float(v), 4) for g, v in row.items()} for row in rows]}
    FILE.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    compare() if sys.argv[1:] == ["compare"] else search()
