"""The same search for every arm, on seeds below 1000.

    python -m kronos_lab.experiments.principles.tune ARM [ARM ...]    # skips recorded trials
    python -m kronos_lab.experiments.principles.tune more ARM [...]   # eight steps beyond that
    python -m kronos_lab.experiments.principles.tune second           # writes tuning/second.json

Sixteen random settings, then eight steps around the best one so far; half of both for the two
references that are told something about the form. A trial is scored by the
quick forecast (``valley.forecast``) on eight valleys; it stops after four if it is more than
0.05 behind the best trial on the same four. ``more`` was given to the leading learner, whose best values lay at the edge of their ranges
(see ``WIDER``), and to the recipe control. Caution and reach cost no new fit, so every trial tries all of them.

``second`` was added after the first power measurement (``power_first.json``). It showed that eight
valleys are too few to rank these learners, that the leader was level with the recipe control, and
that promises for recipes nobody ate are the main source of loss. So the learners that had matched
the control are compared again on 32 valleys (seeds 0 to 31), each alone and halfway between its
own promise and the average food in the recipe book. The two that are quick to fit, the
Gaussian process and the control, are also searched again there, with 24 trials each. The nets
keep their settings.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import torch

from kronos_lab.experiments.principles import controls, learners, planner, valley

FOLDER = Path(__file__).parent
RANDOM = 16
SEEDS = tuple(range(8))
FIRST, BEHIND = 4, 0.05
GUARDS = [(caution, reach) for reach in (0, 1) for caution in (0.0, 0.5, 1.0, 2.0, 4.0)]

NET = {"members": [5], "scale": ["sqrt", "log"], "doubt": (0.1, 1.0), "blur": (0.03, 0.5),
       "batch": [256], "steps": [200, 500, 1200], "rate": (0.003, 0.03), "decay": (0.003, 3.0)}
SPACES = {
    "recipes": {"sight": (0.03, 5.0), "prior": (0.1, 100.0)},
    "features": {**NET, "width": [32, 64, 128]},
    "recurrent": {**NET, "width": [16, 32, 64], "own": (0.01, 10.0)},
    "regimes": {**NET, "kinds": [2, 3, 5]},
    "neighbours": {"scale": ["sqrt", "log"], "near": (0.5, 4.0), "order": (0.2, 2.0),
                   "amount": (0.2, 4.0), "sight": (0.2, 3.0), "apart": (0.03, 0.6),
                   "doubt": (0.05, 0.6)},
    "small_state": {**NET, "width": [4, 8, 16], "own": (0.01, 10.0)},
    "form_only": {**NET, "members": [16], "keep": [4], "own": (0.01, 10.0)},
}


WIDER = {"doubt": (0.02, 1.0), "steps": [1200, 2500], "members": [5, 10]}


def draw(space: Mapping, rng: np.random.Generator) -> dict:
    return {name: choice[rng.integers(len(choice))] if isinstance(choice, list)
            else round(float(np.exp(rng.uniform(*np.log(choice)))), 5)
            for name, choice in space.items()}


def step(best: Mapping, space: Mapping, rng: np.random.Generator) -> dict:
    """Numbers move by about 40% and stay in range; a choice changes one time in four."""
    out = {}
    for name, choice in space.items():
        if isinstance(choice, list):
            out[name] = choice[rng.integers(len(choice))] if rng.random() < 0.25 else best[name]
        else:
            out[name] = round(float(np.clip(best[name] * np.exp(rng.normal(0, 0.4)), *choice)), 5)
    return out


def scores(make: Callable, settings: Mapping, seed: int) -> dict[str, float]:
    """The forecast for every guard. ``make`` builds a learner, or a plan that needs no guard."""
    heap = valley.heap(valley.lesson(seed, "village15000"))
    if make is controls.recipe_book:
        return {"none": valley.forecast(make(heap, settings), seed)}
    learner = make(heap, seed, settings)
    plans = planner.planners(learner, heap, GUARDS)
    return {f"{caution},{reach}": valley.forecast(plan, seed)
            for (caution, reach), plan in plans.items()}


def best_guard(rows: list[dict]) -> tuple[str, float]:
    means = {guard: float(np.mean([row[guard] for row in rows])) for guard in rows[0]}
    guard = max(means, key=means.get)
    return guard, means[guard]


def tune(arm: str, make: Callable, space: Mapping, folder: Path = FOLDER, more: int = 0) -> None:
    path = folder / "tuning" / f"{arm}.json"
    record = json.loads(path.read_text("utf-8")) if path.exists() else {"trials": []}
    trials = record["trials"]
    random = RANDOM // 2 if arm in ("small_state", "form_only") else RANDOM
    for i in range(len(trials), random + random // 2 + more):
        started, rng = time.process_time(), np.random.default_rng([i, 91])
        whole = [t for t in trials if len(t["rows"]) == len(SEEDS)]
        leader = max(whole, key=lambda t: t["score"]) if whole else None
        settings = (draw(space, rng) if i < random
                    else step(leader["settings"], space, rng))
        rows = []
        for seed in SEEDS:
            rows.append(scores(make, settings, seed))
            if leader and len(rows) == FIRST and (
                    best_guard(rows)[1] < best_guard(leader["rows"][:FIRST])[1] - BEHIND):
                break
        guard, score = best_guard(rows)
        trials.append({"settings": settings, "guard": guard, "score": round(score, 4),
                       "cpu": round(time.process_time() - started, 1),
                       "rows": [{g: round(v, 4) for g, v in row.items()} for row in rows]})
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print(arm, i, len(rows), guard, round(score, 4), settings, trials[-1]["cpu"], flush=True)


SECOND_SEEDS = tuple(range(32))
CAUTIONS = (0.0, 0.5, 1.0, 2.0, 4.0)
SLOW, QUICK = ("recurrent", "features"), "neighbours"
PITS = 36  # more than any valley opens


class _Remembered:
    """A learner's promises for eaten recipes at the first pits of a valley, kept on disk."""

    def __init__(self, kind: str, settings: Mapping, seed: int, heap: valley.Heap):
        looks = [valley.physics(seed).pit(pit)[1] for pit in range(PITS)]
        self.names = [tuple(look.tolist()) for look in looks]

        def learn():
            learner, rows = learners.LEARNERS[kind](heap, seed, settings), planner.candidates(heap, 0)
            return np.array([learner.promises(look, rows).numpy() for look in looks])

        self.food = valley.cached(f"promises-{kind}-{seed}", learn)

    def promises(self, look, rows):
        return torch.tensor(self.food[self.names.index(tuple(np.asarray(look).tolist()))])


def second_scores(kind: str, settings: Mapping, book: Mapping, seed: int) -> dict[str, float]:
    heap = valley.heap(valley.lesson(seed, "village15000"))
    if kind == "recipes":
        return {"none": valley.forecast(controls.recipe_book(heap, settings), seed)}
    learner = (learners.LEARNERS[kind](heap, seed, settings) if kind == QUICK
               else _Remembered(kind, settings, seed, heap))
    out, rows = {}, planner.candidates(heap, 0)
    for name, mind in (("", learner), (",book", controls.WithBook(
            learner, controls.Book(heap, book)))):
        plans = planner.planners(mind, heap, [(c, 0) for c in CAUTIONS], rows)
        out |= {f"{caution},0{name}": valley.forecast(plan, seed)
                for (caution, _), plan in plans.items()}
    return out


def second() -> None:
    first = {}
    for kind in ("recipes", QUICK, *SLOW):
        trials = json.loads((FOLDER / "tuning" / f"{kind}.json").read_text("utf-8"))["trials"]
        whole = [t for t in trials if len(t["rows"]) == len(SEEDS)]
        first[kind] = max(whole, key=lambda t: t["score"])["settings"]
    path = FOLDER / "tuning" / "second.json"
    out = json.loads(path.read_text("utf-8")) if path.exists() else {}
    for kind in first:
        if kind in out:
            continue
        trials: list = []
        for i in range(1 if kind in SLOW else 24):
            rng = np.random.default_rng([i, 92])
            settings = (first[kind] if i == 0 else draw(SPACES[kind], rng) if i < 16
                        else step(max(trials, key=lambda t: t["score"])["settings"], SPACES[kind], rng))
            rows = [second_scores(kind, settings, out["recipes"]["settings"] if out else {}, seed)
                    for seed in SECOND_SEEDS]
            guard, score = best_guard(rows)
            trials.append({"settings": settings, "guard": guard, "score": round(score, 4),
                           "guards": {g: round(float(np.mean([row[g] for row in rows])), 4)
                                      for g in rows[0]},
                           "rows": [round(float(row[guard]), 4) for row in rows]})
            print(kind, i, guard, round(score, 4), settings, flush=True)
        out[kind] = {**max(trials, key=lambda t: t["score"]), "trials": [
            {k: v for k, v in t.items() if k != "rows"} for t in trials]}
        path.write_text(json.dumps(out, indent=1) + "\n", "utf-8")


if __name__ == "__main__" and sys.argv[1:] == ["second"]:
    second()
elif __name__ == "__main__":
    names = sys.argv[1:]
    further = names[0] == "more"
    for name in names[further:]:
        ranges = SPACES[name]
        if further:
            ranges = {**ranges, **{key: WIDER[key] for key in WIDER if key in ranges}}
        tune(name, {**learners.LEARNERS, "recipes": controls.recipe_book}[name], ranges,
             more=8 * further)
