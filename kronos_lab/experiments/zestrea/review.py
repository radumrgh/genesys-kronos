"""Independent review: a stronger control and worlds the author did not try. No verdict here.

    python -m kronos_lab.experiments.zestrea.review            # tunes and runs what is missing

The library of elders wins, but why? Either some elder's garden resembles mine, or the
memories, taken together, only trace the shared directions, and then they carry how to
learn after all. ``BeliefLoom`` separates the two: it is as small as a loom (104 numbers)
and keeps no elder apart from the others, but the dead write what they came to believe
instead of their raw evidence.
"""

from __future__ import annotations

import json
import sys
from collections import deque
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from kronos_lab.experiments.zestrea import arms, controls, mechanism, tune
from kronos_lab.experiments.zestrea.mechanism import TINY
from kronos_lab.experiments.zestrea.world import Ecology, Season, World, orthonormal

RECORD = Path(__file__).parent / "review.json"
SEEDS = range(5000, 5010)
WORLDS = {
    "base": {},
    "two gardens per life": {"gardens": 2},
    "coloured cues": {"colour": 1.0},
}


class BeliefLoom:
    """A subspace and a delay belief, written by each death from the elder's posterior.

    ``archive`` > 0 instead keeps every belief of that many generations and takes their
    leading directions: the library's kind of memories, with who knew what thrown away.
    With one generation, what reaches the newborn is still only 104 numbers.
    ``where`` False passes on the delay alone, 8 numbers.
    """

    def __init__(self, ecology: Ecology, seed: int, bonus: float, heresy: float,
                 stranger: float, writing: float = 0.0, archive: int = 0,
                 where: bool = True, fade: float = 1.0) -> None:
        self.ecology, self.bonus, self.heresy = ecology, bonus, heresy
        self.stranger, self.writing, self.fade = stranger, writing, fade
        self.use_where = where
        rng = np.random.default_rng([seed, 7])
        self.where = orthonormal(rng.standard_normal((ecology.cues, ecology.relevant)))
        self.when = np.full(ecology.delays, 1 / ecology.delays)
        self.beliefs: deque | None = deque(maxlen=archive) if archive else None
        self.votes: deque = deque(maxlen=archive or 1)
        self.written = False

    def generation(self, season: Season) -> np.ndarray:
        eco = self.ecology
        n, even = season.lives, np.full(eco.delays, 1 / eco.delays)
        plain = np.eye(eco.cues) / eco.cues
        priors, chances = [plain], [np.log(even)[None, :, None]]
        if self.written:
            shaped = plain
            if self.use_where:
                shaped = ((1 - self.heresy) * self.where @ self.where.T / eco.relevant
                          + self.heresy * plain)
            priors.append(shaped)
            chances[0] = chances[0] + np.log(self.stranger)
            when = 0.8 * self.when + 0.2 * even
            chances.append(np.log(when * (1 - self.stranger))[None, :, None])
        nobody = np.zeros((n, season.meals, 1))
        filters = [
            controls.BeliefFilter(
                np.matmul(season.cues @ prior, season.cues.transpose(0, 2, 1)),
                nobody, eco.delays, eco.noise, self.fade)
            for prior in priors]
        eaten, chosen = controls.bayes_live(season, filters, chances, self.bonus)
        beliefs = sum(controls.evidence_of(part, weight, season, eaten) @ prior
                      for part, weight, prior in zip(filters, chosen, priors, strict=True))
        beliefs = beliefs / np.maximum(np.linalg.norm(beliefs, axis=1, keepdims=True), TINY)
        self._write(beliefs, sum(weight.sum(2) for weight in chosen))
        return eaten

    def _write(self, beliefs: np.ndarray, delays: np.ndarray) -> None:
        self.written = True
        if self.beliefs is None:
            for belief, delay in zip(beliefs, delays, strict=True):
                step = np.outer(belief, belief @ self.where)
                self.where = orthonormal(self.where + self.writing * step)
                self.when = (1 - self.writing) * self.when + self.writing * delay
            return
        self.beliefs.append(beliefs)
        self.votes.append(delays.mean(0))
        everything = np.concatenate(self.beliefs)
        self.where = np.linalg.eigh(everything.T @ everything)[1][:, -self.ecology.relevant:]
        self.when = np.mean(self.votes, 0)


def _belief_loom(eco: Ecology, seed: int, s: Mapping, **fixed) -> np.ndarray:
    culture = BeliefLoom(eco, seed, **s, **fixed)
    return arms._score(World(eco, seed), range(eco.generations),
                       lambda g, season: culture.generation(season))


READER = {"bonus": (0.05, 3.0), "heresy": (0.01, 0.3), "stranger": (0.02, 0.5)}
NEW_ARMS = {
    "belief_loom": (_belief_loom, {**READER, "writing": (0.03, 0.5)}),
    "belief_archive": (_belief_loom, {**READER, "archive": [1, 2, 3]}),
    "delay_only": (lambda *a: _belief_loom(*a, where=False, heresy=1.0),
                   {"bonus": (0.05, 3.0), "stranger": (0.02, 0.5), "writing": (0.03, 0.5)}),
}
OLD_ARMS = ("loom", "loom_bayes", "library", "bayes")
# The library has the widest search space, so it gets three more trials where fading matters.
MORE = [{**arms.tuned()["library"], "fade": fade} for fade in (0.98, 0.95, 0.9)]
NEW_ARMS["library_more"] = (arms.FOOD_ARMS["library"][0], MORE)
FADING = ("loom_bayes", "library", "bayes", "belief_loom", "belief_archive", "delay_only")
PLAN = {
    "base": tuple(NEW_ARMS),
    "two gardens per life": (*OLD_ARMS, "belief_loom", "belief_archive", "library_more"),
    "coloured cues": (*OLD_ARMS, "belief_loom"),
}


def tune_arm(arm: str, world: str) -> dict:
    """The author's budget and seeds. Old arms keep their settings in the base world."""
    function, space = (NEW_ARMS.get(arm) or arms.FOOD_ARMS[arm])
    if world == "two gardens per life" and arm in FADING:
        space = {**space, "fade": [1.0, 0.98, 0.95, 0.9]}
    eco = replace(Ecology(), **WORLDS[world])
    proposals = space if isinstance(space, list) else [
        tune.draw(space, np.random.default_rng([i, 77])) for i in range(tune.TRIALS)]
    if arm in arms.tuned():  # the setting that was best in the author's world is tried too
        proposals[-1] = dict(arms.tuned()[arm])
    trials = [{"settings": s, "score": round(float(np.mean(
        [function(eco, seed, s).mean() for seed in tune.SEEDS])), 4)} for s in proposals]
    return {"chosen": max(trials, key=lambda t: t["score"])["settings"], "trials": trials}


def tune_exploration() -> dict:
    """The loom's random tasting was a constant, while the Bayesian arms tuned their curiosity."""
    fixed, chosen, trials = mechanism.EXPLORATION, arms.tuned()["loom"], []

    def food(exploration: float, step: float, seeds) -> list[float]:
        mechanism.EXPLORATION = exploration
        settings = {**chosen, "step": step}
        return [float(arms.FOOD_ARMS["loom"][0](Ecology(), s, settings).mean()) for s in seeds]

    try:
        for exploration in (0.0, 0.1, 0.2, 0.3, 0.45, 0.6):
            for step in (0.4, 0.58, 0.8, 1.1):
                score = round(float(np.mean(food(exploration, step, tune.SEEDS))), 4)
                trials.append({"exploration": exploration, "step": step, "score": score})
        best = max(trials, key=lambda t: t["score"])
        return {"chosen": best, "trials": trials,
                "food": food(best["exploration"], best["step"], SEEDS)}
    finally:
        mechanism.EXPLORATION = fixed


def main(worlds: list[str]) -> None:
    record = json.loads(RECORD.read_text("utf-8")) if RECORD.exists() else {}
    for world in worlds or WORLDS:
        for arm in PLAN[world]:
            entry = record.setdefault(world, {}).setdefault(arm, {})
            if "food" in entry:
                continue
            entry.update(tune_arm(arm, world))
            function = (NEW_ARMS.get(arm) or arms.FOOD_ARMS[arm])[0]
            eco = replace(Ecology(), **WORLDS[world])
            entry["food"] = [float(function(eco, s, entry["chosen"]).mean()) for s in SEEDS]
            RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
            print(world, arm, round(float(np.mean(entry["food"])), 4), entry["chosen"],
                  flush=True)
    if "loom_exploration" not in record["base"]:
        record["base"]["loom_exploration"] = tune_exploration()
        RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
