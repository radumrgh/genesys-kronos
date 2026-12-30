"""Independent review: stronger rivals, a rescue attempt, a causal test, other worlds.

    python -m kronos_lab.experiments.case_law.review tune
    python -m kronos_lab.experiments.case_law.review compare > runs.jsonl
    python -m kronos_lab.experiments.case_law.review table runs.jsonl

Not part of the frozen verdict. Settings are chosen on seeds 100 to 105 and compared
on seeds from 5000, which the builder never used.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from . import controls as c
from .arms import ASKING, FULL, LAW, live
from .mechanism import CaseLaw, LawSettings, Village
from .world import R, V, World, decode, make_world, table

TUNING = range(100, 106)
FRESH = range(5000, 5012)
MOVES = (0, 12, 27, 42, 57, 72)  # between the seasons, never on one


# ---- a stronger rival, a rescue and an oracle that isolates one cause --------


class Canon(CaseLaw):
    """The same dreams, all of them on the first night, while the founders still know.

    After that night only food may change a docket. Same memory, no more compute than
    case law spends in 80 nights: it asks whether the law has to be a *living* one.
    """

    def __init__(self, settings: LawSettings = LAW, nights: int = 30) -> None:
        super().__init__(settings)
        self.nights = nights

    def sleep(self, village, word):
        if village.generation == 0:
            for _ in range(self.nights):
                self._dream(village, word)


class Careful(CaseLaw):
    """Rescue attempt: a case is admitted only where strangers disagree among themselves.

    If every stranger contradicts the elders, the elders may be the ones who err. The
    ruling needs a second stranger's support before it can become law.
    """

    def __init__(self, settings: LawSettings = LAW, strangers: int = 2, rest: int = 3) -> None:
        super().__init__(settings)
        self.strangers = strangers
        self.rest = rest  # dream only every so many generations

    def sleep(self, village, word):
        if village.generation % self.rest == 0:
            super().sleep(village, word)

    def _contested(self, village, docket, asked, ruling):
        support = np.zeros(len(asked), bool)
        for _ in range(self.strangers - 1):
            reading = self._read(village, docket)
            if reading is not None:
                support |= reading.answers(asked) == ruling
        return support


def truthful(base: type[CaseLaw]) -> type[CaseLaw]:
    """An impossible arm: a wrong ruling never enters a docket through a dream."""

    class Truthful(base):
        def _contested(self, village, docket, asked, ruling):
            truth = table(village.world.truth[village.generation][village.dreaming])
            return truth[asked] == ruling

        def _dream(self, village, word):
            village.dreaming = word
            super()._dream(village, word)

    return Truthful


# ---- worlds the author did not consider --------------------------------------


class Wanderers(Village):
    """The village moves house. In each land a raw material shows only three of the six
    values in every register, so founding cases come from places it has left behind."""

    def __init__(self, world: World, culture, seed: int) -> None:
        draws = np.random.default_rng([seed, 909])
        digits = decode(np.arange(V**R))
        self.lands = []
        for _ in MOVES:
            allowed = np.stack([np.isin(np.arange(V), draws.permutation(V)[:3]) for _ in range(R)])
            self.lands.append(np.flatnonzero(allowed[np.arange(R), digits].all(1)))
        materials = np.stack(
            [
                draws.choice(self.land(generation), world.materials.shape[1])
                for generation in range(world.settings.generations)
            ]
        )
        super().__init__(replace(world, materials=materials), culture, seed)

    def land(self, generation: int) -> np.ndarray:
        return self.lands[sum(move <= generation for move in MOVES) - 1]

    def raw(self, count: int) -> np.ndarray:
        return self.draws.choice(self.land(self.generation), count)


# ---- the comparison ----------------------------------------------------------

_CANON = [
    {"nights": n, "settings": replace(LAW, anywhere=w)} for n in (10, 30, 80) for w in (False, True)
]
_CAREFUL = [
    {"strangers": s, "settings": replace(LAW, majority=m), "rest": r}
    for s in (2, 3)
    for m, r in ((0.6, 1), (0.8, 1), (0.6, 3))
]
_APPRENTICE = [
    {"settings": replace(LAW, anywhere=w, **extra)}
    for w in (False, True)
    for extra in ({}, {"agreed": 0.6}, {"pooled": True})
]
FAMILIES = {
    "canon": (Canon, _CANON),
    "careful": (Careful, _CAREFUL),
    "apprentice": (c.Apprentice, _APPRENTICE),
}


def tune() -> None:
    for name, (build, options) in FAMILIES.items():
        for knobs in options:
            got = [live(build(**knobs), make_world(s, FULL), s)["harvest"] for s in TUNING]
            spread = np.std(got, ddof=1) / len(got) ** 0.5
            shown = ", ".join(f"{k}: {v}" for k, v in knobs.items() if k != "settings")
            law = knobs["settings"]
            shown += f" anywhere: {law.anywhere} majority: {law.majority}"
            shown += f" agreed: {law.agreed} pooled: {law.pooled}"
            print(f"| {name} | {shown} | {np.mean(got):.3f} +- {spread:.3f} |", flush=True)


FEW = replace(LAW, memory=3)
COMPARED = {
    "turning": {
        "case_law": lambda: CaseLaw(LAW),
        "random_case": lambda: c.RandomCase(LAW),
        "fossil": lambda: c.Fossil(LAW),
        "archive": lambda: c.Archive(questions=200),
        "apprentice": lambda: c.Apprentice(ASKING),
        "apprentice_pooled": lambda: c.Apprentice(replace(LAW, anywhere=True, pooled=True)),
        "canon": lambda: Canon(),
        "careful": lambda: Careful(),
        "truthful_case_law": lambda: truthful(CaseLaw)(LAW),
        "truthful_random_case": lambda: truthful(c.RandomCase)(LAW),
    },
    "wandering": {
        "case_law": lambda: CaseLaw(LAW),
        "random_case": lambda: c.RandomCase(LAW),
        "fossil": lambda: c.Fossil(LAW),
        "fossil_anywhere": lambda: c.Fossil(replace(LAW, anywhere=True)),
        "archive": lambda: c.Archive(questions=200),
        "canon": lambda: Canon(),
    },
    "three_cases": {
        "case_law": lambda: CaseLaw(FEW),
        "random_case": lambda: c.RandomCase(FEW),
        "fossil": lambda: c.Fossil(FEW),
        "canon": lambda: Canon(FEW),
    },
}


def compare(worlds: list[str]) -> None:
    for seed in FRESH:
        for name in worlds or COMPARED:
            dwell = Wanderers if name == "wandering" else Village
            for arm, build in COMPARED[name].items():
                out = live(build(), make_world(seed, FULL), seed, dwell)
                print(json.dumps({"world": name, "arm": arm, "seed": seed, **out}), flush=True)


def summary(path: str) -> None:
    runs: dict = defaultdict(lambda: defaultdict(dict))
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        run = json.loads(line)
        runs[run["world"]][run["arm"]][run["seed"]] = run["harvest"]
    for name, arms in runs.items():
        for arm, got in arms.items():
            seeds = sorted(set(got) & set(arms["case_law"]))
            gains = np.array([arms["case_law"][s] - got[s] for s in seeds])
            half = student_t.ppf(0.975, len(seeds) - 1) * gains.std(ddof=1) / len(seeds) ** 0.5
            print(
                f"| {name} | {arm} | {np.mean([got[s] for s in seeds]):.3f} | {gains.mean():+.3f} "
                f"[{gains.mean() - half:+.3f}, {gains.mean() + half:+.3f}] | {len(seeds)} |"
            )


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        tune()
    elif sys.argv[1] == "compare":
        compare(sys.argv[2:])
    else:
        summary(sys.argv[2])
