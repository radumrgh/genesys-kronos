"""Six settings for each family of arms, on the same six seeds below 1000.

    python -m kronos_lab.experiments.case_law.tune [family ...]

Only the harvest in the turning world is compared. Ablations inherit the settings
of case law, and the fossil with more memory those of the fossil.
"""

from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np

from . import controls as c
from .arms import FULL, live
from .mechanism import CaseLaw, LawSettings
from .world import make_world

SEEDS = range(100, 106)
BASE = LawSettings()
_LAW = [
    {},
    {"majority": 0.8},
    {"readers": 1},
    {"dreams": 3},
    {"amendments": 3},
    {"dreams": 3, "amendments": 3},
]
_FOSSIL = [{"amendments": a, "anywhere": w} for a in (1, 3, 6) for w in (False, True)]
_APPRENTICE = [
    {"anywhere": w, **extra}
    for w in (False, True)
    for extra in ({}, {"agreed": 0.6}, {"pooled": True})
]
_ARCHIVE = [{"questions": q, "close_enough": e} for q in (32, 200) for e in (0.8, 0.95, 1.0)]

FAMILIES = {
    "case_law": (lambda **k: CaseLaw(replace(BASE, **k)), _LAW),
    "random_case": (lambda **k: c.RandomCase(replace(BASE, **k)), _LAW),
    "fossil": (lambda **k: c.Fossil(replace(BASE, **k)), _FOSSIL),
    "apprentice": (lambda **k: c.Apprentice(replace(BASE, **k)), _APPRENTICE),
    "archive": (c.Archive, _ARCHIVE),
}


def main(names: list[str]) -> None:
    for name in names or FAMILIES:
        build, options = FAMILIES[name]
        for knobs in options:
            harvests = [
                live(build(**knobs), make_world(seed, FULL), seed)["harvest"] for seed in SEEDS
            ]
            spread = np.std(harvests, ddof=1) / len(harvests) ** 0.5
            print(
                f"| {name} | {knobs or 'default'} | {np.mean(harvests):.3f} +- {spread:.3f} |",
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1:])
