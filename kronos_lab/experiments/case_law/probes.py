"""Two questions about the mechanism, asked on tuning seeds. Not part of the verdict.

    python -m kronos_lab.experiments.case_law.probes

1. In the inventor's own world (one symbolic body, no seasons, no deviants), does this
   implementation find what the toy found?
2. When a case enters a docket, how often is its ruling wrong?
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import controls as c
from .arms import FULL, LAW
from .mechanism import CaseLaw, Village
from .world import BASE, Body, make_world, table

ONE_BODY = Body("symbolic", tuple(range(BASE)), 0)


class OneBodyVillage(Village):
    def stranger(self) -> Body:
        return ONE_BODY


def inventors_world() -> None:
    settings = replace(FULL, seasons=(), neural_share=0.0, trials=0)
    for memory in (3, 4):
        law = replace(LAW, memory=memory, readers=1)
        for culture in (CaseLaw, c.RandomCase, c.Fossil, c.OneVoice):
            harvests = []
            for seed in range(200, 206):
                world = make_world(seed, settings)
                same = tuple(tuple(ONE_BODY for _ in row) for row in world.bodies)
                village = OneBodyVillage(replace(world, bodies=same), culture(law), seed)
                harvests.append(np.mean(village.live()[40:]))
            spread = np.std(harvests, ddof=1) / len(harvests) ** 0.5
            print(
                f"| {memory} cases | {culture.__name__} | {np.mean(harvests):.3f} +- {spread:.3f} |"
            )


def _watched(base: type[CaseLaw]) -> type[CaseLaw]:
    class Watched(base):
        def __init__(self, settings):
            super().__init__(settings)
            self.wrong: list[bool] = []

        def _dream(self, village, word):
            before = self.dockets[word]
            super()._dream(village, word)
            after = self.dockets[word]
            if after is not before:
                truth = table(village.world.truth[village.generation][word])
                self.wrong.append(bool(truth[after.cases[-1]] != after.rulings[-1]))

    return Watched


def wrong_rulings() -> None:
    for seasons in ((), FULL.seasons):
        for base in (CaseLaw, c.RandomCase):
            shares, admitted = [], []
            for seed in range(100, 104):
                culture = _watched(base)(LAW)
                Village(make_world(seed, replace(FULL, seasons=seasons)), culture, seed).live()
                shares.append(np.mean(culture.wrong))
                admitted.append(len(culture.wrong))
            print(
                f"| {len(seasons)} seasons | {base.__name__} | {np.mean(admitted):.0f} admitted "
                f"| {np.mean(shares):.3f} wrong |"
            )


if __name__ == "__main__":
    inventors_world()
    wrong_rulings()
