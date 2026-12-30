"""Do genes invent the dowry? Trust and writing start at exactly zero in everyone.

Each deme has one loom. A life reads its deme's loom as far as its genes trust it,
and writes to it at death as strongly as its genes say, at a cost. Parents win
local tournaments on food minus that cost. Nothing rewards reading or writing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from kronos_lab.experiments.zestrea.mechanism import Loom, Rule, live
from kronos_lab.experiments.zestrea.world import Ecology, World

GENES = ("trust", "writing", "heresy", "step")
LOWEST = np.array([0.0, 0.0, 0.0, 0.1])
HIGHEST = np.array([1.0, 0.5, 1.0, 2.0])
MIGRATION = 0.1


@dataclass(frozen=True)
class Village:
    demes: int = 10
    per_deme: int = 8
    generations: int = 240
    era: int = 40
    mutation: float = 0.06  # as a share of each gene's range
    tournament: int = 3
    heresy: float = 0.3  # inherited by the first generation; silent while trust is zero
    cost: float = 0.1  # food lost per unit of writing strength


def evolve(
    ecology: Ecology,
    village: Village,
    seed: int,
    wiped: bool = False,
    frozen: bool = False,
    blind: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns food and mean genes per generation.

    ``wiped`` destroys every loom before the dead of each generation write, so a
    loom never holds more than one generation. ``frozen`` keeps all genes at their
    first value. ``blind`` picks parents at random, which leaves only drift.
    """
    lives = village.demes * village.per_deme
    ecology = replace(ecology, lives=lives, era=village.era, generations=village.generations)
    world, rng = World(ecology, seed), np.random.default_rng([seed, 9])

    def new_looms() -> list[Loom]:
        return [Loom(ecology.cues, ecology.relevant, ecology.delays, rng)
                for _ in range(village.demes)]

    looms = new_looms()
    genes = np.tile([0.0, 0.0, village.heresy, 1.0], (lives, 1))
    deme = np.repeat(np.arange(village.demes), village.per_deme)
    food_log, gene_log = [], []
    for generation in range(village.generations):
        season = world.season(generation)
        trust, writing, heresy, step = genes.T
        written = np.array([loom.written for loom in looms])[deme]
        rule = Rule(
            np.stack([loom.where for loom in looms])[deme],
            np.stack([loom.when for loom in looms])[deme],
            trust * written,  # a blank loom says nothing
            heresy,
            step,
        )
        eaten, evidence = live(season, rule)
        food = season.food(eaten)
        food_log.append(food.mean())
        gene_log.append(genes.mean(0))
        if wiped:
            looms = new_looms()
        for i in np.flatnonzero(writing > 0.01):
            looms[deme[i]].write(evidence[i], writing[i])
        if frozen:
            continue
        fitness = rng.standard_normal(lives) if blind else food - village.cost * writing
        local = deme[:, None] * village.per_deme + rng.integers(
            0, village.per_deme, (lives, village.tournament))
        anywhere = rng.integers(0, lives, (lives, village.tournament))
        rivals = np.where(rng.random((lives, 1)) < MIGRATION, anywhere, local)
        parents = rivals[np.arange(lives), fitness[rivals].argmax(1)]
        spread = village.mutation * (HIGHEST - LOWEST) * rng.standard_normal(genes.shape)
        genes = np.clip(genes[parents] + spread, LOWEST, HIGHEST)
    return np.array(food_log), np.array(gene_log)
