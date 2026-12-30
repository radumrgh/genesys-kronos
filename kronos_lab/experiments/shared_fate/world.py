"""A village that must act on arbitrary knowledge which outlives its people.

Blight m makes a random half of the plants poisonous. Table K_m says which, one
bit per plant. Knowing it means eating only safe plants; without it the best
policy is to refuse everything. A blight returns after more than one lifetime.
Everything random is drawn here in advance, so all arms meet the same deaths,
blights, food and luck.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PLANTS = 1024  # bits in a table; tags cost 54 bits, so content dominates
FOODS = 24  # plants met by the village during one blight
POISON = 2.0  # energy lost on a poisonous plant, against 1 gained on a safe one
FORGET = 0.01  # chance that a cell is lost on its own in a generation


@dataclass(frozen=True)
class Regime:
    name: str
    heads: int = 12
    cells: int = 6  # memory cells per head
    items: int = 54  # blights, one table each
    gens: int = 300
    blights: int = 3  # blights per generation
    talk: float = 0.004  # energy per message between heads
    rediscover: float = 0.5  # chance that an unknown blight is learnt the hard way
    pairs: bool = False  # does a head die alone or with its fate-mate
    redraw: int = 0  # generations between redraws of who shares a fate


REGIMES = {
    "target": Regime("target"),
    "shifting": Regime("shifting", pairs=True, redraw=60),
    "roomy": Regime("roomy", items=6, gens=100),  # one head can hold every table
}


@dataclass(frozen=True)
class World:
    regime: Regime
    seed: int
    tables: tuple[int, ...]  # tables[m] has bit p set when plant p is safe
    stakes: np.ndarray  # how much blight m matters, mean 1
    start: np.ndarray  # table held by each cell at birth of the world, or -1
    losses: tuple[np.ndarray, ...]  # cells lost in each generation
    partner: np.ndarray  # fate-mate of each head in each generation, or itself
    strikes: np.ndarray  # blights of each generation
    foods: np.ndarray  # plants met during each blight
    luck: np.ndarray  # rediscovery succeeds when luck < regime.rediscover

    def forage(self, t: int, b: int, table: int | None = None, eat_all: bool = False) -> float:
        """Energy from the plants met, as a share of what perfect knowledge gives."""
        if table is None and not eat_all:
            return 0.0
        blight = int(self.strikes[t, b])
        truth, gained, safe_seen = self.tables[blight], 0.0, 0
        for plant in self.foods[t, b].tolist():
            safe = truth >> plant & 1
            safe_seen += safe
            if eat_all or table >> plant & 1:
                gained += 1.0 if safe else -POISON
        return float(self.stakes[blight]) * gained / max(safe_seen, 1)


def make_world(regime: Regime, seed: int) -> World:
    rng = np.random.default_rng([seed, regime.items, regime.pairs])
    size, gens = regime.heads * regime.cells, regime.gens
    start = np.full(size, -1)
    start[rng.permutation(size)[: regime.items]] = np.arange(regime.items)
    stakes = rng.lognormal(0.0, 0.5, regime.items)
    partner = np.tile(np.arange(regime.heads), (gens, 1))
    losses = []
    for t in range(gens):
        if regime.pairs:
            if t % regime.redraw == 0:
                couples = rng.permutation(regime.heads).reshape(-1, 2)
                mates = np.empty(regime.heads, int)
                mates[couples[:, 0]], mates[couples[:, 1]] = couples[:, 1], couples[:, 0]
            partner[t] = mates
        dead = rng.integers(regime.heads)
        skull = np.arange(size) // regime.cells
        gone = (rng.random(size) < FORGET) | (skull == dead) | (skull == partner[t, dead])
        losses.append(np.flatnonzero(gone))
    return World(
        regime=regime,
        seed=seed,
        tables=tuple(int.from_bytes(rng.bytes(PLANTS // 8), "big") for _ in range(regime.items)),
        stakes=stakes / stakes.mean(),
        start=start,
        losses=tuple(losses),
        partner=partner,
        strikes=np.array(
            [rng.choice(regime.items, regime.blights, replace=False) for _ in range(gens)]
        ),
        foods=rng.integers(PLANTS, size=(gens, regime.blights, FOODS)),
        luck=rng.random((gens, regime.blights)),
    )
