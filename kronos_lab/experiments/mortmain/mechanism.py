"""The dead hand: hidden units are houses, the gradient is insurance money.

A house holds one creed ("whoever does all of these dies") and a stake of wealth
on it. The village prices a life at 1 - (1 - b0) exp(-sum of the stakes whose
creed covers it). When lives end, every house settles with the lives it covered.
Its cash flow is exactly the derivative of the log-likelihood in its own wealth.
Deaths the market did not price found new creeds and unseat poor houses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kronos_lab.experiments.mortmain.world import (
    BACKGROUND,
    PRACTICES,
    VILLAGERS,
    LogSurvival,
    fires,
)


@dataclass(frozen=True)
class Settings:
    rate: float = 0.35  # how fast money becomes wealth
    hear: int = 96  # creeds a newborn hears, in proportion to wealth
    readings: int = 64  # survivors' records read by an heir
    stake: float = 0.25  # wealth of a new creed
    memory: int = 1  # generations of survivors kept on record
    evict: int = 16  # most houses unseated in one generation; 0 is an ablation
    strength: float = 2.3  # how strongly a villager believes a creed they heard
    by_wealth: bool = False  # True: believe a creed in proportion to its wealth
    # Extensions, off in the full mechanism as its inventor described it.
    council: float = 0.0  # share of new creeds that are councils (depth)
    tolerance: float = 0.0  # share of survivors who may contradict a new creed
    # Ablations. The full mechanism uses the defaults.
    gossip: bool = True  # False: everyone hears every creed
    deaf: float = 0.0  # without gossip: chance to miss a creed, whatever its wealth
    market: bool = True  # False: wealth never moves, creeds expire with age
    lifespan: int = 8  # without a market: generations until a creed expires
    prune: bool = True  # False: the whole life of the dead becomes the creed
    shuffle: bool = False  # True: the bereaved are told of the wrong deaths
    registry: bool = True  # False: grandparents' lives are not on record


class Mortmain:
    houses = VILLAGERS
    ruin, cap = 0.08, 3.0  # a poorer house is bankrupt, a richer one is taxed
    surprise = 0.5  # a death priced below this was not foreseen

    def __init__(self, width: int, rng: np.random.Generator, settings: Settings):
        self.rng, self.s = rng, settings
        self.creed = np.zeros((self.houses, width))
        self.members = np.zeros((self.houses, self.houses))  # councils: creeds as clauses
        self.quorum = np.zeros(self.houses)
        self.wealth = np.zeros(self.houses)  # zero is an empty seat
        self.age = np.zeros(self.houses, int)
        self.graveyard: list[np.ndarray] = []  # lives of recent survivors

    # -- price and settlement -------------------------------------------------
    def covers(self, x: np.ndarray, seats: np.ndarray | None = None) -> np.ndarray:
        """Which lives each creed covers. A council counts creeds as clauses."""
        x = self._on_record(x)
        council = self.members.any(axis=1)
        if not council.any():
            some = slice(None) if seats is None else seats
            return fires(x, self.creed[some], self.quorum[some])
        out = fires(x, self.creed, self.quorum) & (self.wealth > 0) & ~council
        votes = x @ self.creed[council].T + out @ self.members[council].T
        out[:, council] = votes > self.quorum[council] - 0.5
        return out if seats is None else out[:, seats]

    def _on_record(self, x: np.ndarray) -> np.ndarray:
        if self.s.registry:
            return x
        return np.hstack([x[:, :PRACTICES], np.zeros_like(x[:, PRACTICES:])])

    def price(self, x: np.ndarray) -> np.ndarray:
        return 1 - (1 - BACKGROUND) * np.exp(-(self.covers(x) @ self.wealth))

    def cash_flow(self, x: np.ndarray, died: np.ndarray) -> np.ndarray:
        """A covered life costs its house 1 if it lived and pays (1-p)/p if it died."""
        p = self.price(x)
        return np.where(died, (1 - p) / p, -1.0) @ self.covers(x)

    def _settle(self, x: np.ndarray, died: np.ndarray) -> None:
        if self.s.market:
            growth = np.exp(np.clip(self.s.rate * self.cash_flow(x, died), -3, 3))
            self.wealth = np.minimum(self.wealth * growth, self.cap)
            self._unseat(np.flatnonzero(self.wealth < self.ruin))
        else:
            self.age += 1
            self._unseat(np.flatnonzero(self.age >= self.s.lifespan))

    def _unseat(self, seats: np.ndarray) -> None:
        self.wealth[seats] = 0
        self.members[:, seats] = 0  # nobody can cite a creed that has no house
        self.members[seats] = 0

    # -- learning from the dead -----------------------------------------------
    def learn(self, x: np.ndarray, died: np.ndarray) -> None:
        x = self._on_record(x)
        if self.s.shuffle:
            died = self.rng.permutation(died)
        price = self.price(x)
        self._settle(x, died)
        self.graveyard = [*self.graveyard, x[~died]][-self.s.memory :]
        dead, shock = x[died], 1 - price[died]
        if not len(dead) or shock.max() < 0.3:
            return
        empty = int((self.wealth == 0).sum())
        rank = self.wealth if self.s.market else self.rng.random(self.houses)
        poorest = np.argsort(np.where(self.wealth > 0, rank, np.inf))
        excess = min(int((shock > self.surprise).sum()) - empty, self.s.evict)
        self._unseat(poorest[: max(excess, 0)])
        records = np.concatenate(self.graveyard)
        for seat in np.flatnonzero(self.wealth == 0):
            body = dead[self.rng.choice(len(dead), p=shock / shock.sum())]
            self._found(seat, body, self._read(records))

    def _read(self, records: np.ndarray) -> np.ndarray:
        if not len(records):
            return records
        return records[self.rng.integers(0, len(records), self.s.readings)]

    def _found(self, seat: int, body: np.ndarray, survivors: np.ndarray) -> None:
        self.creed[seat], self.quorum[seat] = body, body.sum()
        if self.rng.random() < self.s.council:
            self._convene(seat, body, survivors)
        elif self.s.prune:
            self.creed[seat] = self.schism(body, survivors)
            self.quorum[seat] = self.creed[seat].sum()
        self.wealth[seat], self.age[seat] = self.s.stake, 0

    def schism(self, body: np.ndarray, survivors: np.ndarray) -> np.ndarray:
        """Drop every clause that no survivor on record proves to be needed."""
        allowed = self.s.tolerance * len(survivors)
        creed = body.copy()
        missing = creed.sum() - survivors @ creed  # clauses each survivor did not do
        for clause in self.rng.permutation(np.flatnonzero(creed)):
            left = missing - (1 - survivors[:, clause])
            if creed.sum() > 1 and (left < 0.5).sum() <= allowed:
                creed[clause], missing = 0, left
        return creed

    def _convene(self, seat: int, body: np.ndarray, survivors: np.ndarray) -> None:
        """A council's clauses are practices and other creeds. It needs one vote
        more than any survivor on record had. (Needing every vote would add nothing:
        a conjunction of conjunctions is a conjunction.)"""
        single = ~self.members.any(axis=1) & (self.wealth > 0)
        cited = (self.covers(body[None])[0] > 0) & single
        self.members[seat] = cited
        votes = survivors @ body + self.covers(survivors)[:, cited].sum(axis=1)
        self.quorum[seat] = min(votes.max(initial=0) + 1, body.sum() + cited.sum())

    # -- use --------------------------------------------------------------------
    def beliefs(self) -> LogSurvival:
        """Gossip is the exploration: whoever missed a doubtful creed tests it."""
        seats = np.flatnonzero(self.wealth)
        heard = np.zeros((VILLAGERS, len(seats)))
        if self.s.gossip and len(seats):
            share = self.wealth[seats] / self.wealth[seats].sum()
            tales = self.rng.choice(len(seats), (VILLAGERS, self.s.hear), p=share)
            np.put_along_axis(heard, tales, 1, axis=1)
            heard[seats, np.arange(len(seats))] = 1  # a house knows its own creed
        elif len(seats):
            heard[:] = self.rng.random(heard.shape) >= self.s.deaf
        weight = -self.s.strength * heard
        if self.s.by_wealth:
            weight = weight * self.wealth[seats]
        return lambda x: np.einsum("vh,vh->v", weight, self.covers(x, seats))

    def ask(self, x: np.ndarray) -> np.ndarray:
        return self.price(x)
