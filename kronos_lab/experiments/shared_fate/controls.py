"""Rivals without the shared rule. They get the same cells, prices and losses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mechanism import SLEEPERS, Policy, Village
from .world import World


@dataclass(frozen=True)
class Rule:
    """A fixed storage rule: mend first, otherwise mix the partners least likely to die together."""

    partners: int = 3
    layers: int = 3  # circles that may protect one cell
    restless: bool = False  # may a redundant cell leave a circle that shares a fate


SHARED = 0.5  # links above this count as one fate


class HandWritten(Village):
    """A village whose rule is written by hand and knows what the shared rule knows."""

    def __init__(self, world: World) -> None:
        super().__init__(world, Policy())
        self.one_skull = self.skull[:, None] == self.skull[None, :]

    @property
    def link(self) -> np.ndarray:
        """Shared fate. One head is one fate even before anyone in it has died."""
        return np.maximum(self.rho, self.one_skull)


class StorageRule(HandWritten):
    """Hand-written erasure coding: everything the idea has except the learned choice."""

    def __init__(self, world: World, rule: Rule) -> None:
        super().__init__(world)
        self.rule = rule

    def fill(self, cell: int) -> None:
        risk = self.at_risk()
        mends = [(self.rescued(s) + risk[s].sum(), g, s) for g, s in self.broken()]
        if mends and max(mends)[0] > 0:
            _, ghost, survivors = max(mends)
            self.mend(cell, survivors, ghost)
        elif partners := self.pick(cell):
            self.recruit(cell, partners)

    def sound(self, circle: list[int]) -> bool:
        """Do all members have separate fates?"""
        key = tuple(circle)
        if key not in self.odds:
            link = self.link[np.ix_(circle, circle)]
            self.odds[key] = float((link - np.eye(len(circle))).max() < SHARED)
        return self.odds[key] == 1.0

    def layers(self) -> np.ndarray:
        """Circles without a shared fate that protect each cell."""
        whole = [c for c in self.circles if min(c) >= 0 and self.sound(c)]
        members = [cell for circle in whole for cell in circle]
        return np.bincount(np.array(members, int), minlength=self.size)

    def at_risk(self) -> np.ndarray:
        return self.worth() * 0.1 ** self.layers()

    def pick(self, cell: int) -> list[int]:
        """The least protected cells, each with the lowest shared fate to those before."""
        layers, link = self.layers(), self.link
        free = self.allowed(cell) & (self.worth() > 0) & (layers < self.rule.layers)
        cost = 1e-6 * self.rng.random(self.size) + layers
        nearest, partners = link[cell], []
        while free.any() and len(partners) < self.rule.partners:
            j = int(np.where(free, nearest + cost, np.inf).argmin())
            partners.append(j)
            free[j] = False
            nearest = np.maximum(nearest, link[j])
        return partners if self.mix(partners)[1] else []

    def dream(self) -> None:
        useless = (self.cover == 0) & (self.bare < 0) & (self.load == 0)
        moving = useless | ((self.cover == 1) & (self.bare < 0) & self.rule.restless)
        for cell in self.rng.permutation(np.flatnonzero(moving))[:SLEEPERS].tolist():
            circle = next((c for c in self.circles if cell in c), None)
            if circle:
                if self.sound(circle):
                    continue
                self.leave(circle)
            partners = self.pick(cell)
            if partners and self.sound([cell, *partners]):
                self.recruit(cell, partners)
            elif circle:
                self.join(circle)


@dataclass(frozen=True)
class Copying:
    worth: float = 0.2  # energy that a protected average table is worth
    spare: float = 0.15  # worth of each further copy, relative to the last


class Specialists(HandWritten):
    """Each cell keeps one plain table; blanks copy what is rare, dear and safe to share."""

    def __init__(self, world: World, copying: Copying) -> None:
        super().__init__(world)
        self.copying = copying

    def gains(self, cell: int) -> tuple[np.ndarray, float]:
        """Net worth of copying each other cell, and worth of what the cell holds now.

        Each copy cuts the chance of losing a table to ``spare``, less so when it
        shares a fate with an earlier copy.
        """
        link, spare = self.link, self.copying.spare
        exposure, holders = np.ones(len(self.value)), {}
        for c in np.flatnonzero(self.bare >= 0).tolist():
            if c == cell:
                continue
            item = int(self.bare[c])
            if item in holders:
                exposure[item] *= spare + (1 - spare) * link[c, holders[item]].max()
            holders.setdefault(item, []).append(c)
        value = np.zeros(len(self.value))
        for item, cells in holders.items():
            value[item] = exposure[item] * (1 - spare) * (1 - link[cell, cells].max())
        value *= self.copying.worth * self.value
        own = int(self.bare[cell])
        held = own >= 0 and (value[own] if own in holders else np.inf)
        gains = value[self.bare] - self.talk * (self.skull != self.skull[cell])
        gains[(self.bare < 0) | (np.arange(self.size) == cell)] = -np.inf
        return gains + 1e-9 * self.rng.random(self.size), float(held)

    def copy(self, cell: int, source: int) -> None:
        self.overwrite(cell, self.content[source], self.tags[source])
        self.messages += self.crossing(cell, [source])

    def fill(self, cell: int) -> None:
        gains, _ = self.gains(cell)
        source = int(gains.argmax())
        if gains[source] > 0:
            self.copy(cell, source)

    def dream(self) -> None:
        spare = np.flatnonzero((self.copies() > 1) & (self.bare >= 0))
        for cell in self.rng.permutation(spare)[:SLEEPERS].tolist():
            if self.copies()[cell] < 2:
                continue
            gains, staying = self.gains(cell)
            source = int(gains.argmax())
            if gains[source] > staying:
                self.copy(cell, source)


class Forgetful(Village):
    """The controller with no memory: it refuses every plant it cannot judge.

    Refusing is its best policy, because eating blindly loses energy on average.
    """

    def __init__(self, world: World) -> None:
        super().__init__(world, Policy(council=False))

    def step(self, t: int) -> None:
        energy = np.mean([self.world.forage(t, b) for b in range(self.world.regime.blights)])
        self.log.append({"energy": energy, "messages": 0, "net": energy, "recall": 0.0})


class PerfectCode(Village):
    """An upper bound: a central code that never fails, at one message per lost cell."""

    def __init__(self, world: World) -> None:
        super().__init__(world, Policy())

    def step(self, t: int) -> None:
        blights = self.world.regime.blights
        tables = [self.world.tables[item] for item in self.world.strikes[t]]
        energy = np.mean([self.world.forage(t, b, table) for b, table in enumerate(tables)])
        messages = len(self.world.losses[t]) + blights
        net = energy - self.talk * messages
        self.log.append({"energy": energy, "messages": messages, "net": net, "recall": 1.0})
