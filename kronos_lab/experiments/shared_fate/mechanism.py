"""Selves as parity circles over cells that die together.

A cell holds the XOR of some knowledge tables and a tag saying which. A circle is
a set of cells whose contents XOR to zero, so any single lost member can be
rebuilt from the others. One rule chooses partners for every cell, whether they
sit in the same head or not. It sees heads only through the price of a message,
the share of partners in one skull, and a statistic of who was lost together.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import comb, exp

import numpy as np

from .world import World

MAX_PARTNERS = 5
FEATURES = 4 + MAX_PARTNERS
MEMORY = 0.96  # decay of the shared-fate statistic per generation
SLEEPERS = 4  # redundant cells that may leave their circle per generation
SETTLED = range(30, 40)  # generations after a redraw at which mixing is judged

# Used only until a predictor has been trained.
UNTRAINED = (-3.0, -1.0, 0.0, -2.0, 2.0, 1.7, 1.4, 1.1, 0.8)


@dataclass(frozen=True)
class Policy:
    """The rule's settings. Each ablation changes exactly one of the lower block."""

    theta: tuple[float, ...] = UNTRAINED  # P(repairable after the next loss)
    worth: float = 0.2  # energy that holding one average table is worth
    horizon: float = 1.0  # losses a member is expected to meet in a circle's life
    hold: float = 1.0  # reluctance of a cell to give up what it holds itself

    max_partners: int = 3
    sees_fate: bool = True
    sees_value: bool = True
    reach: str = "any"  # any, inside (one skull) or outside (never one's own skull)
    sleep: bool = True
    council: bool = True


class SharedFate:
    """How often cells were lost together. Bodies are never declared to it."""

    def __init__(self, size: int) -> None:
        self.joint = np.zeros((size, size))
        self.rho = np.zeros((size, size))

    def observe(self, lost: np.ndarray) -> None:
        self.joint *= MEMORY
        self.joint[np.ix_(lost, lost)] += 1.0
        own = self.joint.diagonal() + 0.5
        self.rho = self.joint / np.minimum(own[:, None], own[None, :])
        np.fill_diagonal(self.rho, 0.0)


def bits(mask: int) -> Iterable[int]:
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def solve(rows: Iterable[tuple[int, int]]) -> dict[int, int]:
    """Which single tables can be decoded, and from which cells, over GF(2).

    Each row is (tag, cells). Returns table -> mask of cells whose XOR is it.
    """
    pivots: dict[int, tuple[int, int]] = {}
    for tag, cells in sorted(rows, key=lambda row: row[0].bit_count()):
        for item in bits(tag):
            if item in pivots:
                tag ^= pivots[item][0]
                cells ^= pivots[item][1]
        if not tag:
            continue
        new = (tag & -tag).bit_length() - 1
        for item, (other, sources) in pivots.items():
            if other >> new & 1:
                pivots[item] = (other ^ tag, sources ^ cells)
        pivots[new] = (tag, cells)
    return {item: cells for item, (tag, cells) in pivots.items() if tag == 1 << item}


class Village:
    def __init__(self, world: World, policy: Policy) -> None:
        regime = world.regime
        self.world, self.policy, self.talk = world, policy, regime.talk
        self.size = regime.heads * regime.cells
        self.skull = np.arange(self.size) // regime.cells
        self.rng = np.random.default_rng([world.seed, 1])  # breaks ties
        self.fate = SharedFate(self.size)
        self.no_fate = np.zeros((self.size, self.size))
        self.value = np.ones(regime.items)  # stake seen when a table was last needed
        self.content = [0] * self.size
        self.tags = [0] * self.size
        self.bare = np.full(self.size, -1)  # the table a cell holds in plain form
        self.circles: list[list[int]] = []  # a lost member c is written as -(c + 1)
        self.cover = np.zeros(self.size, int)  # whole circles that contain each cell
        self.load = np.zeros(self.size)  # value decodable only with this cell's help
        self.odds: dict[tuple[int, ...], float] = {}  # chances of circles, this generation
        self.decoded: dict[int, int] = {}
        self.messages = 0
        self.log: list[dict[str, float]] = []
        for cell, item in enumerate(world.start.tolist()):
            if item >= 0:
                self.overwrite(cell, world.tables[item], 1 << item)

    # --- state -----------------------------------------------------------------

    @property
    def rho(self) -> np.ndarray:
        return self.fate.rho if self.policy.sees_fate else self.no_fate

    @property
    def known(self) -> set[int]:
        return set(self.decoded)

    def overwrite(self, cell: int, content: int, tag: int) -> None:
        self.content[cell], self.tags[cell] = content, tag
        self.bare[cell] = tag.bit_length() - 1 if tag.bit_count() == 1 else -1
        self.load[cell] = 0.0

    def worth(self) -> np.ndarray:
        return np.where(self.bare >= 0, self.value[self.bare], 0.0) + self.load

    def copies(self) -> np.ndarray:
        """How many cells hold the same plain table as each cell."""
        held = np.bincount(self.bare + 1, minlength=len(self.value) + 1)
        held[0] = 1
        return held[self.bare + 1]

    def at_risk(self) -> np.ndarray:
        """Value of each cell, times the chance that its circles would not rebuild it.

        A table held in several cells is as safe as its safest copy.
        """
        exposure = [1.0] * self.size
        for circle in self.circles:
            if min(circle) >= 0:
                fails = 1.0 - self.chance(circle)
                for c in circle:
                    exposure[c] *= fails
        exposed = np.array(exposure)
        safest = np.ones(len(self.value) + 1)
        np.minimum.at(safest, self.bare + 1, exposed)
        return self.worth() * np.where(self.bare >= 0, safest[self.bare + 1], exposed)

    def chance(self, circle: list[int]) -> float:
        """Predicted chance that the circle can rebuild what its next loss takes."""
        key = tuple(circle)
        if key not in self.odds:
            self.odds[key] = self.predict(self.describe(circle[0], circle[1:]))
        return self.odds[key]

    def predict(self, phi: np.ndarray) -> float:
        return 1.0 / (1.0 + exp(-float(phi @ self.policy.theta)))

    def join(self, circle: list[int]) -> None:
        self.circles.append(circle)
        self.cover[circle] += 1

    def leave(self, circle: list[int]) -> None:
        self.circles.remove(circle)
        self.cover[circle] -= 1

    def allowed(self, cell: int) -> np.ndarray:
        """Partners that this cell may recruit."""
        mask = np.array([tag != 0 for tag in self.tags])
        mask[cell] = False
        if self.policy.reach == "inside":
            mask &= self.skull == self.skull[cell]
        elif self.policy.reach == "outside":
            mask &= self.skull != self.skull[cell]
        return mask

    # --- the shared rule -------------------------------------------------------

    def describe(self, cell: int, partners: list[int]) -> np.ndarray:
        """Features of a candidate circle."""
        members = np.array([cell, *partners])
        pairs = len(members) * (len(members) - 1)
        links = self.rho[members[:, None], members]
        skulls = self.skull[members]
        same = np.count_nonzero(skulls[:, None] == skulls) - len(members)
        phi = np.zeros(FEATURES)
        phi[0], phi[1] = links.max(), links.sum() / pairs
        phi[2] = np.count_nonzero(skulls != skulls[0]) / 3
        phi[3] = same / pairs
        phi[3 + len(partners)] = 1.0
        return phi

    def utility(self, chance, saved, protected, crossing, partners: int, now: float = 1.0):
        """Value times change in survival, minus the price of the messages.

        ``saved`` is value rescued at once, ``protected`` is value that the circle
        can rebuild after the next loss with probability ``chance``. Later repairs
        need messages too.
        """
        policy = self.policy
        repairs = policy.horizon * chance
        return policy.worth * (saved + repairs * protected) - self.talk * crossing * (
            now + repairs * (partners + 1)
        )

    def judge(self, cell, partners, saved, protected, now=1.0) -> float:
        phi = self.describe(cell, partners)
        return self.utility(self.predict(phi), saved, protected, 3 * phi[2], len(partners), now)

    def grow(self, cell: int, risk: np.ndarray) -> tuple[float, list[int]]:
        """Build the best new circle, adding the partner that helps most each time."""
        free = self.allowed(cell)
        theta, rho, noise = self.policy.theta, self.rho, 1e-9 * self.rng.random(self.size)
        away = self.skull != self.skull[cell]
        link_max = link_sum = rho[cell]
        link_same = (~away).astype(float)
        top, total, same, crossing, protected = 0.0, 0.0, 0.0, 0, 0.0
        members: list[int] = []
        best: tuple[float, list[int]] = (0.0, [])
        for k in range(1, min(self.policy.max_partners, int(free.sum())) + 1):
            pairs = k * (k + 1) / 2
            tops = np.maximum(top, link_max)
            crossings = crossing + away
            score = (
                theta[0] * tops
                + theta[1] / pairs * (total + link_sum)
                + theta[2] / 3 * crossings
                + theta[3] / pairs * (same + link_same)
                + theta[3 + k]
            )
            chance = 1.0 / (1.0 + np.exp(-score))
            gains = self.utility(chance, 0.0, protected + risk, crossings, k) + noise
            gains[~free] = -np.inf
            j = int(gains.argmax())
            members.append(j)
            free[j] = False
            top, crossing = float(tops[j]), int(crossings[j])
            total, same = total + link_sum[j], same + link_same[j]
            protected += risk[j]
            if gains[j] > best[0] and self.mix(members)[1]:
                best = (float(gains[j]), list(members))
            link_max = np.maximum(link_max, rho[j])
            link_sum = link_sum + rho[j]
            link_same = link_same + (self.skull == self.skull[j])
        return best

    def mix(self, partners: list[int]) -> tuple[int, int]:
        content = tag = 0
        for j in partners:
            content ^= self.content[j]
            tag ^= self.tags[j]
        return content, tag

    def recruit(self, cell: int, partners: list[int]) -> None:
        self.overwrite(cell, *self.mix(partners))
        self.join([cell, *partners])
        self.messages += self.crossing(cell, partners)

    def crossing(self, cell: int, partners: list[int]) -> int:
        return int(np.sum(self.skull[partners] != self.skull[cell]))

    # --- one generation --------------------------------------------------------

    def lose(self, lost: np.ndarray) -> None:
        self.fate.observe(lost)
        self.odds.clear()
        gone = set(lost.tolist())
        for cell in gone:
            self.overwrite(cell, 0, 0)
        for circle in self.circles:
            if not gone.isdisjoint(circle):
                self.cover[circle] -= 1
                circle[:] = [-(c + 1) if c in gone else c for c in circle]

    def repair(self) -> None:
        """Every blank cell restores a broken circle or starts a new one."""
        blanks = [c for c in range(self.size) if not self.tags[c]]
        for cell in self.rng.permutation(blanks).tolist():
            self.fill(cell)
        self.circles = [c for c in self.circles if min(c) >= 0]

    def broken(self) -> list[tuple[int, list[int]]]:
        """Circles that miss exactly one member: (the missing one, the survivors)."""
        found = []
        for circle in self.circles:
            missing = [c for c in circle if c < 0]
            if len(missing) == 1:
                found.append((missing[0], [c for c in circle if c >= 0]))
        return found

    def rescued(self, partners: list[int]) -> float:
        """Value of the plain table that mending would bring back, if it is gone."""
        tag = self.mix(partners)[1]
        if tag.bit_count() != 1:
            return 0.0
        item = tag.bit_length() - 1
        return 0.0 if item in self.bare else float(self.value[item])

    def fill(self, cell: int) -> None:
        risk = self.at_risk()
        best, partners = self.grow(cell, risk)
        ghost, free = 0, self.allowed(cell)
        for missing, survivors in self.broken():
            if not free[survivors].all():
                continue
            saved = self.rescued(survivors)
            gain = self.judge(cell, survivors, saved, saved + risk[survivors].sum())
            if gain > best:
                best, partners, ghost = gain, survivors, missing
        if ghost:
            self.mend(cell, partners, ghost)
        elif partners:
            self.recruit(cell, partners)

    def mend(self, cell: int, survivors: list[int], ghost: int) -> None:
        self.overwrite(cell, *self.mix(survivors))
        self.messages += self.crossing(cell, survivors)
        for circle in self.circles:
            if ghost in circle:
                circle[circle.index(ghost)] = cell
                if min(circle) >= 0:
                    self.cover[circle] += 1

    def dream(self) -> None:
        """A few redundant cells may leave their circle for a better one."""
        idle = (self.cover == 1) | ((self.cover == 0) & (self.bare < 0) & (self.load == 0))
        for cell in self.rng.permutation(np.flatnonzero(idle))[:SLEEPERS].tolist():
            if self.cover[cell] > 1 or not self.tags[cell]:
                continue
            circle = next((c for c in self.circles if cell in c), None)
            stay = 0.0
            if circle:
                self.leave(circle)
                risk = self.at_risk()
                partners = [c for c in circle if c != cell]
                held = self.policy.hold * risk[cell]
                stay = self.judge(cell, partners, held, risk[circle].sum(), now=0.0)
            else:
                risk = self.at_risk()
            gain, partners = self.grow(cell, risk)
            if partners and gain > stay:
                self.recruit(cell, partners)
            elif circle:
                self.join(circle)

    def decode(self) -> None:
        """Find every table the village can still state, alone or by council."""
        self.decoded = solve((tag, 1 << c) for c, tag in enumerate(self.tags) if tag)
        self.load[:] = 0.0
        for item, cells in self.decoded.items():
            if cells.bit_count() > 1:
                self.load[list(bits(cells))] += self.value[item]

    def consult(self, item: int) -> tuple[int | None, int]:
        """The table and the number of heads that had to speak, or (None, 0)."""
        cells = self.decoded.get(item, 0)
        if not cells or (cells.bit_count() > 1 and not self.policy.council):
            return None, 0
        if cells.bit_count() > 1:
            for circle in self.circles:  # a circle XORs to zero, so it may be added freely
                other = cells ^ sum(1 << c for c in circle)
                if other.bit_count() < cells.bit_count():
                    cells = other
        members = list(bits(cells))
        return self.mix(members)[0], len(set(self.skull[members].tolist()))

    def learn(self, table: int, item: int) -> None:
        """Write a rediscovered table over the least useful cell."""
        blank = np.array([tag == 0 for tag in self.tags])
        mixed = self.bare < 0
        rank = np.where(self.copies() > 1, 3.0, 4.0) + np.minimum(self.worth(), 99.0) / 100
        rank[mixed & (self.load == 0)] = 2.0
        rank[mixed & (self.load == 0) & (self.cover == 0)] = 1.0
        rank[blank] = 0.0
        cell = int((rank + 1e-6 * self.rng.random(self.size)).argmin())
        for circle in [c for c in self.circles if cell in c]:
            self.leave(circle)
        self.overwrite(cell, table, 1 << item)

    def act(self, t: int) -> float:
        energy = 0.0
        for b, item in enumerate(self.world.strikes[t].tolist()):
            table, speakers = self.consult(item)
            self.messages += speakers
            energy += self.world.forage(t, b, table)
            if self.policy.sees_value:
                self.value[item] = self.world.stakes[item]
            if table is None and self.world.luck[t, b] < self.world.regime.rediscover:
                self.learn(self.world.tables[item], item)
                self.decode()
        return energy / len(self.world.strikes[t])

    def step(self, t: int) -> None:
        self.messages = 0
        self.lose(self.world.losses[t])
        self.repair()
        self.decode()
        if self.policy.sleep:
            self.dream()
            self.decode()
        recall = len(self.decoded) / len(self.value)
        energy = self.act(t)
        self.log.append(
            {
                "energy": energy,
                "messages": self.messages,
                "net": energy - self.talk * self.messages,
                "recall": recall,
            }
        )

    # --- measurement -----------------------------------------------------------

    def headless_share(self) -> float:
        """Share of all tables that the village can state but no single head can."""
        in_heads: set[int] = set()
        cells = self.world.regime.cells
        for first in range(0, self.size, cells):
            in_heads |= set(solve((self.tags[c], 1) for c in range(first, first + cells)))
        return len(self.known - in_heads) / len(self.value)

    def mixing(self, t: int) -> tuple[int, float]:
        """Circles holding a pair of fate-mates, and how many chance would give."""
        heads, mate = self.world.regime.heads, self.world.partner[t]
        mixed, chance = 0, 0.0
        for circle in self.circles:
            present = set(self.skull[circle].tolist())
            n = len(present)
            mixed += any(int(mate[h]) in present for h in present)
            chance += 1 - comb(heads // 2, n) * 2**n / comb(heads, n)
        return mixed, chance

    def run(self) -> dict[str, float]:
        """Live through the world. Averages cover the second half of history."""
        regime = self.world.regime
        headless, sizes, mixed, chance = [], [], 0, 0.0
        for t in range(regime.gens):
            self.step(t)
            if regime.pairs and t >= regime.redraw and t % regime.redraw in SETTLED:
                found, expected = self.mixing(t)
                mixed, chance = mixed + found, chance + expected
            if t >= regime.gens // 2 and t % 10 == 0:
                headless.append(self.headless_share())
                sizes.append(np.mean([len(c) for c in self.circles]) if self.circles else 0.0)
        half = self.log[regime.gens // 2 :]
        metrics = {k: float(np.mean([row[k] for row in half])) for k in half[0]}
        metrics["headless"] = float(np.mean(headless))
        metrics["circle_size"] = float(np.mean(sizes))
        if chance:
            metrics["mate_mixing"] = mixed / chance
        return metrics
