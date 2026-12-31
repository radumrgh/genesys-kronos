"""The Craft valley with room to grow and ground that tires. Physics and people are the prototype's.

With 50 places and land=0 it gives the prototype's food to the last digit (test_valley.py)."""
from dataclasses import dataclass

import numpy as np

from frozen import world
from world import DIM, FINISH, GATHER, L, NA, READ, WATCH, WORK, WRITE  # noqa: F401

D = world.D


@dataclass
class Land(world.Cfg):
    """`N` is the number of places. The village starts with `founders` people."""

    fixed_pits: bool = True
    founders: int = 50
    land: float = 0.0  # digs per tick at which a root is half its full size; 0 = off
    whole_roots: bool = False  # a pit loses one root per dig, however small; otherwise it loses the root's size
    recover: float = 100.0  # ticks in which tired ground makes good most of its loss
    feeds: float = 0.0  # digs per tick the valley bears at full size, a sixth at each pit; 0 = off, excludes `land`


class Valley(world.Craft):
    def __init__(self, seed, config):
        super().__init__(seed, config)
        places = config.N
        self.alive[config.founders:] = False
        self.ground = np.ones(config.S)  # share recovered, per pit; all equal unless `feeds` is set
        self.root_size = np.ones(places)
        self.migrants = 0
        self.wasted = 0.0
        self.starved = np.zeros(places, bool)  # who died this tick, and of what
        self.aged_out = np.zeros(places, bool)
        self.cooks = np.zeros(0, int)  # who ate this tick, and how good their recipe was, luck and size aside
        self.cooks_rate = np.zeros(0)

    @property
    def size(self):
        """How big a root is at each open pit. Anyone can see it."""
        return self.ground

    def step(self, kind, arg, note=None):
        config, rng = self.c, self.r
        self.t += 1
        free = self.alive & (self.busy == 0)
        self.busy = np.maximum(self.busy - 1, 0)
        news = []
        self.made[:] = 0
        self._dig(np.flatnonzero(free & (kind == GATHER)), arg)
        workers = np.flatnonzero(free & (kind == WORK) & (self.hold >= 0) & (self.nw < L))
        if len(workers):
            self.x[workers] = self.ph.apply(self.x[workers], arg[workers])
            self.rec[workers, self.nw[workers]] = arg[workers]
            self.nw[workers] += 1
        news += self._eat(np.flatnonzero(free & (kind == FINISH) & (self.hold >= 0)))
        for i in np.flatnonzero(free & (kind == WATCH)):
            j = arg[i]
            if j != i and self.alive[j] and self.last_src[j] >= 0:
                recipe = self.last_rec[j].copy()
                slips = (recipe >= 0) & (rng.random(L) < config.slip)
                strength = np.clip(recipe % D + rng.choice([-1, 1], L), 0, D - 1)
                recipe = np.where(slips, recipe // D * D + strength, recipe)
                seen = self.last_y[j] * np.exp(config.pot_noise * rng.normal())
                news.append((i, "saw", j, self.last_look[j].copy(), self.last_src[j], recipe, seen))
        news += self._tablets(free, kind, arg, note)
        self._live_and_die()
        born = self._newcomers()
        for pit in np.flatnonzero((self.stock <= 0) | (self.t >= self.flood_at)):
            self._open(pit)
            if config.feeds:
                self.ground[pit] = 1.0
        return news, born

    def _dig(self, diggers, arg):
        config = self.c
        if config.feeds:
            self.ground = np.minimum(self.ground + 1 / config.recover, 1.0)
        else:
            self.ground += (1 - self.ground) / config.recover
        if not len(diggers):
            return
        pits = arg[diggers]
        self.hold[diggers] = self.pit_id[pits]
        self.last_look[diggers] = self.look[pits]
        self.x[diggers] = self.pit_x[pits] + config.batch * self.r.normal(size=(len(diggers), DIM))
        self.rec[diggers] = -1
        self.nw[diggers] = 0
        self.busy[diggers] = config.t_gather - 1
        if config.feeds:
            # One root takes this share of the ground. People who dig in the same tick dig one after the other and
            # share alike, so a crowd cannot take more than is there.
            share = config.S / (config.feeds * config.recover)
            digs = np.bincount(pits, minlength=config.S)
            left = self.ground * (1 - share) ** digs
            size = (self.ground - left) / (share * np.maximum(digs, 1))
            self.ground = left
        else:
            size = self.ground.copy()
        self.root_size[diggers] = size[pits]
        np.subtract.at(self.stock, pits, 1 if config.whole_roots else size[pits])
        if config.land:
            self.ground /= 1 + len(diggers) / (config.land * config.recover)

    def _eat(self, eaters):
        self.cooks = eaters
        if not len(eaters):
            return []
        config = self.c
        expected = self.ph.food(self.x[eaters])
        self.cooks_rate = expected / (config.t_gather + 1 + self.nw[eaters])
        per_full_root = expected * np.exp(config.luck * self.r.normal(size=len(eaters)) - config.luck**2 / 2)
        food = per_full_root * self.root_size[eaters]
        self.made[eaters] = food
        self.pots += len(eaters)
        self.wasted += np.maximum(self.e[eaters] + food - config.emax, 0).sum()
        self.e[eaters] = np.minimum(self.e[eaters] + food, config.emax)
        self.last_src[eaters] = self.hold[eaters]
        self.last_rec[eaters] = self.rec[eaters]
        self.last_y[eaters] = per_full_root
        self.hold[eaters] = -1
        return [
            (i, "ate", i, self.last_look[i].copy(), self.last_src[i], self.last_rec[i].copy(), self.last_y[i])
            for i in eaters
        ]

    def _tablets(self, free, kind, arg, note):
        config, rng, stands = self.c, self.r, self.tab
        stands["lost"] |= stands["on"][:, None] & (rng.random(stands["lost"].shape) < config.wear)
        stands["on"] &= ~stands["lost"].all(1)
        for i in np.flatnonzero(free & (kind == WRITE)):
            self.busy[i] = config.t_write - 1
            empty = np.flatnonzero(~stands["on"])
            worst = stands["lost"].sum(1) + 0.5 * rng.random(config.tablets) if not len(empty) else None
            q = empty[0] if len(empty) else np.argmax(worst)
            stands["look"][q], stands["pit"][q], stands["rec"][q], stands["y"][q] = note[i]
            stands["lost"][q] = False
            stands["on"][q] = True
        news = []
        for i in np.flatnonzero(free & (kind == READ)):
            q = arg[i]
            if stands["on"][q]:
                recipe = np.where(stands["lost"][q], -2, stands["rec"][q])  # -2: worn away
                news.append((i, "read", q, stands["look"][q].copy(), stands["pit"][q], recipe, stands["y"][q]))
        return news

    def _live_and_die(self):
        self.age[self.alive] += 1
        self.e[self.alive] -= self.c.burn
        self.starved = self.alive & (self.e <= 0)
        self.aged_out = self.alive & (self.age > self.span) & ~self.starved
        dead = self.starved | self.aged_out
        self.deaths += dead.sum()
        self.alive &= ~dead
        self.just_died = dead

    def _newcomers(self):
        config, rng, born = self.c, self.r, []
        empty = np.flatnonzero(~self.alive & ~self.just_died)
        missing = max(config.founders - int(self.alive.sum()), 0)
        # Migrants come as if there were only `founders` places, spread over all that are empty.
        chance = config.arrive * missing / max(config.N - int(self.alive.sum()), 1)
        rich = np.flatnonzero(self.alive & (self.e > config.e_birth))
        for q in empty:
            parent = -1
            if len(rich):
                parent = rng.choice(rich)
                self.e[parent] -= config.e0
                self.births += 1
                rich = rich[(rich != parent) | (self.e[rich] > config.e_birth)]
            elif not missing:
                break
            elif rng.random() >= chance:
                continue
            else:
                self.migrants += 1
            self.alive[q] = True
            self.e[q] = config.e0
            self.age[q] = 0
            self.span[q] = rng.integers(*config.life)
            self.busy[q] = 0
            self.hold[q] = -1
            self.last_src[q] = -1
            born.append((q, parent))
            self.g2.random(2)
        return born
