"""The valley: bodies, pits, pots at the doors and tablets, moved on by one ``step``.

``Valley.step`` is the only place that adds or removes people. The order of its random
draws is part of the specification (see ``physics.py``).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from kronos_world.physics import CODES, CONDITIONS, MAX_STEPS, NOTHING, STRENGTHS, Config, Physics

ACTIONS = range(7)
REST, GATHER, WORK, FINISH, WATCH, WRITE, READ = ACTIONS
WORN = -2  # a mark on a tablet that weather has wiped
ATE, SAW, HAS_READ = "ate", "saw", "read"


class News(NamedTuple):
    """What one person learned in this tick.

    From an own pot everything is exact. From a watched pot strengths may be misread
    and the food is misjudged. A tablet says what its writer chose to say.
    """

    person: int
    how: str  # ATE, SAW or HAS_READ
    source: int  # the person watched, or the tablet
    look: np.ndarray
    pit: int
    recipe: np.ndarray
    food: float


class Inscription(NamedTuple):
    """What a tablet can say: the format of one recipe, true or not."""

    look: np.ndarray
    pit: int
    recipe: np.ndarray
    food: float


class Born(NamedTuple):
    person: int
    parent: int  # -1 for a migrant


class Testament(NamedTuple):
    author: int  # how many people had come before the author
    tick: int
    numbers: np.ndarray


class Estate:
    """What passes between lives outside the physics of section 5, held by the village.

    Only the hooks of ``PersonalMind`` use it. It counts every number that passes, so
    that a run can say how much was handed on.
    """

    def __init__(self) -> None:
        self.testaments: deque[Testament] = deque(maxlen=0)
        self.numbers_left = 0  # by the dying
        self.numbers_given = 0  # by parents to children
        self.numbers_shown = 0  # testaments shown to newcomers

    def make_room(self, places: int) -> None:
        """The oldest testament gives way when all places are taken."""
        self.testaments = deque(self.testaments, maxlen=places)


class Valley:
    def __init__(self, seed: int, config: Config | None = None) -> None:
        self.seed = seed
        self.config = config = config or Config()
        self.physics = Physics(seed, config)
        self.random = random = np.random.default_rng([seed, 3])
        people, pits, tablets = config.people, config.open_pits, config.tablet_places
        self.clock = np.zeros(1, int)

        self.alive = np.ones(people, bool)
        self.energy = np.full(people, config.energy_at_birth)
        self.age = random.integers(0, 1000, people)
        self.lifespan = random.integers(config.shortest_life, config.longest_life, people)
        self.busy = np.zeros(people, int)

        self.hand_pit = np.full(people, -1)  # where the root in hand is from; -1 = no root
        self.hand_condition = np.zeros((people, CONDITIONS), "f4")
        self.hand_recipe = np.full((people, MAX_STEPS), NOTHING)
        self.hand_steps = np.zeros(people, int)
        self.hand_look = np.zeros((people, 2), "f4")

        # The pot that stands by each door. Its look is that of the last root dug: whoever
        # watches while the next root is being cooked sees the old pot with the new look.
        self.last_pit = np.full(people, -1)
        self.last_recipe = np.full((people, MAX_STEPS), NOTHING)
        self.last_food = np.zeros(people)

        self.pits_opened = 0
        self.pit_number = np.zeros(pits, int)
        self.pit_condition = np.zeros((pits, CONDITIONS), "f4")
        self.pit_look = np.zeros((pits, 2), "f4")
        self.pit_stock = np.zeros(pits)
        self.pit_flood_tick = np.zeros(pits, int)
        for place in range(pits):  # old and new pits side by side from the start
            part_left = self._open_pit(place)
            self.pit_stock[place] *= part_left

        self.tablet_stands = np.zeros(tablets, bool)
        self.tablet_look = np.zeros((tablets, 2), "f4")
        self.tablet_pit = np.full(tablets, -1)
        self.tablet_recipe = np.full((tablets, MAX_STEPS), NOTHING)
        self.tablet_food = np.zeros(tablets)
        self.tablet_worn = np.zeros((tablets, MAX_STEPS), bool)

        self.estate = Estate()

        # What happened in the last tick, and counts since the start.
        self.made = np.zeros(people)
        self.wasted = np.zeros(people)  # food that no body could hold
        self.died = np.zeros(0, int)
        self.starved = np.zeros(0, int)
        self.pots = 0
        self.births = 0
        self.migrants = 0
        self.deaths = 0

    @property
    def tick(self) -> int:
        return int(self.clock[0])

    def _open_pit(self, place: int) -> float:
        """Open the next pit; returns how much of one like it would be left if it were old.

        Its size and flood day come from a stream of its own, so the n-th pit is the same
        in every arm of a seed.
        """
        number = self.pits_opened
        self.pits_opened += 1
        self.pit_number[place] = number
        self.pit_condition[place], self.pit_look[place] = self.physics.pit(number)
        random = np.random.default_rng([self.seed, 7, number])
        self.pit_stock[place] = self.config.pit_stock * random.uniform(0.5, 1.5)
        self.pit_flood_tick[place] = self.tick + random.geometric(self.config.flood_chance)
        return random.random()

    def step(
        self,
        kind: np.ndarray,
        arg: np.ndarray,
        note: Mapping[int, Inscription] | None = None,
    ) -> tuple[list[News], list[Born]]:
        """Advance one tick. ``kind`` and ``arg`` hold one action per person.

        The argument is a pit's place for GATHER, a treatment-strength code for WORK, a
        person for WATCH and a tablet for READ; ``note`` holds what each writer writes.
        Orders to people who are dead or busy are ignored.
        """
        self.clock += 1
        free = self.alive & (self.busy == 0)
        self._check(free, kind, arg)
        np.maximum(self.busy - 1, 0, out=self.busy)
        self.made[:] = 0
        self.wasted[:] = 0
        self._gather(np.flatnonzero(free & (kind == GATHER)), arg)
        self._work(np.flatnonzero(free & (kind == WORK)), arg)
        news = self._eat(np.flatnonzero(free & (kind == FINISH)))
        news += self._watch(np.flatnonzero(free & (kind == WATCH)), arg)
        self._weather()
        self._write(np.flatnonzero(free & (kind == WRITE)), note)
        news += self._read(np.flatnonzero(free & (kind == READ)), arg)
        empty = self._live_and_die()
        born = self._fill(empty)
        for place in np.flatnonzero((self.pit_stock <= 0) | (self.tick >= self.pit_flood_tick)):
            self._open_pit(place)
        return news, born

    def _check(self, free: np.ndarray, kind: np.ndarray, arg: np.ndarray) -> None:
        if not ((kind >= ACTIONS.start) & (kind < ACTIONS.stop) | ~free).all():
            raise ValueError(f"an action is a number from 0 to {ACTIONS.stop - 1}")
        limits = (
            (GATHER, self.config.open_pits),
            (WORK, CODES),
            (WATCH, self.config.people),
            (READ, self.config.tablet_places),
        )
        for action, limit in limits:
            asked = arg[free & (kind == action)]
            if len(asked) and (asked.min() < 0 or asked.max() >= limit):
                raise ValueError(f"action {action} takes an argument from 0 to {limit - 1}")

    def _gather(self, who: np.ndarray, arg: np.ndarray) -> None:
        if not len(who):
            return
        place = arg[who]
        noise = self.random.normal(size=(len(who), CONDITIONS))
        self.hand_pit[who] = self.pit_number[place]
        self.hand_look[who] = self.pit_look[place]
        self.hand_condition[who] = self.pit_condition[place] + self.config.batch_noise * noise
        self.hand_recipe[who] = NOTHING
        self.hand_steps[who] = 0
        self.busy[who] = self.config.gather_ticks - 1
        np.subtract.at(self.pit_stock, place, 1)

    def _work(self, who: np.ndarray, arg: np.ndarray) -> None:
        who = who[(self.hand_pit[who] >= 0) & (self.hand_steps[who] < MAX_STEPS)]
        if not len(who):
            return
        self.hand_condition[who] = self.physics.treat(self.hand_condition[who], arg[who])
        self.hand_recipe[who, self.hand_steps[who]] = arg[who]
        self.hand_steps[who] += 1

    def _eat(self, who: np.ndarray) -> list[News]:
        who = who[self.hand_pit[who] >= 0]
        if not len(who):
            return []
        luck = self.config.luck
        food = self.physics.food(self.hand_condition[who]) * np.exp(
            luck * self.random.normal(size=len(who)) - luck**2 / 2
        )
        self.made[who] = food
        self.pots += len(who)
        full = self.energy[who] + food
        self.wasted[who] = np.maximum(full - self.config.energy_cap, 0)
        self.energy[who] = np.minimum(full, self.config.energy_cap)
        self.last_pit[who] = self.hand_pit[who]
        self.last_recipe[who] = self.hand_recipe[who]
        self.last_food[who] = food
        self.hand_pit[who] = -1
        return [self._pot(i, ATE, i, self.last_recipe[i].copy(), self.last_food[i]) for i in who]

    def _pot(self, person: int, how: str, cook: int, recipe: np.ndarray, food: float) -> News:
        look = self.hand_look[cook].copy()
        return News(person, how, cook, look, self.last_pit[cook], recipe, food)

    def _watch(self, who: np.ndarray, arg: np.ndarray) -> list[News]:
        news = []
        for person in who:
            cook = arg[person]
            if cook == person or not self.alive[cook] or self.last_pit[cook] < 0:
                continue
            true = self.last_recipe[cook].copy()
            misread = (true >= 0) & (self.random.random(MAX_STEPS) < self.config.misread_strength)
            shift = self.random.choice([-1, 1], MAX_STEPS)
            strength = np.clip(true % STRENGTHS + shift, 0, STRENGTHS - 1)
            seen = np.where(misread, true // STRENGTHS * STRENGTHS + strength, true)
            misjudged = np.exp(self.config.misjudged_food * self.random.normal())
            news.append(self._pot(person, SAW, cook, seen, self.last_food[cook] * misjudged))
        return news

    def _weather(self) -> None:
        wiped = self.random.random(self.tablet_worn.shape) < self.config.tablet_wear
        self.tablet_worn |= self.tablet_stands[:, None] & wiped
        self.tablet_stands &= ~self.tablet_worn.all(1)

    def _write(self, who: np.ndarray, note: Mapping[int, Inscription] | None) -> None:
        for person in who:
            look, pit, recipe, food = note[person]
            if len(recipe) != MAX_STEPS or not np.isin(recipe, range(NOTHING, CODES)).all():
                raise ValueError(f"a tablet holds {MAX_STEPS} steps of a recipe, not {recipe}")
            with np.errstate(over="ignore"):  # too large becomes infinite, and is refused
                look = np.array(look, self.tablet_look.dtype)
            if not (np.isfinite(look).all() and np.isfinite(food)):
                raise ValueError("a tablet holds only finite numbers")
            self.busy[person] = self.config.write_ticks - 1
            if not self.config.tablet_places:
                continue
            empty = np.flatnonzero(~self.tablet_stands)
            if len(empty):
                place = empty[0]
            else:  # over the most worn one
                chance = self.random.random(self.config.tablet_places)
                place = np.argmax(self.tablet_worn.sum(1) + 0.5 * chance)
            self.tablet_look[place] = look
            self.tablet_pit[place] = pit
            self.tablet_recipe[place] = recipe
            self.tablet_food[place] = food
            self.tablet_worn[place] = False
            self.tablet_stands[place] = True

    def _read(self, who: np.ndarray, arg: np.ndarray) -> list[News]:
        news = []
        for person in who:
            tablet = arg[person]
            if self.tablet_stands[tablet]:
                look = self.tablet_look[tablet].copy()
                left = np.where(self.tablet_worn[tablet], WORN, self.tablet_recipe[tablet])
                pit, food = self.tablet_pit[tablet], self.tablet_food[tablet]
                news.append(News(person, HAS_READ, tablet, look, pit, left, food))
        return news

    def _live_and_die(self) -> np.ndarray:
        """Returns the places that were already empty; one freed now stays so for a tick."""
        self.age[self.alive] += 1
        self.energy[self.alive] -= self.config.living_cost
        dead = self.alive & ((self.energy <= 0) | (self.age > self.lifespan))
        empty = np.flatnonzero(~self.alive)
        self.alive &= ~dead
        self.died = np.flatnonzero(dead)
        self.starved = np.flatnonzero(dead & (self.energy <= 0))
        self.deaths += len(self.died)
        return empty

    def _fill(self, empty: np.ndarray) -> list[Born]:
        config, born = self.config, []
        for place in empty:
            able = np.flatnonzero(self.alive & (self.energy > config.energy_for_child))
            parent = -1
            if len(able):
                parent = self.random.choice(able)
                self.energy[parent] -= config.energy_at_birth
                self.births += 1
            elif self.random.random() < config.migrant_chance:
                self.migrants += 1
            else:
                continue
            self.alive[place] = True
            self.energy[place] = config.energy_at_birth
            self.age[place] = 0
            self.lifespan[place] = self.random.integers(config.shortest_life, config.longest_life)
            self.busy[place] = 0
            self.hand_pit[place] = -1
            self.last_pit[place] = -1
            born.append(Born(int(place), int(parent)))
        return born
