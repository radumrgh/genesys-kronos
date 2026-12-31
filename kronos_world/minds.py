"""The contract between the valley and the minds that live in it.

``PersonalMind`` is the way to write a new mind: one object per person. ``Mind`` steers
the whole village from one object; the rivals ported from the prototype need it, because
all their people share one random stream. Only such a mind can share memory between
people, and it must then say so in ``breaks_physics``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from kronos_world.eyes import Eyes, visible_part
from kronos_world.physics import MAX_STEPS
from kronos_world.valley import (
    FINISH,
    GATHER,
    READ,
    REST,
    WATCH,
    WORK,
    WRITE,
    Born,
    Estate,
    Inscription,
    News,
    Testament,
    Valley,
)
from village_sim.rng import stable_seed

NO_NUMBERS = np.zeros(0)
NO_NUMBERS.flags.writeable = False


class Action(NamedTuple):
    kind: int
    argument: int = 0
    note: Inscription | None = None


Plan = list[Action]


def rest(ticks: int = 1) -> Plan:
    return [Action(REST)] * ticks


def cook(place: int, recipe: Sequence[int]) -> Plan:
    """Dig at the pit in this place, treat the root, eat."""
    steps = [Action(WORK, int(code)) for code in recipe if code >= 0]
    if len(steps) > MAX_STEPS:
        raise ValueError(f"a recipe of {len(steps)} steps, but a root takes at most {MAX_STEPS}")
    return [Action(GATHER, int(place)), *steps, Action(FINISH)]


def watch(person: int) -> Plan:
    return [Action(WATCH, int(person))]


def read(tablet: int) -> Plan:
    return [Action(READ, int(tablet))]


def write(inscription: Inscription) -> Plan:
    return [Action(WRITE, 0, inscription)]


def _apply_settings(mind: object, settings: Mapping[str, object]) -> None:
    for name, value in settings.items():
        default = getattr(type(mind), name, None)
        if name.startswith("_") or not hasattr(type(mind), name) or callable(default):
            raise TypeError(f"{type(mind).__name__} has no setting {name!r}")
        if name in ("breaks_physics", "needs_valley"):
            raise TypeError(f"{name} belongs to the class, so that no arm can hide it")
        setattr(mind, name, deepcopy(value))  # or it would be a memory shared by all


def _village_stream(seed: int) -> np.random.Generator:
    """The stream of the prototype, which would carry the seed for everybody to read."""
    bits = np.random.PCG64(stable_seed("kronos_world", seed, "village"))
    bits.state = np.random.PCG64([seed, 9]).state
    return np.random.Generator(bits)


class Mind:
    """One object that decides for the whole village.

    ``eyes[i]`` is the view of person i and ``seen`` the same view for nobody in
    particular. Settings are class attributes that an arm may change. Chance comes from
    ``random``. Only a mind that breaks the physics also gets ``seed``: all hidden state
    can be computed from it.
    """

    breaks_physics = ""  # what this mind does that no village could; printed in reports
    needs_valley = False  # True gives ``self.valley``, hidden state included

    def __init__(self, valley: Valley, seed: int, **settings: object) -> None:
        if self.needs_valley and not self.breaks_physics:
            raise TypeError(f"{type(self).__name__} sees hidden state and must say so")
        _apply_settings(self, settings)
        if self.needs_valley:
            self.valley = valley
        if self.breaks_physics:
            self.seed = seed
        self.random = _village_stream(seed)
        public = visible_part(valley)
        self.seen = Eyes(public)
        self.people = valley.config.people
        self.eyes = [Eyes(public, person) for person in range(self.people)]
        self.plans: list[Plan] = [[] for _ in range(self.people)]
        self.setup()

    def setup(self) -> None: ...

    def decide(self, person: int) -> Plan:
        """What a free person does next, one action per tick that they are free."""
        raise NotImplementedError

    def learn(self, news: News) -> None: ...

    def newcomer(self, person: int, parent: int) -> None:
        """Somebody was born or arrived (parent -1) in the place of a dead person."""

    def act(self) -> tuple[np.ndarray, np.ndarray, dict[int, Inscription]]:
        kind = np.zeros(self.people, int)
        argument = np.zeros(self.people, int)
        notes = {}
        for person in np.flatnonzero(self.seen.alive & (self.seen.busy == 0)):
            if not self.plans[person]:
                self.plans[person] = list(self.decide(person))
                if not self.plans[person]:
                    raise ValueError("decide gave an empty plan; rest() lets a tick pass")
            action = self.plans[person].pop(0)
            kind[person], argument[person] = action.kind, action.argument
            if action.kind == WRITE:
                notes[person] = action.note
        return kind, argument, notes

    def after(self, news: Sequence[News], born: Sequence[Born], died: Sequence[int]) -> None:
        """Called once per tick with everything that happened."""
        for person, parent in born:
            self.plans[person] = []
            self.newcomer(person, parent)
        for item in news:
            self.learn(item)


class PersonalMind:
    """The mind of one person, made when that person arrives and gone when they die.

    It gets its own ``eyes``, its own random stream and only its own news. What passes
    between lives goes through the hooks below and nowhere else; it is plain numbers, so
    that its size can be counted, and more than the stated size is refused. The hooks cost
    nobody any time. That is an addition to the physics of the design, and an arm that
    uses them must say so in its claims.
    """

    breaks_physics = ""
    gift_size = 0  # the most numbers a parent may hand to a child at birth
    testament_size = 0  # the most numbers a dying person may leave
    testament_places = 40  # how many testaments the village keeps; the oldest gives way

    def __init__(self, eyes: Eyes, random: np.random.Generator, **settings: object) -> None:
        _apply_settings(self, settings)
        self.eyes = eyes
        self.random = random
        self.setup()

    def setup(self) -> None: ...

    def decide(self) -> Plan:
        """Called whenever this person is free and has carried out the last plan."""
        raise NotImplementedError

    def learn(self, news: News) -> None: ...

    def gift(self) -> Sequence[float]:
        """What a parent hands to a child when it is born."""
        return NO_NUMBERS

    def inherit(self, gift: np.ndarray, testaments: tuple[Testament, ...]) -> None:
        """Called once for everybody after the first fifty, before their first decision.

        ``gift`` is empty for a migrant. ``testaments`` are those that stand at the time.
        """

    def testament(self) -> Sequence[float]:
        """What this person leaves at death, after their last news."""
        return NO_NUMBERS


def _numbers(values: Sequence[float], limit: int, what: str) -> np.ndarray:
    numbers = np.array(values, dtype=float).ravel()
    if len(numbers) > limit:
        raise ValueError(f"a {what} of {len(numbers)} numbers, but only {limit} are stated")
    if not np.isfinite(numbers).all():
        raise ValueError(f"a {what} must hold finite numbers")
    # Backed by bytes, so that no reader can make it writable again.
    return np.frombuffer(numbers.tobytes()) if len(numbers) else NO_NUMBERS


class PersonalVillage(Mind):
    """Runs one ``PersonalMind`` per person and carries what passes between lives."""

    def __init__(
        self, valley: Valley, seed: int, person: type[PersonalMind], **settings: object
    ) -> None:
        self.person_class = person
        self._seed = seed
        self.settings = dict(settings)
        self.estate: Estate = valley.estate
        self.arrivals = 0  # everybody who ever lived here, in order
        super().__init__(valley, seed)

    def setup(self) -> None:
        self.number = [0] * self.people
        self.minds: list[PersonalMind] = [None] * self.people
        for person in range(self.people):
            self._arrive(person)
        self.estate.make_room(self.minds[0].testament_places)

    def _arrive(self, person: int) -> PersonalMind:
        number = self.arrivals
        self.arrivals += 1
        random = np.random.default_rng(stable_seed("kronos_world", self._seed, "person", number))
        self.number[person] = number
        self.minds[person] = self.person_class(self.eyes[person], random, **self.settings)
        return self.minds[person]

    def decide(self, person: int) -> Plan:
        return self.minds[person].decide()

    def learn(self, news: News) -> None:
        self.minds[news.person].learn(news)

    def after(self, news: Sequence[News], born: Sequence[Born], died: Sequence[int]) -> None:
        for item in news:
            self.learn(item)
        estate = self.estate
        for person in died:
            mind = self.minds[person]
            numbers = _numbers(mind.testament(), mind.testament_size, "testament")
            if len(numbers):
                estate.numbers_left += len(numbers)
                estate.testaments.append(
                    Testament(self.number[person], self.seen.tick, numbers)
                )
        for person, parent in born:
            gift = NO_NUMBERS
            if parent >= 0:
                giver = self.minds[parent]
                gift = _numbers(giver.gift(), giver.gift_size, "gift")
            shown = tuple(estate.testaments)
            estate.numbers_given += len(gift)
            estate.numbers_shown += sum(len(t.numbers) for t in shown)
            self.plans[person] = []
            self._arrive(person).inherit(gift, shown)


@dataclass(frozen=True)
class Arm:
    """A named way to run the village: a class and its settings."""

    name: str
    mind: type[Mind] | type[PersonalMind]
    settings: Mapping[str, object] = field(default_factory=dict)
    note: str = ""
    heavy: bool = False  # more than ten seconds for a full run

    def __post_init__(self) -> None:
        object.__setattr__(self, "settings", dict(self.settings))

    @property
    def breaks_physics(self) -> str:
        return self.mind.breaks_physics

    @property
    def legal(self) -> bool:
        return not self.breaks_physics

    def build(self, valley: Valley, seed: int) -> Mind:
        if issubclass(self.mind, PersonalMind):
            return PersonalVillage(valley, seed, self.mind, **self.settings)
        return self.mind(valley, seed, **self.settings)


def by_name(*arms: Arm) -> Mapping[str, Arm]:
    return MappingProxyType({arm.name: arm for arm in arms})


