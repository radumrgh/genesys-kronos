"""Run an arm in a valley, measure it, save it half way and go on later."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.stats import t as student_t

from kronos_world import checkpoint
from kronos_world.eyes import visible_part
from kronos_world.minds import Arm, Mind
from kronos_world.physics import Config
from kronos_world.recipes import count_steps
from kronos_world.reference import REFERENCES, best_at_pit
from kronos_world.rivals import HERMITS, RIVALS
from kronos_world.valley import ATE, WATCH, Valley

TICKS = 10_000
WARMUP = 4_000  # ticks before the score starts to count
ARMS: Mapping[str, Arm] = {**REFERENCES, **RIVALS, HERMITS.name: HERMITS}

AGE_BAND = 200
AGE_BANDS = 7
OPENING_AFTER = 2_000  # only pits opened later count for the opening score
OPENING_POTS = 100
LATER_POTS = slice(1_000, 1_200)


class ResumeError(RuntimeError):
    """A saved run cannot be continued here."""


def find_arm(arm: str | Arm) -> Arm:
    if isinstance(arm, Arm):
        return arm
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; known: {', '.join(ARMS)}")
    return ARMS[arm]


@dataclass
class Record:
    """What is measured while a run goes on. It draws no random numbers."""

    warmup: int
    cannot_watch: np.ndarray
    food: list[float] = field(default_factory=list)  # per tick, whole village
    population: list[int] = field(default_factory=list)
    wasted: float = 0.0  # from here on: after the warm-up only
    starved: int = 0
    died: int = 0
    watched: int = 0
    pits_before: int | None = None  # pits opened by OPENING_AFTER; None = not there yet
    # Pit -> food per tick of work of its first pots.
    pit_rates: dict[int, list[float]] = field(default_factory=dict)
    # Food and person-ticks by age; first those who can watch, then those who cannot.
    age_food: np.ndarray = field(default_factory=lambda: np.zeros((2, AGE_BANDS)))
    age_ticks: np.ndarray = field(default_factory=lambda: np.zeros((2, AGE_BANDS)))

    def add(self, valley: Valley, age: np.ndarray, kind: np.ndarray, news: Iterable) -> None:
        self.food.append(float(valley.made.sum()))
        self.population.append(int(valley.alive.sum()))
        if valley.tick == OPENING_AFTER + 1:
            self.pits_before = valley.pits_opened
        self._add_pots(valley, news)
        if valley.tick <= self.warmup:
            return
        self.wasted += float(valley.wasted.sum())
        self.starved += len(valley.starved)
        self.died += len(valley.died)
        self.watched += int((kind == WATCH).sum())
        band = np.minimum(age // AGE_BAND, AGE_BANDS - 1)
        for group, member in enumerate((~self.cannot_watch, self.cannot_watch)):
            there = valley.alive & member
            self.age_food[group] += np.bincount(band[there], valley.made[there], AGE_BANDS)
            self.age_ticks[group] += np.bincount(band[there], minlength=AGE_BANDS)

    def _add_pots(self, valley: Valley, news: Iterable) -> None:
        ticks = valley.config.gather_ticks + 1
        for item in news:
            if item.how == ATE:
                rates = self.pit_rates.setdefault(int(item.pit), [])
                if len(rates) < LATER_POTS.stop:
                    rates.append(item.food / (ticks + count_steps(item.recipe)))

    def new_pits(self, valley: Valley) -> int:
        """How many pits the opening score could have counted."""
        return 0 if self.pits_before is None else valley.pits_opened - self.pits_before

    def opening(self, valley: Valley) -> tuple[float, float, int]:
        """Food at new pits as a share of the oracle's: first pots, later pots, pits.

        New pits that have not given enough pots yet are left out. NaN when none has.
        """
        first = self._shares(valley, slice(OPENING_POTS), LATER_POTS.stop)
        later = self._shares(valley, LATER_POTS, LATER_POTS.stop)
        return _mean(first), _mean(later), len(first)

    def opening_any(self, valley: Valley) -> tuple[float, int]:
        """The first pots again, at every new pit that gave as many as that. People come
        back to pits where they cook well, so ``opening`` can flatter a village.
        """
        first = self._shares(valley, slice(OPENING_POTS), OPENING_POTS)
        return _mean(first), len(first)

    def _shares(self, valley: Valley, pots: slice, least: int) -> list[float]:
        """For each new pit with at least ``least`` pots: these pots against the oracle's."""
        return [
            np.mean(rates[pots]) / best_at_pit(valley.seed, valley.config, pit)[1]
            for pit, rates in self.pit_rates.items()
            if self.pits_before is not None and pit >= self.pits_before and len(rates) >= least
        ]


class Run:
    """One village on its way. ``advance`` it, ``save`` it, read its ``result``."""

    def __init__(
        self,
        arm: str | Arm,
        seed: int,
        *,
        warmup: int = WARMUP,
        config: Config | None = None,
    ) -> None:
        self.arm = find_arm(arm)
        self.seed = seed
        self.valley = Valley(seed, config)
        self.mind: Mind = self.arm.build(self.valley, seed)
        nobody = np.zeros(self.valley.config.people, bool)
        self.record = Record(warmup, getattr(self.mind, "hermits", nobody))
        self.cpu_seconds = 0.0

    def advance(self, ticks: int) -> Run:
        started = time.process_time()
        valley, mind = self.valley, self.mind
        for _ in range(ticks):
            kind, argument, notes = mind.act()
            age = valley.age.copy()
            news, born = valley.step(kind, argument, notes)
            self.record.add(valley, age, kind, news)  # before a mind can change the news
            mind.after(news, born, valley.died)
        self.cpu_seconds += time.process_time() - started
        return self

    def result(self) -> dict[str, float | str | int]:
        """Everything a report needs. Shares and means are over the scored ticks."""
        valley, record, estate = self.valley, self.record, self.valley.estate
        people = valley.config.people
        scored = np.array(record.food[record.warmup :])
        if not len(scored):
            raise ValueError("the run has not passed its warm-up")
        opening, later, pits = record.opening(valley)
        opening_any, any_pits = record.opening_any(valley)
        return {
            "arm": self.arm.name,
            "seed": self.seed,
            "ticks": valley.tick,
            "warmup": record.warmup,
            "breaks_physics": self.arm.breaks_physics,
            "food": float(scored.mean() / people),
            "early_food": _mean(record.food[: record.warmup]) / people,
            "waste": record.wasted / max(float(scored.sum()), 1e-12),
            "hunger_deaths": record.starved / max(record.died, 1),
            "population": float(np.mean(record.population[record.warmup :])),
            "children": valley.births,
            "migrants": valley.migrants,
            "deaths": valley.deaths,
            "pots": valley.pots,
            "pits": valley.pits_opened,
            "opening": opening,
            "opening_later": later,
            "opening_pits": pits,
            "opening_any": opening_any,
            "opening_any_pits": any_pits,
            "new_pits": record.new_pits(valley),
            "age_food": record.age_food.tolist(),
            "age_ticks": record.age_ticks.tolist(),
            "gift_numbers": estate.numbers_given,
            "testament_numbers": estate.numbers_left,
            "testament_numbers_shown": estate.numbers_shown,
            "cpu_seconds": self.cpu_seconds,
            "fingerprint": self.fingerprint(),
        }

    def fingerprint(self) -> str:
        """Hash of the whole valley, hidden parts included, and of its history."""
        digest = hashlib.blake2b(digest_size=8)
        for name, value in sorted(vars(self.valley).items()):
            if isinstance(value, np.ndarray):
                digest.update(name.encode() + str(value.dtype).encode() + value.tobytes())
            elif isinstance(value, int):
                digest.update(f"{name}={value}".encode())
        for random in (self.valley.random, self.mind.random):
            digest.update(repr(random.bit_generator.state).encode())
        for testament in self.valley.estate.testaments:
            digest.update(f"{testament.author},{testament.tick}".encode())
            digest.update(testament.numbers.tobytes())
        digest.update(np.array(self.record.food).tobytes())
        return digest.hexdigest()

    def _outside(self) -> dict[str, object]:
        """What the mind holds of the valley, by name."""
        return _links(self.valley, self.mind.seen._seen)

    def save(self, path: str | Path) -> None:
        """Write the run to a file. A crash while writing leaves an older file intact."""
        header = {
            "code": checkpoint.code_version(self.arm.mind, self.arm.settings),
            "arm": self.arm.name,
            "settings": checkpoint.settings_key(self.arm.settings),
            "settings_shown": repr(self.arm.settings),
            "seed": self.seed,
            "cpu_seconds": self.cpu_seconds,
        }
        parts = {
            "header": checkpoint.dump(header),
            "valley": checkpoint.dump(self.valley),
            "mind": checkpoint.dump(self.mind, self._outside()),
            "record": checkpoint.dump(self.record),
        }
        path = Path(path)
        unfinished = path.with_name(path.name + ".part")
        unfinished.write_bytes(checkpoint.dump(parts))
        os.replace(unfinished, path)

    @classmethod
    def resume(cls, path: str | Path, arm: Arm | None = None) -> Run:
        """Go on with a saved run. An arm that is not in ``ARMS`` has to be given."""
        parts = checkpoint.load(Path(path).read_bytes())
        header = checkpoint.load(parts["header"])
        arm = arm or ARMS.get(header["arm"])
        if arm is None:
            raise ResumeError(f"give the arm {header['arm']!r} to resume it")
        key = checkpoint.settings_key(arm.settings)
        if (arm.name, key) != (header["arm"], header["settings"]):
            raise ResumeError(f"this is a run of {header['arm']!r} {header['settings_shown']}")
        if checkpoint.code_version(arm.mind, arm.settings) != header["code"]:
            raise ResumeError("the code has changed since this run was saved")
        run = cls.__new__(cls)
        run.arm = arm
        run.seed = header["seed"]
        run.cpu_seconds = header["cpu_seconds"]
        run.valley = checkpoint.load(parts["valley"])
        outside = _links(run.valley, None)
        run.mind = checkpoint.load(parts["mind"], outside, extra=[arm.mind])
        run.record = checkpoint.load(parts["record"])
        return run


def _links(valley: Valley, seen: Mapping[str, object] | None) -> dict[str, object]:
    return {
        "valley": valley,
        "estate": valley.estate,
        "seen": visible_part(valley) if seen is None else seen,
    }


def as_json(result: Mapping[str, object], **layout: object) -> str:
    """NaN is not JSON; what was not measured is written as null."""
    unknown = {key: None for key, value in result.items() if value != value}
    return json.dumps({**result, **unknown}, allow_nan=False, **layout)


def from_json(line: str) -> dict[str, object]:
    result = json.loads(line)
    return {key: math.nan if value is None else value for key, value in result.items()}


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else math.nan


def run(
    arm: str | Arm,
    seed: int,
    *,
    ticks: int = TICKS,
    warmup: int = WARMUP,
    config: Config | None = None,
) -> dict[str, float | str | int]:
    """A whole run of one arm in one valley; see ``Run.result`` for what it returns."""
    if not 0 <= warmup < ticks:
        raise ValueError("the warm-up must be shorter than the run")
    return Run(arm, seed, warmup=warmup, config=config).advance(ticks).result()


@lru_cache(maxsize=1024)
def scale_ends(
    seed: int, ticks: int = TICKS, warmup: int = WARMUP, config: Config | None = None
) -> tuple[float, float]:
    """Food of the random cook and of the oracle: 0 and 1 of the scale in this valley."""
    low, high = (
        run(arm, seed, ticks=ticks, warmup=warmup, config=config)["food"]
        for arm in ("random", "oracle")
    )
    return low, high


def score(food: float, ends: tuple[float, float]) -> float:
    low, high = ends
    return (food - low) / (high - low)


class Interval(NamedTuple):
    mean: float
    low: float
    high: float
    count: int

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.low:.3f}, {self.high:.3f}]"


def interval(values: Iterable[float]) -> Interval:
    """Mean and 95% t interval."""
    values = np.asarray(list(values), float)
    if len(values) < 2:
        return Interval(_mean(values), -math.inf, math.inf, len(values))
    half = student_t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / len(values) ** 0.5
    return Interval(values.mean(), values.mean() - half, values.mean() + half, len(values))
