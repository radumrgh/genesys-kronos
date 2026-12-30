"""The pressure: food needs long pipelines, brains are small, everybody dies.

A material is a state of four registers modulo six. It becomes food only after a
pipeline of about twelve state-dependent steps, too many for one brain, so the
village must cut pipelines into words, share the words out, and pass them on. Now
and then a season turns and one word must mean something else.

There are only 1,296 states, so every program is held as a lookup table.
"""

from __future__ import annotations

import hashlib
import itertools
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

V, R = 6, 4
STATES = V**R
_PLACE = V ** np.arange(R - 1, -1, -1)

Program = tuple[int, ...]


def encode(registers: np.ndarray) -> np.ndarray:
    return (np.asarray(registers) * _PLACE).sum(-1)


def decode(states: np.ndarray) -> np.ndarray:
    return np.asarray(states)[..., None] // _PLACE % V


def _set(index: int, value: Callable) -> Callable:
    def step(s: np.ndarray) -> np.ndarray:
        s = s.copy()
        s[:, index] = value(s) % V
        return s

    return step


def _sort(s: np.ndarray) -> np.ndarray:
    s = s.copy()
    s[:, 1:3] = np.sort(s[:, 1:3], axis=1)
    return s


_BASE: dict[str, Callable] = {
    "rotate": lambda s: s[:, [1, 2, 3, 0]],
    "swap": lambda s: s[:, [1, 0, 2, 3]],
    "add": _set(0, lambda s: s[:, 0] + s[:, 1]),
    "subtract": _set(2, lambda s: s[:, 2] - s[:, 0]),
    "increment": _set(0, lambda s: s[:, 0] + 1),
    "double": _set(1, lambda s: 2 * s[:, 1]),
    "maximum": _set(0, lambda s: np.maximum(s[:, 0], s[:, 1])),
    "minimum": _set(3, lambda s: np.minimum(s[:, 3], s[:, 2])),
    "sort": _sort,
    "copy_if": _set(0, lambda s: np.where(s[:, 3] > 2, s[:, 2], s[:, 0])),
    "negate": _set(3, lambda s: -s[:, 3]),
    "add_if": _set(1, lambda s: np.where(s[:, 0] > s[:, 2], s[:, 1] + 2, s[:, 1])),
}
# Bodies may also have these, so different bodies spell one behaviour differently.
_EXTRA: dict[str, Callable] = {
    "rotate_back": lambda s: s[:, [3, 0, 1, 2]],
    "decrement": _set(0, lambda s: s[:, 0] - 1),
    "rotate_twice": lambda s: s[:, [2, 3, 0, 1]],
    "increment_twice": _set(0, lambda s: s[:, 0] + 2),
    "swap_negate": lambda s: _BASE["negate"](_BASE["swap"](s)),
    "rotate_add": lambda s: _BASE["add"](_BASE["rotate"](s)),
    "swap_sort": lambda s: _BASE["sort"](_BASE["swap"](s)),
    "swap_maximum": lambda s: _BASE["maximum"](_BASE["swap"](s)),
}
INSTRUCTIONS = (*_BASE, *_EXTRA)
BASE = len(_BASE)
_EVERY = decode(np.arange(STATES))
TABLES = np.stack([encode(f(_EVERY)) for f in (*_BASE.values(), *_EXTRA.values())]).astype(
    np.int16
)
IDENTITY = np.arange(STATES, dtype=np.int16)


@lru_cache(maxsize=200_000)
def table(program: Program) -> np.ndarray:
    """What the program does to each of the 1,296 states."""
    out = IDENTITY
    for step in program:
        out = TABLES[step][out]
    out = out.copy()
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class Body:
    """What a newborn is made of: its instructions, or the lesions in its network."""

    kind: str  # symbolic or neural
    instructions: Program
    lesion: int


@dataclass(frozen=True)
class Settings:
    tasks: int = 16
    steps: int = 12
    motifs: int = 9
    longest_word: int = 3
    villagers: int = 20
    brain: int = 8  # instructions a symbolic brain can hold
    neural_words: int = 4  # words a neural brain can hold
    neural_share: float = 0.5
    instruction_share: float = 0.8
    death: float = 0.35
    generations: int = 80
    seasons: tuple[int, ...] = (20, 35, 50, 65)
    call_success: float = 0.98
    trials: int = 240  # deviant readings tried per generation


@dataclass(frozen=True)
class World:
    """Everything an arm does not choose, drawn before any arm acts."""

    settings: Settings
    seed: int
    tasks: tuple[Program, ...]
    words: tuple[Program, ...]
    spellings: tuple[tuple[int, ...], ...]  # each task as word numbers
    sites: tuple[tuple[tuple[int, int], ...], ...]  # (task, position) of every use
    seasons: tuple[int, ...]
    truth: tuple[tuple[Program, ...], ...]  # generation -> right program of each word
    deaths: np.ndarray  # generation x villager
    bodies: tuple[tuple[Body, ...], ...]  # generation x villager, used at a birth
    materials: np.ndarray  # generation x 64 states, on which harvests are scored


def _tasks(rng: random.Random, settings: Settings) -> list[Program]:
    motifs = [
        tuple(rng.randrange(BASE) for _ in range(rng.choice([2, 3, 3, 4, 5])))
        for _ in range(settings.motifs)
    ]
    tasks: list[Program] = []
    while len(tasks) < settings.tasks:
        task: Program = ()
        while len(task) < settings.steps:
            task += rng.choice(motifs)
        if task not in tasks:
            tasks.append(task)
    return tasks


def cut_into_words(
    tasks: list[Program], longest: int, rng: random.Random, restarts: int = 6, sweeps: int = 8
) -> list[list[Program]]:
    """Shortest description: total length of distinct words plus one per word and per call."""
    best: tuple[float, list] | None = None
    for _ in range(restarts):
        cuts: list[list[Program]] = [[] for _ in tasks]
        uses: dict[Program, int] = {}
        for sweep in range(sweeps):
            changed = False
            for j in rng.sample(range(len(tasks)), len(tasks)):
                task = tasks[j]
                for word in cuts[j]:
                    uses[word] -= 1
                    if not uses[word]:
                        del uses[word]
                cost, back = [0.0] + [float("inf")] * len(task), [0] * (len(task) + 1)
                for end in range(1, len(task) + 1):
                    for size in range(1, min(longest, end) + 1):
                        word = task[end - size : end]
                        c = cost[end - size] + 1 + (0 if word in uses else len(word) + 1)
                        if sweep == 0:
                            c += rng.random() * 0.3
                        if c < cost[end]:
                            cost[end], back[end] = c, size
                cut, end = [], len(task)
                while end:
                    cut.append(task[end - back[end] : end])
                    end -= back[end]
                cut.reverse()
                changed |= cut != cuts[j]
                cuts[j] = cut
                for word in cut:
                    uses[word] = uses.get(word, 0) + 1
            if sweep and not changed:
                break
        total = sum(len(word) + 1 for word in uses) + sum(map(len, cuts))
        if best is None or total < best[0]:
            best = (total, cuts)
    return best[1]


def edit(program: Program, rng: random.Random) -> Program:
    """One instruction inserted, replaced or removed."""
    steps, draw, at = list(program), rng.random(), rng.randrange(len(program) + 1)
    if draw < 0.4 or not steps:
        steps.insert(at, rng.randrange(BASE))
    elif draw < 0.8 or len(steps) == 1:
        steps[at % len(steps)] = rng.randrange(BASE)
    else:
        steps.pop(at % len(steps))
    return tuple(steps)


def _turn(old: Program, rng: random.Random) -> Program:
    while True:
        new = edit(old, rng)
        if (table(old) == table(new)).mean() <= 0.5:
            return new


def make_world(seed: int, settings: Settings = Settings()) -> World:
    rng = random.Random(f"case_law {seed}")
    draws = np.random.default_rng([seed, 101])
    tasks = _tasks(rng, settings)
    cuts = cut_into_words(tasks, settings.longest_word, rng)
    words = tuple(sorted({word for cut in cuts for word in cut}))
    number = {word: i for i, word in enumerate(words)}
    spellings = tuple(tuple(number[word] for word in cut) for cut in cuts)
    sites = tuple(
        tuple((j, k) for j, s in enumerate(spellings) for k, x in enumerate(s) if x == i)
        for i in range(len(words))
    )
    turns = random.Random(f"case_law seasons {seed}")  # so a still world is otherwise the same
    truth, now = [], list(words)
    for generation in range(settings.generations):
        if generation in settings.seasons:
            turned = turns.randrange(len(words))
            now[turned] = _turn(now[turned], turns)
        truth.append(tuple(now))
    neural = round(settings.neural_share * settings.villagers)
    bodies = []
    for _ in range(settings.generations + 1):  # the last row is the founders' bodies
        row = []
        for villager in range(settings.villagers):
            own = tuple(
                i for i in range(len(INSTRUCTIONS)) if rng.random() < settings.instruction_share
            )
            kind = "neural" if villager < neural else "symbolic"
            row.append(Body(kind, own or (0,), rng.randrange(2**31)))
        bodies.append(tuple(row))
    return World(
        settings=settings,
        seed=seed,
        tasks=tuple(tasks),
        words=words,
        spellings=spellings,
        sites=sites,
        seasons=settings.seasons,
        truth=tuple(truth),
        deaths=draws.random((settings.generations, settings.villagers)) < settings.death,
        bodies=tuple(bodies),
        materials=draws.integers(0, STATES, (settings.generations, 64)),
    )


def goal(world: World, generation: int, task: int, materials: np.ndarray) -> np.ndarray:
    out = materials
    for word in world.spellings[task]:
        out = table(world.truth[generation][word])[out]
    return out


def reactive_score(world: World) -> float:
    """Eat the material raw, or after the one fixed action that suits it best."""
    scores = []
    for generation in range(world.settings.generations // 2, world.settings.generations):
        x = world.materials[generation]
        for task in range(len(world.tasks)):
            food = goal(world, generation, task, x)
            actions: Iterable[np.ndarray] = itertools.chain([x], (t[x] for t in TABLES))
            scores.append(max(float((a == food).mean()) for a in actions))
    return float(np.mean(scores))


def fingerprint(world: World) -> str:
    digest = hashlib.sha256()
    for part in (world.tasks, world.words, world.spellings, world.truth, world.bodies):
        digest.update(repr(part).encode())
    digest.update(world.deaths.tobytes())
    digest.update(world.materials.tobytes())
    return digest.hexdigest()
