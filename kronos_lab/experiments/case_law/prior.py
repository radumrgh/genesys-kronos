"""A neural brain that learns a word from a few cases, because it has dreamt before.

Each lineage of neural villagers has its own wiring: a random hidden layer that no
other lineage shares, so a readout learnt in one brain means nothing in another.
Before the village is founded a lineage dreams: it samples programs, not told which
ones the village uses, and trains one readout ("habit") per behaviour and register
by least squares. Reading a docket is then

1. attention over the habits, weighted by how well each one predicts the cases;
2. plasticity: the smallest change of the mixed readout that fits the cases.

A word in a neural brain is the resulting weight matrix. No instruction is ever
inferred, and nothing here can be run by a symbolic brain.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .world import BASE, STATES, R, V, decode, table

WIRINGS = 4
HIDDEN = 512
DREAMS = 6000  # programs a lineage samples before founding
LENGTHS = (1, 2, 3, 3, 3, 4)  # how long a dreamt program is, by equal chances
DECAY = 0.003  # ridge penalty
TRUST = 12.0  # how sharply attention follows the evidence
HELD_OUT = 10  # one behaviour in ten is never dreamt, to measure generalisation


def _onehot(digits: np.ndarray) -> np.ndarray:
    return np.eye(V, dtype=np.float32)[digits]


_DIGITS = decode(np.arange(STATES))
_TARGET = _onehot(_DIGITS).reshape(STATES, R * V)  # state -> one-hot registers
_PLACE = V ** np.arange(R - 1, -1, -1)


_HASH = np.random.default_rng(404).integers(1, 2**62, STATES, dtype=np.int64) | 1


def is_held_out(behaviour: np.ndarray) -> np.ndarray:
    return (behaviour.astype(np.int64) @ _HASH) % HELD_OUT == 0


@dataclass(frozen=True)
class Lineage:
    hidden: np.ndarray  # state x unit
    solve: np.ndarray  # unit x state: ridge regression on every state at once
    habits: tuple[np.ndarray, ...]  # per register: habit x (unit, digit), the readouts
    imagined: tuple[np.ndarray, ...]  # per register: state x habit x digit, what they say
    familiar: tuple[np.ndarray, ...]  # per register: log share of each habit in the dreams


@lru_cache(maxsize=WIRINGS)
def lineage(wiring: int) -> Lineage:
    draws = np.random.default_rng([wiring, 303])
    rng = random.Random(f"case_law dreams {wiring}")
    weights = draws.normal(size=(R * V, HIDDEN)).astype(np.float32)
    bias = draws.uniform(-1.5, 1.5, HIDDEN).astype(np.float32)
    hidden = np.maximum(_TARGET @ weights + bias, 0)
    hidden /= np.sqrt((hidden**2).sum(1).mean())
    gram = hidden.T @ hidden + DECAY * np.eye(HIDDEN, dtype=np.float32)
    solve = np.linalg.solve(gram, hidden.T).astype(np.float32)
    dreamt = [
        table(tuple(rng.randrange(BASE) for _ in range(rng.choice(LENGTHS)))) for _ in range(DREAMS)
    ]
    behaviours = np.stack(dreamt)
    outputs = _DIGITS[behaviours[~is_held_out(behaviours)]]
    habits, imagined, familiar = [], [], []
    for register in range(R):
        rows = outputs[:, :, register]
        _, first, counts = np.unique(rows @ _HASH, return_index=True, return_counts=True)
        targets = _onehot(rows[first].T).reshape(STATES, -1)
        readout = solve @ targets
        imagined.append((hidden @ readout).reshape(STATES, -1, V))
        by_habit = readout.reshape(HIDDEN, -1, V).transpose(1, 0, 2)
        habits.append(by_habit.reshape(len(first), -1).copy())
        familiar.append(np.log(counts / counts.sum()).astype(np.float32))
    return Lineage(hidden, solve, tuple(habits), tuple(imagined), tuple(familiar))


def _recall(brain: Lineage, cases: np.ndarray, digits: np.ndarray) -> np.ndarray:
    """The readout expected from past dreams, given the cases."""
    mixed = np.empty((HIDDEN, R, V), np.float32)
    for register in range(R):
        wanted = _onehot(digits[:, register])[:, None]
        error = ((brain.imagined[register][cases] - wanted) ** 2).sum((0, 2))
        belief = brain.familiar[register] - TRUST * error
        belief = np.exp(belief - belief.max())
        alive = np.flatnonzero(belief > 1e-4)
        belief = belief[alive] / belief[alive].sum()
        mixed[:, register] = (belief @ brain.habits[register][alive]).reshape(HIDDEN, V)
    return mixed.reshape(HIDDEN, R * V)


def study(cases: np.ndarray, rulings: np.ndarray, wiring: int) -> np.ndarray:
    """The readout this brain forms after studying the cases."""
    brain = lineage(wiring % WIRINGS)
    if len(cases) == STATES:  # taught on everything: no need to guess
        return brain.solve @ _TARGET[rulings[np.argsort(cases)]]
    seen = brain.hidden[cases]
    readout = _recall(brain, cases, _DIGITS[rulings])
    said = seen @ readout
    right = said.reshape(-1, R, V).argmax(-1) == _DIGITS[rulings]
    missed = np.where(np.repeat(right, V, axis=1), 0, _TARGET[rulings] - said)
    kernel = seen @ seen.T + 0.1 * DECAY * np.eye(len(cases), dtype=np.float32)
    return readout + seen.T @ np.linalg.solve(kernel, missed)


def act(readout: np.ndarray, wiring: int, states: np.ndarray | slice) -> np.ndarray:
    """What a brain of this wiring does with those states."""
    said = lineage(wiring % WIRINGS).hidden[states] @ readout
    return (said.reshape(-1, R, V).argmax(-1) @ _PLACE).astype(np.int16)


def read(cases: np.ndarray, rulings: np.ndarray, wiring: int) -> np.ndarray:
    """What this brain does on every state after studying the cases."""
    return act(study(cases, rulings, wiring), wiring, slice(None))
