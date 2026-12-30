"""Foraging where what was learned is useless to others, but how to learn is not.

Each life has a private garden. Only a few cue directions matter, the same few for
everybody, and a meal acts on the body some meals later, with the same delay for
everybody. Both are redrawn at a revolution. Every random number is drawn from
(seed, generation), so no arm can change what another arm meets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Ecology:
    cues: int = 48
    relevant: int = 2
    delays: int = 8
    meals: int = 40
    lives: int = 32
    era: int = 30  # generations between revolutions
    generations: int = 90
    noise: float = 0.5
    shared: float = 0.0  # part of a garden that is common to all lives
    interaction: float = 0.0  # part of a meal's worth that is a product of cues
    gardens: int = 1  # private gardens in one life; more than one makes facts go stale
    colour: float = 0.0  # cue variances fall as rank ** -colour, 0 is white


def orthonormal(matrix: np.ndarray) -> np.ndarray:
    return np.linalg.qr(matrix)[0]


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


@dataclass(frozen=True)
class Season:
    """One generation of lives. Agents may read ``cues``, ``dither`` and ``outcome``.

    ``worth``, ``facts`` and ``delay`` are the hidden truth, for scoring and oracles.
    ``facts`` is the garden a life ends with.
    """

    cues: np.ndarray  # (lives, meals, cues)
    worth: np.ndarray  # (lives, meals)
    noise: np.ndarray  # (lives, meals)
    dither: np.ndarray  # (lives, meals), common random numbers for exploration
    facts: np.ndarray
    delay: int

    @property
    def lives(self) -> int:
        return self.worth.shape[0]

    @property
    def meals(self) -> int:
        return self.worth.shape[1]

    def outcome(self, t: int, eaten: np.ndarray) -> np.ndarray:
        """What each body feels at tick t: the meal of ``delay`` ticks ago, plus noise."""
        felt = self.noise[:, t].copy()
        if t >= self.delay:
            felt += eaten[:, t - self.delay] * self.worth[:, t - self.delay]
        return felt

    def food(self, eaten: np.ndarray) -> np.ndarray:
        return (eaten * self.worth).mean(1)


def interaction_features(inner: np.ndarray) -> np.ndarray:
    """Even, zero-mean, unit-variance functions of two relevant directions."""
    a, b = inner[..., 0], inner[..., 1]
    return np.stack([a * b, (a * a - b * b) / 2], -1)


class World:
    def __init__(self, ecology: Ecology, seed: int, stream: int = 0) -> None:
        if ecology.interaction and ecology.relevant != 2:
            raise ValueError("interactions are defined for two relevant directions")
        self.ecology, self.key = ecology, (seed, stream)

    def _rng(self, kind: int, index: int) -> np.random.Generator:
        return np.random.default_rng([*self.key, kind, index])

    def truth(self, generation: int) -> tuple[np.ndarray, int]:
        return self._truth_of_era(generation // self.ecology.era)

    def _truth_of_era(self, era: int) -> tuple[np.ndarray, int]:
        eco, rng = self.ecology, self._rng(0, era)
        basis = orthonormal(rng.standard_normal((eco.cues, eco.relevant)))
        return basis, int(rng.integers(eco.delays))

    def season(self, generation: int, era: int | None = None, lives: int | None = None) -> Season:
        """The lives born in ``generation``. ``era`` overrides the ecology they live in."""
        eco = self.ecology
        era = generation // eco.era if era is None else era
        basis, delay = self._truth_of_era(era)
        rng = self._rng(1, generation)
        n = lives or eco.lives
        cues = rng.standard_normal((n, eco.meals, eco.cues))
        if eco.colour:
            spread = np.arange(1, eco.cues + 1.0) ** (-eco.colour / 2)
            cues = cues * spread / np.sqrt((spread**2).mean())
        noise = eco.noise * rng.standard_normal((n, eco.meals))
        dither = rng.standard_normal((n, eco.meals))
        inner = unit_rows(rng.standard_normal((n, eco.relevant)))
        common = unit_rows(self._rng(2, era).standard_normal((1, eco.relevant)))
        inner = unit_rows(np.sqrt(eco.shared) * common + np.sqrt(1 - eco.shared) * inner)
        facts = inner @ basis.T
        worth = np.matmul(cues, facts[:, :, None])[..., 0]
        if eco.gardens > 1:  # the garden is redrawn at equal intervals, unannounced
            later = self._rng(3, generation).standard_normal((eco.gardens - 1, n, eco.relevant))
            for i, block in enumerate(np.array_split(np.arange(eco.meals), eco.gardens)[1:]):
                facts = unit_rows(later[i]) @ basis.T
                worth[:, block] = np.matmul(cues[:, block], facts[:, :, None])[..., 0]
        if eco.interaction:
            taste = unit_rows(rng.standard_normal((n, 2)))
            pairs = np.matmul(interaction_features(cues @ basis), taste[:, :, None])[..., 0]
            worth = np.sqrt(1 - eco.interaction) * worth + np.sqrt(eco.interaction) * pairs
        return Season(cues, worth, noise, dither, facts, delay)
