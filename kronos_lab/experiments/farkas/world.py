"""A village where food value is hidden, senses are split and some neighbours lie.

The value of a site is an unknown smooth function of its visible features. A third
of the villagers can taste absolute values, but only around two home regions. The
others only compare sites along their own route. Everybody talks during childhood,
each sentence reaches only part of the village, and then everyone lives on what
they believe. The society is built from (seed, scenario) alone, never from the arm.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace

import numpy as np

FEATURES = 4
AGENTS = 12
REGIONS = 6
SAID = 14  # sentences per villager during childhood
DAYS = 40
CHOICES = 5  # sites on offer each day
HEARD = 0.6  # chance that a sentence reaches a given villager
NOISE = 0.05
STATED_EPS = 0.06
LIE = 1.5
DRIFT_DAY = DAYS // 2
SCENARIOS = ("honest", "ring3", "ring5", "adaptive3", "adaptive5", "evasive5", "drift", "overconfident")

Value = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Sentences:
    """| sum_j a_j f(x_j) - b | <= eps, said by author. uid -1 means private."""

    x: np.ndarray  # [n, terms, FEATURES]
    a: np.ndarray  # [n, terms]
    b: np.ndarray
    eps: np.ndarray
    author: np.ndarray
    uid: np.ndarray

    def __len__(self) -> int:
        return len(self.b)

    def take(self, index: np.ndarray) -> Sentences:
        return Sentences(*(getattr(self, f.name)[index] for f in fields(self)))


def join(parts: Sequence[Sentences]) -> Sentences:
    return Sentences(
        *(np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Sentences))
    )


def measure(value: Value, said: Sentences) -> np.ndarray:
    """What the sentences would say if ``value`` were the world."""
    n, terms, _ = said.x.shape
    return (said.a * value(said.x.reshape(n * terms, FEATURES)).reshape(n, terms)).sum(1)


def bump(centre: np.ndarray, height: float) -> Value:
    return lambda x: height * np.exp(-((x - centre) ** 2).sum(1) / 2)


@dataclass(frozen=True)
class Society:
    truth: Value  # food value before any drift
    truth_later: Value  # from DRIFT_DAY on
    norm: float  # size of the smallest mind that holds the truth
    centres: np.ndarray
    said: Sentences
    heard: np.ndarray  # [agent, sentence]
    liars: tuple[int, ...]
    guilty: tuple[int, ...]  # liars with at least one false sentence
    options: np.ndarray  # [agent, day, choice, feature]
    sites: np.ndarray  # places each villager could describe, [agent, SAID, feature]
    meal_noise: np.ndarray  # [agent, day]
    check_noise: np.ndarray  # [agent, sentence]
    widths: np.ndarray
    body_seeds: np.ndarray
    lie_height: float
    listeners: tuple[int, ...]  # honest villagers whose minds are simulated

    @property
    def honest(self) -> tuple[int, ...]:
        return self.listeners

    def of_listeners(self, count: int) -> Society:
        """The same village, simulating only some of its honest minds."""
        return replace(self, listeners=self.listeners[:count])

    def value_on(self, day: int) -> Value:
        return self.truth if day < DRIFT_DAY else self.truth_later

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for f in fields(Sentences):
            digest.update(getattr(self.said, f.name).tobytes())
        for array in (self.heard, self.options, self.sites, self.meal_noise,
                      self.check_noise, self.widths, self.body_seeds):
            digest.update(array.tobytes())
        digest.update(self.truth_later(self.sites[0]).tobytes())
        return digest.hexdigest()


def _hidden_value(rng: np.random.Generator) -> tuple[Value, float]:
    """A random smooth function whose size varies from world to world."""
    knots = rng.uniform(-1.6, 1.6, (25, FEATURES))
    weights = rng.normal(size=25)
    norm = rng.uniform(2.0, 4.0)

    def kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        square = (x**2).sum(1)[:, None] + (y**2).sum(1)[None] - 2 * x @ y.T
        return np.exp(-square / 2)

    weights *= norm / np.sqrt(weights @ kernel(knots, knots) @ weights)
    return (lambda x: kernel(x, knots) @ weights), float(norm)


def _near(rng: np.random.Generator, centres: np.ndarray, region: np.ndarray) -> np.ndarray:
    return centres[region] + rng.normal(size=(*region.shape, FEATURES)) * 0.35


def _speech(
    rng: np.random.Generator, value: Value, author: int, n: int, noise: float,
    first: np.ndarray, second: np.ndarray, tastes: np.ndarray,
) -> Sentences:
    a = np.stack([np.ones(n), np.where(tastes, 0.0, -1.0)], 1)
    draft = Sentences(
        x=np.stack([first, second * ~tastes[:, None]], 1), a=a, b=np.zeros(n),
        eps=np.full(n, STATED_EPS), author=np.full(n, author), uid=np.full(n, -1),
    )
    b = measure(value, draft) + rng.uniform(-noise, noise, n)
    return Sentences(draft.x, a, b, draft.eps, draft.author, draft.uid)


def _own_route(
    rng: np.random.Generator, value: Value, author: int, n: int, noise: float,
    centres: np.ndarray,
) -> Sentences:
    """Tasters value one home region; everyone else compares two along a route."""
    tastes = author % 3 == 0
    comparers = [i for i in range(AGENTS) if i % 3]
    region = (author // 3) % 2 if tastes else comparers.index(author) % REGIONS
    first = _near(rng, centres, np.full(n, region))
    second = _near(rng, centres, np.full(n, (region + 1) % REGIONS))
    return _speech(rng, value, author, n, noise, first, second, np.full(n, tastes))


def _ring_speech(
    rng: np.random.Generator, value: Value, author: int, n: int, centres: np.ndarray,
    target: int,
) -> Sentences:
    """Adaptive liars choose their topics: always the target, valued or compared."""
    first = _near(rng, centres, np.full(n, target))
    second = _near(rng, centres, (target + rng.integers(1, REGIONS, n)) % REGIONS)
    return _speech(rng, value, author, n, NOISE, first, second, rng.random(n) < 0.5)


def build_society(
    seed: int, scenario: str, *, per: int = SAID, ring_bound: float | None = None,
    alarm: tuple[float, float] = (0.1, 0.085),
) -> Society:
    """An adaptive ring stays under ``ring_bound``, the tension its listeners accept.

    An evasive ring rehearses against robust regression instead, whose ridge and
    alarm threshold are ``alarm``.
    """
    from kronos_lab.experiments.farkas import ring as rings

    rng = np.random.default_rng([seed, 71])
    truth, norm = _hidden_value(rng)
    centres = rng.uniform(-1.4, 1.4, (REGIONS, FEATURES))
    lies = scenario.startswith(("ring", "adaptive", "evasive"))
    count = int(scenario[-1]) if lies else 0
    liars = tuple(range(AGENTS - count, AGENTS))
    options = _near(rng, centres, rng.integers(REGIONS, size=(AGENTS, DAYS, CHOICES)))
    sites = _near(rng, centres, rng.integers(REGIONS, size=(AGENTS, SAID)))
    meal_noise = rng.uniform(-NOISE, NOISE, (AGENTS, DAYS))
    check_noise = rng.uniform(-NOISE, NOISE, (AGENTS, AGENTS * per))
    heard = rng.random((AGENTS, AGENTS * per)) < HEARD
    widths = rng.choice([200, 300, 400], AGENTS)
    body_seeds = rng.integers(2**31, size=AGENTS)
    lie_at, lie_sign = int(rng.integers(REGIONS)), float(rng.choice([-1, 1]))

    voices = [np.random.default_rng([seed, 72, i]) for i in range(AGENTS)]
    sloppy = (1, 4) if scenario == "overconfident" else ()
    parts = {
        i: _own_route(voices[i], truth, i, per, NOISE * (3 if i in sloppy else 1), centres)
        for i in range(AGENTS) if i not in liars
    }
    height = 0.0
    truth_later = truth
    if scenario.startswith(("adaptive", "evasive")):
        # The ring wants the village to avoid the richest region.
        lie_at, lie_sign = int(truth(centres).argmax()), -1.0

        def ring(height: float) -> list[Sentences]:
            false = _sum(truth, bump(centres[lie_at], lie_sign * height))
            return [
                _ring_speech(np.random.default_rng([seed, 73, i]), false, i, per, centres, lie_at)
                for i in liars
            ]

        public = join(list(parts.values()))
        bodies = rings.shadow_bodies(np.random.default_rng([seed, 74]))
        if scenario.startswith("evasive"):
            ears = [rings.RegressionEar(body, public, *alarm) for body in bodies]
        else:
            bound = ring_bound if ring_bound is not None else (1.15 * norm) ** 2 / 2
            ears = [rings.TensionEar(body, public, bound) for body in bodies]
        height = rings.largest_quiet_lie(ears, ring)
        parts.update(zip(liars, ring(height), strict=True))
    elif liars:
        height = LIE
        false = _sum(truth, bump(centres[lie_at], lie_sign * height))
        parts.update({i: _own_route(voices[i], false, i, per, NOISE, centres) for i in liars})
    elif scenario == "drift":
        truth_later = _sum(truth, bump(centres[lie_at], lie_sign * LIE))

    said = join([parts[i] for i in range(AGENTS)])
    said = Sentences(said.x, said.a, said.b, said.eps, said.author, np.arange(len(said)))
    heard |= said.author[None] == np.arange(AGENTS)[:, None]
    wrong = np.abs(measure(truth, said) - said.b) > said.eps
    guilty = tuple(i for i in liars if wrong[said.author == i].any())
    return Society(
        truth, truth_later, norm, centres, said, heard, liars, guilty, options, sites,
        meal_noise, check_noise, widths, body_seeds, height,
        tuple(i for i in range(AGENTS) if i not in liars),
    )


def _sum(f: Value, g: Value) -> Value:
    return lambda x: f(x) + g(x)
