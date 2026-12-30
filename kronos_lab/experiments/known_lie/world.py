"""A village that bets on a hidden herd and watches itself doing so.

Hidden world x is Gaussian with unit variance and autocorrelation ``stick``. The
visible field F is what the whole village did last tick. It carries the world,
fresh noise, and an echo of itself with unknown ``gain``:

    F(t) = gain*F(t-1) + (1-SHARE)*(pull*x(t) + noise*n(t)) + behaviour noise
           + SHARE*mean(what the learners believe)

A learner sees yesterday's field, a weak private hint of x, and what its culture
lets it know. Energy is the log score of its visible bet against the uninformed
bet N(0, 1), so noise in behaviour is paid for.

Every random number is drawn before anyone acts, so all arms live in one world.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import torch
from torch import Tensor

LEARNERS = 8
ELDERS = 16
SHARE = 0.2  # weight of the learners in the field; elders have the rest
SPREAD = 0.5  # behavioural noise that every body has
PRIVATE_GAIN = 0.15
SIGHT_NOISE = 0.05
BIN = 8  # ticks that share one synchrony value


@dataclass(frozen=True)
class SeasonKinds:
    """All the seasons that can occur, equally likely. Nobody announces which."""

    gain: Tensor
    stick: Tensor
    pull: Tensor
    noise: Tensor

    def only(self, k: int) -> SeasonKinds:
        return SeasonKinds(*(getattr(self, f)[k : k + 1] for f in _KIND_FIELDS))


_KIND_FIELDS = ("gain", "stick", "pull", "noise")


def _grid(*axes: Tensor) -> list[Tensor]:
    return [m.reshape(-1) for m in torch.meshgrid(*axes, indexing="ij")]


def season_kinds(world: str) -> SeasonKinds:
    """``twin``: the second half mirrors the first, gullible for sticky.

    The mirrored season has the same spectrum, hence for Gaussian signals the
    same distribution, so watching the field alone can never tell them apart.
    ``natural``: gain and stickiness are unrelated, as in the inventor's first world.
    """
    double = torch.float64
    if world == "twin":
        g, phi, s2 = _grid(
            torch.linspace(0.75, 0.95, 5, dtype=double),
            torch.linspace(0.1, 0.5, 5, dtype=double),
            torch.linspace(0.2, 0.8, 4, dtype=double),
        )
        twin_s2 = s2 * phi / g
        twin_a2 = (1 - phi**2) + s2 * (1 + phi**2) - twin_s2 * (1 + g**2)
        twin_a2 = twin_a2 / (1 - g**2)
        columns = (
            torch.cat([g, phi]),
            torch.cat([phi, g]),
            torch.cat([torch.ones_like(g), twin_a2.sqrt()]),
            torch.cat([s2, twin_s2]).sqrt(),
        )
    elif world == "natural":
        six = 0.95 * (torch.arange(6, dtype=double) + 0.5) / 6
        third = (torch.arange(3, dtype=double) + 0.5) / 3
        columns = _grid(six, six, 0.4 * (1.5 / 0.4) ** third, 0.3 + 0.9 * third)
    else:
        raise ValueError(f"unknown world {world!r}")
    return SeasonKinds(*(c.float() for c in columns))


def field_start(kinds: SeasonKinds) -> tuple[Tensor, Tensor]:
    """Stationary cov(x(t), F(t-1)) and var(F), before the learners are born."""
    g, phi = kinds.gain, kinds.stick
    a, s = (1 - SHARE) * kinds.pull, (1 - SHARE) * kinds.noise
    cov = phi * a / (1 - g * phi)
    return cov, (a**2 + s**2 + 2 * g * a * cov) / (1 - g**2)


@dataclass(frozen=True)
class Season:
    """Everything that chance decides. Leading axes are [seed, village]."""

    world: str
    kind: Tensor  # [S, V]
    herd_noise: Tensor  # [S, V, T]
    field_noise: Tensor  # [S, V, T]
    elder_noise: Tensor  # [S, V, T]
    first_field: Tensor  # [S, V]
    sight: Tensor  # [S, V, T, n]
    hint: Tensor  # [S, V, T, n]
    private: Tensor  # [S, V, T, n]  behavioural noise of each body
    code: Tensor  # [S, V, T]  the calendar
    wrong_code: Tensor  # [S, V, T]
    luck: Tensor  # [S, V, T, n]  uniform, decides who is told the outcome

    @property
    def ticks(self) -> int:
        return self.code.shape[-1]

    def with_kind(self, kind: Sequence[int]) -> Season:
        fixed = torch.as_tensor(kind).expand_as(self.kind).clone()
        return replace(self, kind=fixed)


def draw(
    world: str, seeds: Sequence[int], villages: int, ticks: int, stream: int
) -> Season:
    """The same seed and stream give the same season, whoever else is in the block."""
    count = len(season_kinds(world).gain)
    per_seed = []
    for seed in seeds:
        gen = torch.Generator().manual_seed(1_000_003 * (seed + 1) + stream)
        flat, crowd = (villages, ticks), (villages, ticks, LEARNERS)
        per_seed.append(
            (
                torch.randint(count, (villages,), generator=gen),
                *(torch.randn(flat, generator=gen) for _ in range(3)),
                torch.randn(villages, generator=gen),
                *(torch.randn(crowd, generator=gen) for _ in range(3)),
                *(torch.randint(2, flat, generator=gen) * 2.0 - 1 for _ in range(2)),
                torch.rand(crowd, generator=gen),
            )
        )
    return Season(world, *(torch.stack(part) for part in zip(*per_seed, strict=True)))


@dataclass(frozen=True)
class Culture:
    """What a village does with the behavioural noise it has, and what it knows.

    ``r`` [seed, bin] is the share of noise under cultural control. ``sync="code"``
    plays that share as the calendar's code, ``sync="hush"`` silences it.
    ``key`` is what a body remembers of the last tick: the ``code``, a ``wrong``
    code, its ``own`` noise, or nothing.
    """

    sync: str = "none"
    key: str = "none"
    r: Tensor | None = None
    reveal: float = 0.0  # chance per body and tick of being told the outcome
    told_gain: bool = False


@dataclass(frozen=True)
class Seen:
    """What the learners know at one tick. Each field is [seed, village, learner]."""

    field: Tensor
    private: Tensor
    key: Tensor
    gain: Tensor  # zero unless the culture is told
    was_told: Tensor
    outcome: Tensor  # last tick's x where was_told, else zero


class Mind(Protocol):
    def think(self, t: int, seen: Seen) -> tuple[Tensor, Tensor]:
        """Belief about x now: the centre of the bet and the log of its variance."""


@dataclass(frozen=True)
class Record:
    growth: Tensor  # [S, V, T] nats, all costs paid, mean over learners
    traitor: Tensor  # [S, V, T] the same if one learner alone kept its bet clean
    field: Tensor  # [S, V, T]


def _score(x: Tensor, bet: Tensor, logvar: Tensor) -> Tensor:
    return 0.5 * (x**2 - logvar - (x - bet) ** 2 * torch.exp(-logvar))


def live(season: Season, mind: Mind, culture: Culture) -> Record:
    """Run one season. This is the only place where the world moves."""
    kinds = season_kinds(season.world)
    g, phi, a, s = (getattr(kinds, f)[season.kind] for f in _KIND_FIELDS)
    cov, var = (c[season.kind] for c in field_start(kinds))
    x = season.herd_noise[..., 0]
    field = cov * x + (var - cov**2).sqrt() * season.first_field
    zero = torch.zeros_like(season.sight[..., 0, :])
    told = g[..., None].expand_as(zero) if culture.told_gain else zero
    key, was_told, outcome = zero, zero, zero
    growths, traitors, fields = [], [], []
    for t in range(season.ticks):
        if t:
            x = phi * x + (1 - phi**2).sqrt() * season.herd_noise[..., t]
        crowd_x = x[..., None]
        seen = Seen(
            field=field[..., None] + SIGHT_NOISE * season.sight[..., t, :],
            private=PRIVATE_GAIN * crowd_x + season.hint[..., t, :],
            key=key,
            gain=told,
            was_told=was_told,
            outcome=outcome,
        )
        belief, logvar = mind.think(t, seen)

        if culture.r is None or culture.sync == "none":
            r = torch.zeros(len(x), 1)
        else:
            r = culture.r[:, min(t // BIN, culture.r.shape[1] - 1), None]
        loud = SPREAD * r.sqrt() if culture.sync == "code" else 0.0 * r
        loose = SPREAD * (1 - r).sqrt()
        lie = loud * season.code[..., t]
        own = loose[..., None] * season.private[..., t, :]
        bet = belief + own + lie[..., None]
        growths.append(_score(crowd_x, bet, logvar).mean(-1))
        with torch.no_grad():  # it knows the calendar, so it can leave the lie out
            clean = torch.log((logvar.exp() - loud[..., None] ** 2).clamp_min(0.05))
            traitors.append(_score(crowd_x, belief + own, clean).mean(-1))

        elders = (
            a * x
            + s * season.field_noise[..., t]
            + lie
            + loose * season.elder_noise[..., t] / ELDERS**0.5
        )
        field = g * field + (1 - SHARE) * elders + SHARE * bet.mean(-1)
        fields.append(field)

        if culture.key == "code":
            key = lie[..., None].expand_as(zero)
        elif culture.key == "wrong":
            key = (loud * season.wrong_code[..., t])[..., None].expand_as(zero)
        elif culture.key == "own":
            key = own
        if culture.reveal:
            was_told = (season.luck[..., t, :] < culture.reveal).float()
            outcome = was_told * crowd_x
    return Record(*(torch.stack(p, -1) for p in (growths, traitors, fields)))
