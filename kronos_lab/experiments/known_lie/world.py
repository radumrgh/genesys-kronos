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

LEARNERS = 4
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
    later: Tensor | None = None  # [S, V]  kind from half time on, if it turns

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
    """What the learners know at one tick. Each part is [seed, village, learner]."""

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


def _noise_plan(season: Season, culture: Culture) -> tuple[Tensor, Tensor, Tensor]:
    """The common lie, its amplitude, and how loose each body stays, [S, V or 1, T]."""
    if culture.r is None or culture.sync == "none":
        r = torch.zeros(len(season.kind), 1)
    else:
        r = culture.r
    bins = (torch.arange(season.ticks) // BIN).clamp(max=r.shape[1] - 1)
    r = r[:, None, bins]
    loud = SPREAD * r.sqrt() if culture.sync == "code" else 0.0 * r
    return loud * season.code, loud, SPREAD * (1 - r).sqrt()


def live(season: Season, mind: Mind, culture: Culture) -> Record:
    """Run one season. This is the only place where the world moves."""
    kinds = season_kinds(season.world)
    now = season.kind[..., None].repeat(1, 1, season.ticks)  # [S, V, T]
    if season.later is not None:
        now[..., season.ticks // 2 :] = season.later[..., None]
    g, phi, a, s = (getattr(kinds, f)[now] for f in _KIND_FIELDS)
    fresh = (1 - phi**2).sqrt() * season.herd_noise
    herd = [season.herd_noise[..., 0]]
    for t in range(1, season.ticks):
        herd.append(phi[..., t] * herd[-1] + fresh[..., t])
    herd = torch.stack(herd, -1)  # [S, V, T]
    lie, loud, loose = _noise_plan(season, culture)
    own = loose[..., None] * season.private  # [S, V, T, n]

    # The part of each field that owes nothing to what the learners believe.
    push = (1 - SHARE) * (
        a * herd + s * season.field_noise + loose * season.elder_noise / ELDERS**0.5
    )
    push = push + lie + SHARE * own.mean(-1)
    cov, var = (c[season.kind] for c in field_start(kinds))
    field = cov * herd[..., 0] + (var - cov**2).sqrt() * season.first_field

    # What a body can know at t, apart from the field: shift the past by one tick.
    crowd = herd[..., None].expand_as(own)
    nothing = torch.zeros_like(own)
    key, was_told = nothing, nothing
    if culture.key == "code":
        key = _yesterday(lie[..., None].expand_as(own))
    elif culture.key == "wrong":
        key = _yesterday((loud * season.wrong_code)[..., None].expand_as(own))
    elif culture.key == "own":
        key = _yesterday(own)
    if culture.reveal:
        was_told = _yesterday((season.luck < culture.reveal).float())
    hint = PRIVATE_GAIN * crowd + season.hint
    outcome = was_told * _yesterday(crowd)
    told_gain = g[..., None].expand_as(own) if culture.told_gain else nothing

    if hasattr(mind, "whole_season"):  # the same loop with a hand-written gradient
        columns = Seen(None, hint, key, told_gain, was_told, outcome)
        sight = SIGHT_NOISE * season.sight
        belief, logvar, fields = mind.whole_season(field, g, push, sight, columns)
    else:
        beliefs, logvars, fields = [], [], []
        for t in range(season.ticks):
            seen = Seen(
                field[..., None] + SIGHT_NOISE * season.sight[:, :, t],
                *(c[:, :, t] for c in (hint, key, told_gain, was_told, outcome)),
            )
            belief, logvar = mind.think(t, seen)
            field = g[..., t] * field + push[..., t] + SHARE * belief.mean(-1)
            beliefs.append(belief)
            logvars.append(logvar)
            fields.append(field)
        belief, logvar = torch.stack(beliefs, 2), torch.stack(logvars, 2)
        fields = torch.stack(fields, -1)

    intent = belief + own
    growth = _score(crowd, intent + lie[..., None], logvar).mean(-1)
    with torch.no_grad():  # one body knows the calendar and leaves the lie out
        clean = torch.log((logvar.exp() - loud[..., None] ** 2).clamp_min(0.05))
        traitor = _score(crowd, intent, clean).mean(-1)
    return Record(growth, traitor, fields)


def _yesterday(x: Tensor) -> Tensor:
    return torch.cat((torch.zeros_like(x[:, :, :1]), x[:, :, :-1]), 2)
