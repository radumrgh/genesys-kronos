"""Controls and world variations added by the independent review.

Nothing here is part of the frozen experiment: no arm of ``EXPERIMENT`` changes.

``TactfulBank`` is the exact filter with a policy on top. The original filter bets
its honest belief and ignores that the bet feeds the echo; no filter that does so is
an upper bound for drumless minds. This one may hold its bet back when it suspects a
gullible village, and may pay from its own energy for a probe of its own. It needs
no drum and no help from the elders.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from kronos_lab.experiments.known_lie import world
from kronos_lab.experiments.known_lie.controls import KalmanBank
from kronos_lab.experiments.known_lie.world import (
    LEARNERS,
    SPREAD,
    Culture,
    Record,
    Season,
    SeasonKinds,
    Seen,
    live,
    season_kinds,
)


@dataclass(frozen=True)
class Policy:
    """How a mind turns what it believes into what it bets.

    The bet is ``belief * clamp(trust - tact * (expected gain - 0.55), 0, 1.5)``
    plus ``probe`` times a public sequence of signs, until tick ``probe_until``.
    """

    trust: float = 1.0
    tact: float = 0.0
    probe: float = 0.0
    probe_until: int = 96


def public_signs(ticks: int) -> Tensor:
    gen = torch.Generator().manual_seed(12_345)
    return torch.randint(2, (ticks,), generator=gen) * 2.0 - 1


class TactfulBank(KalmanBank):
    """The exact filter, free to bet something other than its belief."""

    def __init__(self, kinds: SeasonKinds, culture: Culture, policy: Policy) -> None:
        super().__init__(kinds, culture)
        self.policy = policy
        self.signs = public_signs(96)

    @torch.no_grad()
    def think(self, t: int, seen: Seen) -> tuple[Tensor, Tensor]:
        mean, logvar = super().think(t, seen)
        p = self.policy
        gain = (self.credence() * self.kinds.gain).sum(-1)
        bet = mean * (p.trust - p.tact * (gain - 0.55)).clamp(0.0, 1.5)
        if t < p.probe_until:
            bet = bet + p.probe * self.signs[t]
        self.belief = bet  # what peers do too, so the filter stays exact
        return bet, torch.log(logvar.exp() + (bet - mean) ** 2)


def herd_of(season: Season) -> Tensor:
    phi = season_kinds(season.world).stick[season.kind]
    herd = [season.herd_noise[..., 0]]
    for t in range(1, season.ticks):
        herd.append(phi * herd[-1] + (1 - phi**2).sqrt() * season.herd_noise[..., t])
    return torch.stack(herd, -1)


def billed_silence(season: Season) -> tuple[Record, Tensor]:
    """The silent village as it was scored, and its growth if every body still paid
    for the usual noise in its own bet although the field no longer carries it."""
    culture = Culture(sync="hush", r=torch.ones(1, 1))
    bank, thoughts = KalmanBank(season_kinds(season.world), culture), []

    class Scribe:
        def think(self, t: int, seen: Seen) -> tuple[Tensor, Tensor]:
            thoughts.append(bank.think(t, seen))
            return thoughts[-1]

    record = live(season, Scribe(), culture)
    bets, logvars = (torch.stack(part, 2) for part in zip(*thoughts, strict=True))
    bet = bets + SPREAD * season.private
    logvar = torch.log(logvars.exp() + SPREAD**2)
    herd = herd_of(season)[..., None].expand_as(bet)
    return record, world._score(herd, bet, logvar).mean(-1)


def turning(season: Season) -> Season:
    """At half time half of the twin villages turn into their twin, unannounced."""
    half = len(season_kinds("twin").gain) // 2
    turns = season.luck[..., 0, 0] < 0.5
    twin = (season.kind + half) % (2 * half)
    return replace(season, later=torch.where(turns, twin, season.kind))


class TurningBank(KalmanBank):
    """The exact filter for ``turning`` villages: every kind, with and without a turn."""

    def __init__(self, culture: Culture) -> None:
        kinds = season_kinds("twin")
        n = len(kinds.gain)
        before = torch.arange(n).repeat(2)
        after = torch.cat((torch.arange(n), (torch.arange(n) + n // 2) % n))
        super().__init__(_pick(kinds, before), culture)
        self.after = _pick(kinds, after)

    def _advance(self, t: int, seen: Seen) -> None:
        # Tick t shows the field of tick t-1. The herd moves to t under tick t's
        # season, so at the turn only the stickiness is already the new one.
        if t == 48:
            k, a = self.kinds, self.after
            self.kinds = SeasonKinds(k.gain, a.stick, k.pull, k.noise)
        elif t == 49:
            self.kinds = self.after
        super()._advance(t, seen)


def _pick(kinds: SeasonKinds, which: Tensor) -> SeasonKinds:
    columns = (kinds.gain, kinds.stick, kinds.pull, kinds.noise)
    return SeasonKinds(*(c[which] for c in columns))


class LearnersDrum(KalmanBank):
    """The exact filter when only the learners drum and the elders do as they please."""

    def __init__(self, kinds: SeasonKinds) -> None:
        super().__init__(kinds, Culture(key="own"))

    def _advance(self, t: int, seen: Seen) -> None:
        # One body's noise is the noise of all learners, so it weighs LEARNERS times.
        super()._advance(t, replace(seen, key=LEARNERS * seen.key))


def learners_drum(season: Season) -> Record:
    """Every learner plays the calendar at full synchrony. No elder obeys them."""
    drum = season.code[..., None].expand_as(season.private)
    mind = LearnersDrum(season_kinds(season.world))
    return live(replace(season, private=drum), mind, mind.culture)
