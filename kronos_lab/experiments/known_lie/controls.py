"""Minds that need no training, because they know how seasons are made.

``KalmanBank`` holds one Kalman filter for each season that can occur and weighs
them by how well each predicted what was seen. Without a drum it is the strongest
simple control: no network that lacks the drum can do better, up to the one
approximation below. With the drum it shows what the drum is worth to a mind that
wastes nothing.

Approximation: a learner takes its own belief as the average belief of its peers.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor

from kronos_lab.experiments.known_lie.world import (
    BIN,
    ELDERS,
    LEARNERS,
    PRIVATE_GAIN,
    SHARE,
    SIGHT_NOISE,
    SPREAD,
    Culture,
    SeasonKinds,
    Seen,
    field_start,
)

REVEAL_NOISE = 1e-3


class KalmanBank:
    """Exact mixture over season kinds. State per kind: (x now, field last tick)."""

    def __init__(
        self, kinds: SeasonKinds, culture: Culture, blind_to_group: bool = False
    ) -> None:
        self.kinds, self.culture, self.blind = kinds, culture, blind_to_group
        self.assume_echo = SHARE
        self.scores: Tensor | None = None

    def _noise_shares(self, t: int) -> tuple[Tensor, Tensor]:
        """Variance of loose and of drummed behaviour at tick t, per seed."""
        r = self.culture.r
        if r is None or self.culture.sync == "none":
            shared = torch.zeros(1, 1, 1, 1)
        else:
            shared = r[:, min(t // BIN, r.shape[1] - 1)].view(-1, 1, 1, 1)
        return SPREAD**2 * (1 - shared), SPREAD**2 * shared

    def _begin(self, seen: Seen) -> None:
        shape = (*seen.field.shape, len(self.kinds.gain))
        self.cov, self.vf = field_start(self.kinds)
        self.vx = torch.ones_like(self.cov)
        self.x = torch.zeros(shape)
        self.f = torch.zeros(shape)
        self.scores = torch.zeros(shape)
        if self.culture.told_gain:
            wrong = (self.kinds.gain - seen.gain[..., None]).abs() > 1e-5
            self.scores = self.scores.masked_fill(wrong, -math.inf)

    def _weigh(self, miss: Tensor, var: Tensor) -> None:
        self.scores = self.scores - 0.5 * (miss**2 / var + torch.log(var))

    def _hear_outcome(self, seen: Seen) -> None:
        told = seen.was_told[..., None]
        miss = (seen.outcome[..., None] - self.x) * told
        var = self.vx + REVEAL_NOISE
        self.scores = self.scores - 0.5 * told * (miss**2 / var + torch.log(var))
        kx, kf = told * self.vx / var, told * self.cov / var
        self.x, self.f = self.x + kx * miss, self.f + kf * miss
        self.vf = self.vf - kf * self.cov
        self.vx, self.cov = self.vx * (1 - kx), self.cov * (1 - kx)

    def _advance(self, t: int, seen: Seen) -> None:
        k = self.kinds
        a, s = (1 - SHARE) * k.pull, (1 - SHARE) * k.noise
        loose, drummed = self._noise_shares(t - 1)
        extra = loose * (SHARE**2 / LEARNERS + (1 - SHARE) ** 2 / ELDERS)
        known = self.assume_echo * self.belief[..., None]
        if self.culture.sync == "code":
            if self.culture.key == "code":
                known = known + seen.key[..., None]
            else:
                extra = extra + drummed
        self.f = k.gain * self.f + a * self.x + known
        self.x = k.stick * self.x
        vf = k.gain**2 * self.vf + a**2 * self.vx + 2 * k.gain * a * self.cov
        self.vf = vf + s**2 + extra
        self.cov = k.stick * (a * self.vx + k.gain * self.cov)
        self.vx = k.stick**2 * self.vx + 1 - k.stick**2

    def _see(self, seen: Seen) -> None:
        if not self.blind:
            miss, var = seen.field[..., None] - self.f, self.vf + SIGHT_NOISE**2
            self._weigh(miss, var)
            kx, kf = self.cov / var, self.vf / var
            self.x, self.f = self.x + kx * miss, self.f + kf * miss
            self.vx = self.vx - kx * self.cov
            self.vf, self.cov = self.vf * (1 - kf), self.cov * (1 - kf)
        miss = seen.private[..., None] - PRIVATE_GAIN * self.x
        var = PRIVATE_GAIN**2 * self.vx + 1
        self._weigh(miss, var)
        kx, kf = PRIVATE_GAIN * self.vx / var, PRIVATE_GAIN * self.cov / var
        self.x, self.f = self.x + kx * miss, self.f + kf * miss
        self.vf = self.vf - kf * PRIVATE_GAIN * self.cov
        shrink = 1 - PRIVATE_GAIN * kx
        self.vx, self.cov = self.vx * shrink, self.cov * shrink

    def credence(self) -> Tensor:
        """Probability of each season kind, [seed, village, learner, kind]."""
        return torch.softmax(self.scores, -1)

    @torch.no_grad()
    def think(self, t: int, seen: Seen) -> tuple[Tensor, Tensor]:
        if t == 0:
            self._begin(seen)
        else:
            if self.culture.reveal:
                self._hear_outcome(seen)
            self._advance(t, seen)
        self._see(seen)
        p = self.credence()
        mean = (p * self.x).sum(-1)
        spread = (p * (self.vx + self.x**2)).sum(-1) - mean**2
        loose, drummed = self._noise_shares(t)
        noise = loose + (drummed if self.culture.sync == "code" else 0.0)
        self.belief = mean
        return mean, torch.log(spread + noise[..., 0])


class ReadoutBank(KalmanBank):
    """Judges the village by the drum alone, then filters under that judgement.

    With the echo of kind k removed, what is left of the field should carry no
    trace of the last lie. The better that holds, the more kind k is believed.
    """

    def _weigh(self, miss: Tensor, var: Tensor) -> None:
        pass  # deliberately deaf to every other sign

    def _begin(self, seen: Seen) -> None:
        super()._begin(seen)
        k = self.kinds
        self.told = self.returned = self.power = torch.zeros_like(seen.field)
        self.last_key = torch.zeros_like(seen.field)
        fresh = (1 - SHARE) ** 2 * (k.pull**2 + k.noise**2)
        self.fresh = fresh + SPREAD**2 + SIGHT_NOISE**2

    def _advance(self, t: int, seen: Seen) -> None:
        returned = (seen.field - self.assume_echo * self.belief) * self.last_key
        self.returned = self.returned + returned
        left = self.returned[..., None] - self.kinds.gain * self.told[..., None]
        var = self.fresh * self.power[..., None] + 1e-6
        self.scores = -0.5 * (left**2 / var + torch.log(var))
        self.told = self.told + seen.field * seen.key
        self.power = self.power + seen.key**2
        self.last_key = seen.key
        super()._advance(t, seen)


# What each trained arm does with its noise and what it is told, given learned r.
CULTURES: dict[str, Callable[[Tensor], Culture]] = {
    "choir": lambda r: Culture(sync="code", key="code", r=r),
    "none": lambda r: Culture(),
    "big": lambda r: Culture(),  # four times the weights and the training
    "deaf": lambda r: Culture(sync="code", key="wrong", r=r),
    "solo": lambda r: Culture(key="own"),
    "quiet": lambda r: Culture(sync="hush", r=r),
    "outcome_1": lambda r: Culture(reveal=0.01),
    "oracle": lambda r: Culture(told_gain=True),
}

_ALL = torch.ones(1, 1)
_DRUM = Culture(sync="code", key="code", r=_ALL)
# Untrained arms: world, kind of filter, culture, blind to the group.
EXACT_ARMS: dict[str, tuple[str, type[KalmanBank], Culture, bool]] = {
    "exact_none": ("twin", KalmanBank, Culture(), False),
    "exact_choir": ("twin", KalmanBank, _DRUM, False),
    "exact_oracle": ("twin", KalmanBank, Culture(told_gain=True), False),
    "exact_quarter_hush": ("twin", KalmanBank, Culture("hush", r=_ALL / 4), False),
    "exact_outcome_1": ("twin", KalmanBank, Culture(reveal=0.01), False),
    "exact_outcome_10": ("twin", KalmanBank, Culture(reveal=0.1), False),
    "readout": ("twin", ReadoutBank, _DRUM, False),
    "private_only": ("twin", KalmanBank, Culture(), True),
    "natural_none": ("natural", KalmanBank, Culture(), False),
    "natural_choir": ("natural", KalmanBank, _DRUM, False),
    "natural_oracle": ("natural", KalmanBank, Culture(told_gain=True), False),
}
