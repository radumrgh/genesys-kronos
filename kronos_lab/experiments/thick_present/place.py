"""Slow memory that belongs to a place and sets the top boundary of the future there.

Imagined time is extended below zero: what has happened keeps descending as a trace of
past openings. The memory h[x, lag] is written by a local Hebbian rule when an opening is
witnessed at x: it moves toward the trace that was present. Read against the trace, it
says what will enter the top of the future column. A predicted opening that nobody
contradicts becomes past in its turn, so a place can keep its rhythm with nobody there.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .world import View


class PlaceMemory:
    def __init__(self, worlds: int, size: int, horizon: int, longest: int = 24,
                 rate: float = 0.7, discount: float = 0.98):
        if longest <= horizon:
            raise ValueError("the memory must reach beyond the horizon")
        self.horizon, self.longest, self.rate, self.discount = horizon, longest, rate, discount
        self.memory = torch.zeros(worlds, longest, size, size)  # index i holds lag i + 1
        self.trace = torch.zeros(worlds, longest, size, size)  # index i holds age i
        self.dream = torch.zeros(worlds, horizon, size, size)  # index i holds tau = i + 1

    def live(self, view: View) -> None:
        """One tick has passed: learn from what arrived, then let everything descend."""
        predicted = self.dream[:, 0]
        arrived = torch.where(view.witnessed > 0, view.open_now, predicted)
        strength = self.trace.sum(1, keepdim=True)
        learn = (view.open_now[:, None] > 0) & (strength > 0.5)
        target = self.trace / strength.clamp(min=0.5)
        rate = torch.where(self.known()[:, None] > 0, self.rate, 1.0)  # first write is whole
        self.memory = torch.where(learn, self.memory + rate * (target - self.memory), self.memory)
        self.trace = torch.cat([arrived[:, None], self.trace[:, :-1]], 1)
        entering = self._expected(self.horizon)
        self.dream = torch.cat([self.dream[:, 1:], entering[:, None]], 1)

    def _expected(self, lead: int) -> Tensor:
        """Chance of an opening ``lead`` ticks from now, from trace and memory."""
        ages = self.longest - lead
        if ages <= 0:
            return torch.zeros_like(self.trace[:, 0])
        return (self.trace[:, :ages] * self.memory[:, lead - 1 : lead - 1 + ages]).sum(1)

    def beyond(self) -> Tensor:
        """Discounted openings above the top of the tissue."""
        leads = range(1, self.longest - self.horizon)
        return sum(self.discount**k * self._expected(self.horizon + k) for k in leads)

    def known(self) -> Tensor:
        """[E, H, W] 1 where the place has a rhythm."""
        return (self.memory.sum(1) > 0.5).float()

    def forget(self, where: Tensor | None = None) -> None:
        """Wipe the slow memory (h) only. Trace and dream are activity and run on."""
        keep = 0.0 if where is None else (~where).float()[:, None]
        self.memory = self.memory * keep

    def amnesia(self) -> None:
        """Lose everything the place holds: memory, trace and dream."""
        self.memory, self.trace, self.dream = (
            torch.zeros_like(f) for f in (self.memory, self.trace, self.dream)
        )
