"""The tissue: one lattice over space and imagined time, run by one local rule.

Slice 0 holds the real bodies. Slice tau holds the same matter as imagined tau ticks
from now, moved by the same law (``push``) that moves real bodies. Mass goes up the time
axis, value comes down it, and strands (plans) influence each other in exactly one way:
through the mass the others are imagined to have in the same future cell. Every
operation has radius one in space and in imagined time.

Fields carry worlds and strands in one leading axis B = worlds * strands.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .world import MOVES

CONTACTS = ("future", "frozen", "otherworld", "none")


@dataclass(frozen=True)
class Law:
    """Constants of the local rule. ``horizon * sweeps`` is the compute per tick."""

    horizon: int = 12
    sweeps: int = 6
    quorum: float = 5.0
    sharpness: float = 3.0  # slope of the soft quorum
    temperature: float = 0.02
    cohesion: float = 0.0  # own mass in the quorum: 0 = all of me, 1 = only what I imagine there
    trust: float = 0.0  # how much of the quorum is taken on faith at the far end
    rate: float = 0.5  # how far a plan moves toward its improvement per sweep
    awake: float = 0.6  # chance that a strand revises its plan in a sweep
    discount: float = 0.98
    move_cost: float = 0.01
    prior: float = 0.0  # belief that a site opens at a tick nothing is known about


def push(mass: Tensor, flow: Tensor) -> Tensor:
    """Move mass [B, T, H, W] along flow [B, 5, T, H, W], one cell per slice."""
    moved = mass[:, None] * flow
    return sum(torch.roll(moved[:, d], shift, (-2, -1)) for d, shift in enumerate(MOVES))


def pull(value: Tensor) -> Tensor:
    """Value [B, T, H, W] at the destination of each move, [B, 5, T, H, W]."""
    return torch.stack(
        [torch.roll(value, (-dy, -dx), (-2, -1)) for dy, dx in MOVES], 1
    )


class Tissue:
    """Strands of one tissue in a batch of worlds.

    ``contact`` is the knob for the central claim: strands meet in the imagined
    "future", or see each other "frozen" at present positions, or meet the futures of
    an "otherworld", or do not meet at all ("none").
    ``descends=False`` stops the plan from moving down as time passes.
    """

    def __init__(self, law: Law, worlds: int, strands: int, size: int, seed: int,
                 contact: str = "future", descends: bool = True):
        if contact not in CONTACTS:
            raise ValueError(f"unknown contact {contact!r}")
        self.law, self.worlds, self.strands, self.size = law, worlds, strands, size
        self.contact, self.descends = contact, descends
        self.rng = torch.Generator().manual_seed(seed)
        b, t = worlds * strands, law.horizon
        self.flow = 0.2 + 0.02 * torch.rand(b, 5, t, size, size, generator=self.rng)
        self.flow = self.flow / self.flow.sum(1, keepdim=True)
        self.value = torch.zeros(b, t + 1, size, size)
        self.mass: Tensor | None = None
        height = torch.linspace(0, 1, t + 1)[1:].view(1, 1, -1, 1, 1)
        self.needed = law.quorum * (1 - law.trust * height)

    def viable(self, mass: Tensor) -> Tensor:
        """Soft quorum: chance that this much mass, [E, C, T, H, W], is enough."""
        return torch.sigmoid(self.law.sharpness * (mass + 0.5 - self.needed))

    def by_strand(self, field: Tensor) -> Tensor:
        return field.reshape(self.worlds, self.strands, *field.shape[1:])

    def others(self, future: Tensor, present: Tensor) -> Tensor:
        """Mass of the other strands as this strand believes it, [E, C, T, H, W]."""
        if self.contact == "none":
            return torch.zeros_like(future)
        field = present[:, :, None].expand_as(future) if self.contact == "frozen" else future
        rest = field.sum(1, keepdim=True) - field
        if self.contact == "otherworld":
            rest = torch.roll(rest, 1, 0)
        return rest

    def income(self, others: Tensor, own: Tensor) -> Tensor:
        """What a strand adds to an opening if ``own`` of it comes."""
        if self.contact == "none":
            return torch.ones_like(others)
        return self.viable(others + own) - self.viable(others)

    def think(self, bodies: Tensor, belief: Tensor, beyond: Tensor | None = None,
              own: Tensor | None = None) -> None:
        """Relax the tissue around the real ``bodies`` [E, C, H, W].

        ``belief`` [E, T, H, W] is the chance of an opening at each future cell,
        ``beyond`` [E, H, W] optional value waiting above the top of the tissue.
        """
        own = bodies.sum((2, 3)) if own is None else own
        own = own[:, :, None, None, None]
        ground = bodies.reshape(-1, 1, self.size, self.size)
        if self.mass is None:
            self.mass = ground.expand(-1, self.law.horizon + 1, -1, -1)
        for _ in range(self.law.sweeps):
            self._sweep(ground, bodies, belief[:, None], own, beyond)

    def _sweep(self, ground: Tensor, bodies: Tensor, belief: Tensor, own: Tensor,
               beyond: Tensor | None) -> None:
        law = self.law
        self.mass = torch.cat([ground, push(self.mass[:, :-1], self.flow)], 1)
        others = self.others(self.by_strand(self.mass[:, 1:]), bodies)
        here = self.by_strand(self.mass[:, 1:])
        mine = own + law.cohesion * (here - own)
        income = (belief * self.income(others, mine)).flatten(0, 1)
        gain = law.discount * pull(self.value[:, 1:])
        gain[:, 1:] -= law.move_cost
        gain, income = self.correct(gain, income, others)
        better = torch.softmax(gain / law.temperature, 1)
        carried = (better * gain).sum(1)
        top = torch.zeros_like(carried[:, :1])
        if beyond is not None:
            top = top + beyond.repeat_interleave(self.strands, 0)[:, None]
        self.value = torch.cat([carried, top], 1) + torch.cat(
            [torch.zeros_like(top), income], 1)
        awake = torch.rand(self.flow.shape[0], 1, 1, 1, 1, generator=self.rng) < law.awake
        self.flow = self.flow + law.rate * awake * (better - self.flow)

    def correct(self, gain: Tensor, income: Tensor, others: Tensor) -> tuple[Tensor, Tensor]:
        """Place for the learned part of the rule. The hand-written rule adds nothing."""
        return gain, income

    def flow_at(self, pos: Tensor, labels: Tensor) -> Tensor:
        """Move probabilities of each body from its strand's flow at slice 0, [E, N, 5]."""
        e, n = pos.shape
        strand = torch.arange(e)[:, None] * self.strands + labels
        return self.flow[strand, :, 0, pos // self.size, pos % self.size]

    def descend(self) -> None:
        """One tick has passed: what was imagined for tau is now imagined for tau - 1."""
        if not self.descends:
            return
        blank = torch.full_like(self.flow[:, :, :1], 0.2)
        self.flow = torch.cat([self.flow[:, :, 1:], blank], 2)
        self.value = torch.cat([self.value[:, 1:], torch.zeros_like(self.value[:, :1])], 1)
        self.mass = torch.cat([self.mass[:, 1:], self.mass[:, -1:]], 1)
