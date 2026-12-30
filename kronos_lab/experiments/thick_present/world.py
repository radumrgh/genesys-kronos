"""Quorum openings on a torus: being early, being together and splitting up all matter.

Each site opens for one tick at a time. An opening pays only if at least ``quorum``
bodies stand on it at that tick. All randomness of the world (sites, schedule, starts,
action noise, births) is drawn from the seed before any arm acts, so arms differ only
in the move probabilities they return.

What can be known about the future depends on ``signs``:
- "all": every opening inside the horizon is known everywhere;
- "near": a site carries a sign with its next opening. The sign is read when a body is
  within one cell, and what was read stays written at that place;
- "none": the schedule is never given. A body within one cell sees whether the site is
  open now.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

MOVES = ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))  # stay, east, west, south, north
NEVER = 10**6
LOOKAHEAD = 40  # openings are drawn this far beyond the last tick


@dataclass(frozen=True)
class Spec:
    worlds: int = 8
    size: int = 12
    sites: int = 5
    mass: int = 12
    quorum: int = 5
    ticks: int = 80
    gap: tuple[int, int] = (10, 16)  # ticks between openings, both ends included
    signs: str = "all"
    periodic: bool = False  # each site keeps one gap for ever
    lifespan: int | None = None  # bodies die at this age and are replaced elsewhere


@dataclass(frozen=True)
class View:
    """What every arm is given. Time index 0 of ``known`` is one tick ahead."""

    known: Tensor  # [E, T, H, W] 1 where an opening is known
    unknown: Tensor  # [E, T, H, W] 1 at sites, at times nothing is known about
    sites: Tensor  # [E, H, W]
    witnessed: Tensor  # [E, H, W] sites with a body within one cell now
    open_now: Tensor  # [E, H, W] openings among the witnessed sites now


class Worlds:
    """A batch of independent worlds and the bodies in them."""

    def __init__(self, spec: Spec, seed: int):
        rng = torch.Generator().manual_seed(seed)
        e, n, length = spec.worlds, spec.mass, spec.ticks + LOOKAHEAD
        cells = spec.size**2
        site = torch.stack([torch.randperm(cells, generator=rng)[: spec.sites] for _ in range(e)])
        low, high = spec.gap
        gaps = torch.randint(low, high + 1, (e, spec.sites, length), generator=rng)
        if spec.periodic:
            gaps = gaps[:, :, :1].expand(-1, -1, length)
        first = torch.randint(3, high + 1, (e, spec.sites, 1), generator=rng)
        times = torch.cat([first, first + gaps.cumsum(-1)], -1)
        open_at = torch.zeros(e, spec.sites, length + int(times.max()) + 1, dtype=torch.bool)
        open_at.scatter_(2, times, True)
        self._setup(
            spec,
            site,
            open_at[:, :, :length],
            torch.randint(cells, (e, n), generator=rng),
            torch.rand(spec.ticks, e, n, generator=rng),
            torch.randint(cells, (spec.ticks, e, n), generator=rng),
            torch.randint(0, spec.lifespan or 1, (e, n), generator=rng),
        )

    def _setup(self, spec, site, open_at, start, noise, births, age) -> None:
        self.spec, self.site, self.open_at = spec, site, open_at
        self.pos, self._noise, self._births, self._age = start.clone(), noise, births, age
        self.time = 0
        self.log: list[Tensor] = []  # harvested openings per tick, [E]
        length = open_at.shape[2]
        # next_open[e, s, t]: time of the first opening strictly after t
        self.next_open = torch.full((*site.shape, length), NEVER)
        upcoming = torch.full(site.shape, NEVER)
        for t in range(length - 1, -1, -1):
            self.next_open[:, :, t] = upcoming
            upcoming = torch.where(open_at[:, :, t], t, upcoming)
        self._known_until = torch.zeros_like(site)
        self._newborn = torch.zeros_like(start, dtype=torch.bool)
        self._sites = self.paint(torch.ones(site.shape))
        self._look()

    def paint(self, per_site: Tensor) -> Tensor:
        """[E, S, ...] values at sites -> [E, ..., H, W] field."""
        e, s = self.site.shape
        size = self.spec.size
        extra = per_site.shape[2:]
        field = torch.zeros(e, size * size, *extra)
        index = self.site.view(e, s, *[1] * len(extra)).expand(e, s, *extra)
        field.scatter_(1, index, per_site)
        return field.movedim(1, -1).reshape(e, *extra, size, size)

    def _look(self) -> None:
        size = self.spec.size
        site, pos = self.site[:, :, None], self.pos[:, None, :]
        dy = (site // size - pos // size).abs()
        dx = (site % size - pos % size).abs()
        near = (torch.minimum(dy, size - dy) <= 1) & (torch.minimum(dx, size - dx) <= 1)
        self._near_by, self._near = near, near.any(2)
        upcoming = self.next_open[:, :, self.time]
        self._known_until = torch.where(self._near, upcoming, self._known_until)

    def observe(self, horizon: int) -> View:
        t, signs = self.time, self.spec.signs
        ahead = torch.arange(t + 1, t + 1 + horizon)
        opens = self.open_at[:, :, t + 1 : t + 1 + horizon]
        if signs == "all":
            known, unknown = opens, torch.zeros_like(opens)
        elif signs == "near":
            readable = ahead[None, None] <= self._known_until[:, :, None]
            known, unknown = opens & readable, ~readable
        else:
            known, unknown = torch.zeros_like(opens), torch.ones_like(opens)
        return View(
            self.paint(known.float()),
            self.paint(unknown.float()),
            self._sites,
            self.paint(self._near.float()),
            self.paint((self._near & self.open_at[:, :, t]).float()),
        )

    def witnesses(self) -> Tensor:
        """[E, S, N] which bodies are seeing which site open now."""
        return self._near_by & self.open_at[:, :, self.time][:, :, None]

    def newborn(self) -> Tensor:
        """[E, N] bodies that died this tick and were replaced."""
        return self._newborn

    def bodies(self, labels: Tensor, strands: int) -> Tensor:
        """Real mass as a field per strand, [E, C, H, W]."""
        e, size = self.spec.worlds, self.spec.size
        flat = torch.zeros(e, strands * size * size)
        flat.scatter_add_(1, labels * size * size + self.pos, torch.ones(self.pos.shape))
        return flat.view(e, strands, size, size)

    def step(self, prob: Tensor) -> Tensor:
        """Every body samples one move from its probabilities, [E, N, 5]."""
        size = self.spec.size
        edges = prob.cumsum(-1)
        draw = self._noise[self.time][..., None] * edges[..., -1:]
        move = (draw >= edges).sum(-1).clamp(max=4)
        shift = torch.tensor(MOVES)[move]
        self.pos = (self.pos // size + shift[..., 0]) % size * size + (
            self.pos % size + shift[..., 1]
        ) % size
        self.time += 1
        here = (self.site[:, :, None] == self.pos[:, None, :]).sum(2)
        fed = ((here >= self.spec.quorum) & self.open_at[:, :, self.time]).sum(1)
        self.log.append(fed)
        self._look()
        if self.spec.lifespan is not None:
            self._age = self._age + 1
            dead = self._age >= self.spec.lifespan
            self.pos = torch.where(dead, self._births[self.time - 1], self.pos)
            self._age = torch.where(dead, 0, self._age)
            self._newborn = dead
        return move

    def harvest(self, since: int = 0) -> Tensor:
        """Fraction of the openings after tick ``since`` that were harvested, per world."""
        opened = self.open_at[:, :, since + 1 : self.time + 1].sum((1, 2))
        return torch.stack(self.log[since:]).sum(0) / opened.clamp(min=1)


def bench(
    spec: Spec,
    sites: Sequence[tuple[int, int]],
    openings: Sequence[tuple[int, int, int]],
    start: Sequence[tuple[int, int]],
    seed: int = 0,
) -> Worlds:
    """Copies of one hand-built world, for cases with a known answer."""
    world = Worlds.__new__(Worlds)
    rng = torch.Generator().manual_seed(seed)
    e, size = spec.worlds, spec.size
    site = torch.tensor([y * size + x for y, x in sites]).expand(e, -1)
    open_at = torch.zeros(e, len(sites), spec.ticks + LOOKAHEAD, dtype=torch.bool)
    for t, y, x in openings:
        open_at[:, list(sites).index((y, x)), t] = True
    pos = torch.tensor([y * size + x for y, x in start]).expand(e, -1)
    noise = torch.rand(spec.ticks, *pos.shape, generator=rng)
    world._setup(spec, site, open_at, pos, noise, pos.expand(spec.ticks, -1, -1),
                 torch.zeros_like(pos))
    return world
