"""Independent review: stronger controls and changed worlds. Not part of the frozen claims.

- ``planner`` (against K7): one planner for all bodies, with the same view as the scripts.
  It looks at every subset of the openings it knows about and sends five suitable bodies to
  each, so teams form and dissolve as needed. It removes the two fixed teams.
- ``split_sites`` and ``one_claim`` (against the reading of K1): the uncoupled tissue plus the
  cheapest coordination that could replace contact. In the first, each strand owns a fixed
  half of the sites and nothing is ever communicated. In the second, a strand tells the
  strands after it which single opening it is going to next.
- worlds ``slip``, ``quorum``, ``phases``: moves fail now and then; an opening needs more
  bodies than one of the two strands has; or the two halves of the sites open in turns of 20
  ticks, which a fixed division of the sites cannot follow. ``told_`` arms know the slips.

    python -m kronos_lab.experiments.thick_present.review WORLD:ARM...
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import replace
from statistics import mean

import torch
from torch import Tensor

from . import arms, mechanism
from .controls import ScriptedTeams, reshuffle
from .mechanism import Law, Tissue
from .settings import SCRIPTS
from .tune import SEEDS, laws
from .world import MOVES, Spec, View, Worlds

FRESH_SEEDS = range(5000, 5008)


class Slippery(Worlds):
    """A world in which every intended move fails with a fixed chance, and in which only one
    half of the sites, a compact one, may open at a time (``phase`` ticks each)."""

    slip = 0.0

    def __init__(self, spec: Spec, seed: int, slip: float = 0.0, phase: int = 0):
        super().__init__(spec, seed)
        self.slip = slip
        if phase:
            opens = self.open_at.clone()
            for w in range(spec.worlds):
                cells = self.site[w].tolist()
                half = compact_half(cells, spec.size)
                for i, cell in enumerate(cells):
                    for start in range(0, opens.shape[2], phase):
                        if (start // phase) % 2 == (cell in half):
                            opens[w, i, start : start + phase] = False
            self._setup(spec, self.site, opens, self.pos, self._noise, self._births, self._age)

    def step(self, prob: Tensor) -> Tensor:
        stay = torch.zeros_like(prob)
        stay[..., 0] = prob.sum(-1)
        return super().step((1 - self.slip) * prob + self.slip * stay)


def compact_half(cells: list[int], size: int) -> tuple[int, ...]:
    """The smaller part of the split of the sites into two parts with the least spread."""
    def spread(group: tuple[int, ...]) -> int:
        rest = tuple(c for c in cells if c not in group)
        return sum(_torus(a, b, size) for part in (group, rest)
                   for a, b in itertools.combinations(part, 2))
    return min(itertools.combinations(sorted(cells), len(cells) // 2), key=spread)


def _torus(a: int, b: int, size: int) -> int:
    dy, dx = (a // size - b // size) % size, (a % size - b % size) % size
    return min(dy, size - dy) + min(dx, size - dx)


class Planner:
    """Replans every tick over all subsets of the known openings.

    The nearest bodies that can still make it go to an opening. A plan is worth the number of its openings, then
    agreement with the last plan, then little walking. ``patrol`` sends idle bodies to the
    site they are nearest to, one group per site, instead of leaving them where they are.
    """

    def __init__(self, size: int, quorum: int, spare: int = 0, patrol: bool = True):
        self.size, self.quorum, self.spare, self.patrol = size, quorum, spare, patrol
        self.time = 0
        self.last: dict[int, dict[int, tuple[int, int]]] = {}

    def act(self, pos: Tensor, view: View) -> Tensor:
        prob = torch.zeros(*pos.shape, 5)
        for w in range(pos.shape[0]):
            events = sorted((self.time + 1 + t, c)
                            for t, c in view.known[w].flatten(1).nonzero().tolist())
            blank = view.unknown[w, 0].flatten().nonzero()[:, 0].tolist()
            sites = view.sites[w].flatten().nonzero()[:, 0].tolist()
            cells = pos[w].tolist()
            duty = self._plan(w, cells, events)
            goals = {body: cell for body, (_, cell) in duty.items()}
            self._idle(cells, goals, blank, sites)
            for body, cell in enumerate(cells):
                prob[w, body, self._toward(cell, goals.get(body, cell))] = 1
        self.time += 1
        return prob

    def _plan(self, w: int, cells: list[int], events: list[tuple[int, int]]) -> dict:
        """First duty of every body under the best subset of openings."""
        before = self.last.get(w, {})
        best = None
        for subset in itertools.product((True, False), repeat=len(events)):
            chosen = [event for take, event in zip(subset, events, strict=True) if take]
            for foresight in (False, True):
                found = self._assign(cells, chosen, before, foresight)
                if found is None:
                    continue
                first, walked = found
                kept = sum(before.get(b) == duty for b, duty in first.items())
                score = (len(chosen), kept, -walked)
                if best is None or score > best[0]:
                    best = (score, first)
        self.last[w] = best[1]
        return best[1]

    def _assign(self, cells: list[int], chosen: list[tuple[int, int]], before: dict,
                foresight: bool) -> tuple[dict[int, tuple[int, int]], int] | None:
        """Send the nearest free bodies to each opening in turn, or None if too few can come.
        With ``foresight`` a body that is close to the next opening is spared for it."""
        place, free = list(cells), [self.time] * len(cells)
        first: dict[int, tuple[int, int]] = {}
        walked = 0
        for i, (when, cell) in enumerate(chosen):
            later = chosen[i + 1][1] if foresight and i + 1 < len(chosen) else None
            able = []
            for b, here in enumerate(place):
                d = _torus(here, cell, self.size)
                if d <= when - free[b]:
                    spared = 0 if later is None else _torus(here, later, self.size)
                    able.append((d - spared, before.get(b) != (when, cell), b, d))
            if len(able) < self.quorum:
                return None
            for _, _, b, d in sorted(able)[: self.quorum + self.spare]:
                place[b], free[b], walked = cell, when, walked + d
                first.setdefault(b, (when, cell))
        return first, walked

    def _idle(self, cells: list[int], goals: dict[int, int], blank: list[int],
              sites: list[int]) -> None:
        idle = [b for b in range(len(cells)) if b not in goals]
        for site in blank:  # one reader for each site whose sign nobody has read
            if idle:
                reader = min(idle, key=lambda b: _torus(cells[b], site, self.size))
                idle.remove(reader)
                goals[reader] = site
        if self.patrol:
            for body in idle:
                goals[body] = min(sites, key=lambda s: _torus(cells[body], s, self.size))

    def _toward(self, cell: int, goal: int) -> int:
        y, x = divmod(cell, self.size)
        steps = [_torus((y + dy) % self.size * self.size + (x + dx) % self.size, goal, self.size)
                 for dy, dx in MOVES]
        return steps.index(min(steps))


class CheapTalk(Tissue):
    """Strands that never see each other's imagined mass, only a mask over the openings."""

    def __init__(self, *args, talk: str, sites: Tensor):
        super().__init__(*args)
        self.talk = talk
        self.claims: list[dict[int, tuple[int, int]]] = [{} for _ in range(self.worlds)]
        self.time = 0
        self.owned = torch.ones(self.worlds, self.strands, self.size, self.size)
        if talk == "split_sites":
            for w in range(self.worlds):
                cells = sites[w].flatten().nonzero()[:, 0].tolist()
                mine = compact_half(cells, self.size)
                for cell in cells:
                    y, x = divmod(cell, self.size)
                    self.owned[w, int(cell in mine), y, x] = 0

    def listen(self, belief: Tensor) -> None:
        """Set the mask for this tick from who owns what, or from what was announced."""
        t = self.law.horizon
        self.mask = self.owned[:, :, None].expand(-1, -1, t, -1, -1).clone()
        if self.talk == "one_claim" and self.mass is not None:
            imagined = self.by_strand(self.mass[:, 1:])
            for w in range(self.worlds):
                known = belief[w].nonzero().tolist()  # earliest first
                taken: set[tuple[int, int]] = set()
                for c in range(self.strands):
                    for when, cell in taken:
                        y, x = divmod(cell, self.size)
                        self.mask[w, c, when - self.time - 1, y, x] = 0
                    claim = self.claims[w].get(c)
                    if claim is None or claim[0] <= self.time:
                        options = [(self.time + 1 + k, y * self.size + x) for k, y, x in known
                                   if imagined[w, c, k, y, x] >= 0.5 * self.law.quorum]
                        claim = next((o for o in options if o not in taken), None)
                    if claim is not None:
                        self.claims[w][c] = claim
                        taken.add(claim)
                    else:
                        self.claims[w].pop(c, None)
        self.time += 1

    def others(self, future: Tensor, present: Tensor) -> Tensor:
        return torch.zeros_like(future)

    def income(self, others: Tensor, own: Tensor) -> Tensor:
        return self.viable(own) * self.mask


def run_talk(talk: str, law: Law, spec: Spec, seed: int, **change) -> Worlds:
    law = replace(law, quorum=spec.quorum)
    world = Slippery(spec, seed, **change)
    labels = arms.even_labels(spec, 2)
    view = world.observe(law.horizon)
    tissue = CheapTalk(law, spec.worlds, 2, spec.size, seed, talk=talk, sites=view.sites)
    for _ in range(spec.ticks):
        view = world.observe(law.horizon)
        tissue.listen(view.known)
        tissue.think(world.bodies(labels, 2), view.known + law.prior * view.unknown)
        world.step(tissue.flow_at(world.pos, labels))
        tissue.descend()
    return world


def run_planner(setting: dict, spec: Spec, seed: int, **change) -> Worlds:
    world = Slippery(spec, seed, **change)
    mind = Planner(spec.size, spec.quorum, **setting)
    for _ in range(spec.ticks):
        world.step(mind.act(world.pos, world.observe(12)))
    return world


def run_script(spec: Spec, seed: int, teams: int = 2, **change) -> Worlds:
    world = Slippery(spec, seed, **change)
    script = replace(SCRIPTS["known"], teams=teams)
    mind = ScriptedTeams(script, world.pos, spec.size, spec.quorum)
    for _ in range(spec.ticks):
        world.step(mind.act(world.pos, world.observe(12)))
    return world


def run_build(build: arms.Build, law: Law, spec: Spec, seed: int, **change) -> Worlds:
    """``arms.run_tissue`` in a world where moves may fail."""
    law = replace(law, horizon=build.horizon, sweeps=build.sweeps, quorum=spec.quorum)
    world = Slippery(spec, seed, **change)
    labels = arms.even_labels(spec, build.strands)
    tissue = Tissue(law, spec.worlds, build.strands, spec.size, seed, build.contact,
                    build.descends)
    shuffler = torch.Generator().manual_seed(seed)
    for _ in range(spec.ticks):
        if build.reshuffled:
            labels = reshuffle(labels, shuffler)
        view = world.observe(law.horizon)
        tissue.think(world.bodies(labels, build.strands), view.known + law.prior * view.unknown)
        world.step(tissue.flow_at(world.pos, labels))
        tissue.descend()
    return world


@contextmanager
def told_about(slip: float):
    """The tissue's own law of motion includes the slips, so what it imagines is honest."""
    push, pull = mechanism.push, mechanism.pull
    mechanism.push = lambda mass, flow: (1 - slip) * push(mass, flow) + slip * mass
    mechanism.pull = lambda value: (1 - slip) * pull(value) + slip * value[:, None]
    try:
        yield
    finally:
        mechanism.push, mechanism.pull = push, pull


def run_told(build: arms.Build, law: Law, spec: Spec, seed: int, **change) -> Worlds:
    with told_about(change["slip"]):
        return run_build(build, law, spec, seed, **change)


PLANNERS = [{"spare": s, "patrol": p} for s in (0, 1, 2) for p in (True, False)]
WORLDS = {
    "known": (arms.KNOWN, {}),
    "hidden": (arms.HIDDEN, {}),
    "slip": (arms.KNOWN, {"slip": 0.2}),
    "phases": (arms.KNOWN, {"phase": 20}),
    "quorum": (replace(arms.KNOWN, quorum=7), {}),
}


def contest(name: str) -> tuple[list, Callable]:
    """``world:arm`` to the settings it may try and how to run one of them."""
    where, arm = name.split(":")
    spec, change = WORLDS[where]
    if arm == "planner":
        return PLANNERS, lambda s, seed: run_planner(s, spec, seed, **change)
    if arm == "script":
        return [1, 2], lambda s, seed: run_script(spec, seed, s, **change)
    if arm in ("split_sites", "one_claim"):
        return laws(), lambda s, seed: run_talk(arm, s, spec, seed, **change)
    if arm.startswith("told_"):
        build = arms.KNOWN_BUILDS[arm.removeprefix("told_")]
        return laws(), lambda s, seed: run_told(build, s, spec, seed, **change)
    build = arms.Build(strands=4) if arm == "four_strands" else arms.KNOWN_BUILDS[arm]
    return laws(), lambda s, seed: run_build(build, s, spec, seed, **change)


@torch.no_grad()
def tune_and_test(name: str) -> dict:
    """The builder's budget: every setting on three tuning seeds, the best on fresh ones."""
    started = time.process_time()
    settings, play = contest(name)
    table = [(mean(play(s, seed).harvest().mean().item() for seed in SEEDS), i)
             for i, s in enumerate(settings)]
    best = max(table)[1]
    fresh = [play(settings[best], seed).harvest().mean().item() for seed in FRESH_SEEDS]
    return {"name": name, "tuned": round(max(table)[0], 4), "setting": repr(settings[best]),
            "fresh": fresh, "mean": round(mean(fresh), 4),
            "cpu": round(time.process_time() - started)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", help="world:arm, for example known:planner")
    for name in parser.parse_args().names:
        print(json.dumps(tune_and_test(name)), flush=True)


if __name__ == "__main__":
    main()
