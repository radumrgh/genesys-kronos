"""Strong simple controls: fixed teams with a script and instant global communication."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .world import MOVES, View


@dataclass(frozen=True)
class Script:
    teams: int = 2
    choice: str = "earliest"  # or "nearest"
    scout: str = "team"  # who walks to sites with an unknown schedule: "nobody", an idle
    # "team" as one, or also "spare" bodies that a busy team can do without
    compact: bool = True  # teams are neighbours at the start, not a random draw


class ScriptedTeams:
    """Each team walks to an opening that a quorum of it can reach and no team has claimed.

    It sees the same view as the tissue, but every team knows all of it at once, knows
    where every body is, and learns every claim immediately.
    """

    def __init__(self, script: Script, pos: Tensor, size: int, quorum: int):
        self.script, self.size, self.quorum = script, size, quorum
        self.time = 0
        e, n = pos.shape
        order = torch.arange(n).expand(e, -1)
        if script.compact:
            order = ((pos // size // 4) * size + pos % size).argsort(dim=1, stable=True)
        rank = torch.empty_like(order).scatter_(1, order, torch.arange(n).expand(e, -1))
        self.team = rank * script.teams // n
        self.target: list[list[tuple[int, int] | None]] = [
            [None] * script.teams for _ in range(e)
        ]

    def _distance(self, cells: Tensor, goal: int) -> Tensor:
        size = self.size
        dy = (cells // size - goal // size) % size
        dx = (cells % size - goal % size) % size
        return torch.minimum(dy, size - dy) + torch.minimum(dx, size - dx)

    def act(self, pos: Tensor, view: View) -> Tensor:
        """One-hot move probabilities, [E, N, 5]."""
        e, n = pos.shape
        prob = torch.zeros(e, n, 5)
        known = view.known.flatten(2)
        unknown = view.unknown[:, 0].flatten(1)
        for w in range(e):
            events = [(self.time + 1 + tau, c) for tau, c in known[w].nonzero().tolist()]
            blank = unknown[w].nonzero()[:, 0].tolist()
            for team in range(self.script.teams):
                self._choose(w, team, pos[w], events)
            busy = {t[1] for t in self.target[w] if t is not None}
            for team in range(self.script.teams):
                mine = self.team[w] == team
                target = self.target[w][team]
                goal = target[1] if target else None
                if goal is None and self.script.scout != "nobody":
                    goal = self._nearest_blank(pos[w][mine], blank, busy)
                prob[w, mine] = self._toward(pos[w][mine], goal)
                if target and self.script.scout == "spare":
                    members = mine.nonzero()[:, 0]
                    order = self._distance(pos[w][members], goal).argsort(stable=True)
                    for body in members[order[self.quorum :]].tolist():
                        site = self._nearest_blank(pos[w][body : body + 1], blank, busy)
                        if site is not None:
                            prob[w, body] = self._toward(pos[w][body : body + 1], site)[0]
        self.time += 1
        return prob

    def _nearest_blank(self, cells: Tensor, blank: list[int], busy: set[int]) -> int | None:
        free = [c for c in blank if c not in busy]
        if not free:
            return None
        goal = min(free, key=lambda c: self._distance(cells, c).sum().item())
        busy.add(goal)
        return goal

    def _choose(self, w: int, team: int, pos: Tensor, events: list[tuple[int, int]]) -> None:
        current = self.target[w][team]
        if current is not None and current[0] > self.time:
            return
        self.target[w][team] = None
        claimed = {t for t in self.target[w] if t is not None}
        cells = pos[self.team[w] == team]
        best = None
        for when, cell in events:
            if (when, cell) in claimed:
                continue
            steps = self._distance(cells, cell)
            if (steps <= when - self.time).sum() < self.quorum:
                continue
            score = (when, 0) if self.script.choice == "earliest" else (steps.sum().item(), when)
            if best is None or score < best[0]:
                best = (score, (when, cell))
        if best is not None:
            self.target[w][team] = best[1]

    def _toward(self, cells: Tensor, goal: int | None) -> Tensor:
        move = torch.zeros(len(cells), 5)
        if goal is None:
            move[:, 0] = 1
            return move
        size = self.size
        steps = torch.stack([
            self._distance((cells // size + dy) % size * size + (cells % size + dx) % size, goal)
            for dy, dx in MOVES
        ], 1)
        return torch.nn.functional.one_hot(steps.argmin(1), 5).float()


def reshuffle(labels: Tensor, rng: torch.Generator) -> Tensor:
    """Bodies swap strands at random: plans stay, but nobody keeps following one."""
    order = torch.rand(labels.shape, generator=rng).argsort(1)
    return labels.gather(1, order)
