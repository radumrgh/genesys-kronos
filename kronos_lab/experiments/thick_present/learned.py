"""The learned part of the rule, and the flat network that could make it pointless.

``LearnedTissue`` adds the output of one small convolutional rule, shared by all cells,
slices, strands and worlds, to every sweep of the hand-written law. It starts at zero,
so training starts from the hand rule.

``FlatAutomaton`` is the dangerous control: the same rule network with the same weights
count, state size, inputs and sweeps, but its third axis is a stack of ordinary hidden
layers. No mass climbs it, no value descends it, and nothing shifts when time passes.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .mechanism import Law, Tissue
from .world import View

HIDDEN = 8
INPUTS = 14 + HIDDEN
OUTPUTS = 6 + HIDDEN


class Rule(nn.Module):
    """One local update: a site reads itself and its six neighbours in space and imagined
    time, and writes corrections. About 5,500 weights, the same in every place."""

    def __init__(self, width: int = 32, zero: bool = True, seed: int = 0):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.read = nn.Parameter(torch.randn(width, 7 * INPUTS, generator=rng) / 7)
        self.offset = nn.Parameter(torch.rand(width, 1, generator=rng) - 0.5)
        write = torch.zeros(OUTPUTS, width) if zero else (
            torch.randn(OUTPUTS, width, generator=rng) / width**0.5)
        self.write = nn.Parameter(write)
        self.bias = nn.Parameter(torch.zeros(OUTPUTS, 1))

    def forward(self, x: Tensor) -> Tensor:
        edge = torch.zeros_like(x[:, :, :1])
        around = torch.cat([
            x,
            torch.cat([edge, x[:, :, :-1]], 2),
            torch.cat([x[:, :, 1:], edge], 2),
            *(torch.roll(x, shift, axis) for axis in (-1, -2) for shift in (1, -1)),
        ], 1)
        features = F.relu(self.read @ around.flatten(2) + self.offset)
        return (self.write @ features + self.bias).view(x.shape[0], OUTPUTS, *x.shape[2:])


def senses(view: View, strands: int) -> Tensor:
    """Five input channels every learned arm gets, [B, 5, T, H, W]."""
    e, t, h, w = view.known.shape
    height = torch.linspace(0, 1, t).view(1, t, 1, 1).expand(e, t, h, w)
    soon = (view.known * 0.9 ** torch.arange(t).view(1, t, 1, 1)).sum(1, keepdim=True)
    fields = [view.known, view.unknown, view.sites[:, None].expand(e, t, h, w), height,
              soon.expand(e, t, h, w)]
    return torch.stack(fields, 1).repeat_interleave(strands, 0)


class LearnedTissue(Tissue):
    def __init__(self, law: Law, worlds: int, strands: int, size: int, seed: int,
                 rule: Rule, contact: str = "future"):
        super().__init__(law, worlds, strands, size, seed, contact)
        self.rule = rule
        self.hidden = torch.zeros(worlds * strands, HIDDEN, law.horizon, size, size)

    def attend(self, bodies: Tensor, view: View) -> None:
        self._senses = senses(view, self.strands)
        rest = bodies.sum(1, keepdim=True) - bodies
        self._rest = rest.reshape(-1, 1, 1, self.size, self.size).expand(
            -1, 1, self.law.horizon, -1, -1)
        self.think(bodies, view.known + self.law.prior * view.unknown)

    def correct(self, gain: Tensor, income: Tensor, others: Tensor) -> tuple[Tensor, Tensor]:
        q = self.law.quorum
        x = torch.cat([
            self.flow, self.mass[:, None, :-1] / q, others.flatten(0, 1)[:, None] / q,
            self.value[:, None, 1:], self._rest / q, self._senses, self.hidden,
        ], 1)
        out = self.rule(x)
        self.hidden = self.hidden + 0.5 * (torch.tanh(out[:, 6:]) - self.hidden)
        return gain + 0.1 * out[:, :5], income + 0.1 * out[:, 5]

    def descend(self) -> None:
        super().descend()
        blank = torch.zeros_like(self.hidden[:, :, :1])
        self.hidden = torch.cat([self.hidden[:, :, 1:], blank], 2)

    def detach(self) -> None:
        for name in ("flow", "value", "mass", "hidden"):
            setattr(self, name, getattr(self, name).detach())


class FlatAutomaton:
    """A recurrent neural cellular automaton with the tissue's state shape and compute."""

    def __init__(self, law: Law, worlds: int, strands: int, size: int, rule: Rule):
        self.law, self.worlds, self.strands, self.size = law, worlds, strands, size
        self.rule = rule
        shape = (law.horizon, size, size)
        self.logits = torch.zeros(worlds * strands, 5, *shape)
        self.signal = torch.zeros(worlds * strands, *shape)  # the only thing others can read
        self.hidden = torch.zeros(worlds * strands, HIDDEN, *shape)

    def attend(self, bodies: Tensor, view: View) -> None:
        q, t = self.law.quorum, self.law.horizon
        seen = senses(view, self.strands)
        rest = bodies.sum(1, keepdim=True) - bodies
        own, rest = (
            f.reshape(-1, 1, 1, self.size, self.size).expand(-1, 1, t, -1, -1) / q
            for f in (bodies, rest)
        )
        for _ in range(self.law.sweeps):
            by_strand = self.signal.view(self.worlds, self.strands, t, self.size, self.size)
            heard = (by_strand.sum(1, keepdim=True) - by_strand).flatten(0, 1)
            x = torch.cat([
                torch.softmax(self.logits, 1), own, heard[:, None], self.signal[:, None],
                rest, seen, self.hidden,
            ], 1)
            out = self.rule(x)
            self.logits = self.logits + 0.5 * (5 * out[:, :5] - self.logits)
            self.signal = self.signal + 0.5 * (torch.tanh(out[:, 5]) - self.signal)
            self.hidden = self.hidden + 0.5 * (torch.tanh(out[:, 6:]) - self.hidden)

    @property
    def flow(self) -> Tensor:
        return torch.softmax(self.logits[:, :, :1], 1)

    flow_at = Tissue.flow_at

    def descend(self) -> None:
        """Nothing: the layers of a plain network do not mean different times."""

    def detach(self) -> None:
        for name in ("logits", "signal", "hidden"):
            setattr(self, name, getattr(self, name).detach())
