"""The known lie: a drum made of noise the bodies already have.

``Listener`` holds the culture's shared weights: a recurrent belief that hears the
field, a private hint and the drum, and the learned synchrony r of the drum
itself. Both learn from energy growth alone, by gradient through the closed loop.

``readout_gain`` is the same idea as one line of arithmetic: how much of
yesterday's known lie is still there today.

Seeds are trained side by side for speed. Each has its own weights, its own random
numbers and its own gradient, so a block gives what separate runs would give.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from kronos_lab.experiments.known_lie.world import BIN, Culture, Seen, draw, live

INPUTS = 6
VILLAGES = 24  # villages per training step
TICKS = 96


class Listener(nn.Module):
    """One GRU per seed, shared by all learners of that seed."""

    def __init__(self, seeds: Sequence[int], hidden: int, ticks: int = TICKS) -> None:
        super().__init__()
        gens = [torch.Generator().manual_seed(7_919 * (seed + 1)) for seed in seeds]

        def weights(rows: int, columns: int, scale: float = 1.0) -> nn.Parameter:
            std = scale / rows**0.5
            parts = [std * torch.randn(rows, columns, generator=g) for g in gens]
            return nn.Parameter(torch.stack(parts))

        def zeros(columns: int) -> nn.Parameter:
            return nn.Parameter(torch.zeros(len(gens), 1, columns))

        self.hidden = hidden
        self.w_in, self.w_back, self.b = (
            weights(INPUTS, 3 * hidden),
            weights(hidden, 3 * hidden),
            zeros(3 * hidden),
        )
        self.w_now = weights(INPUTS, hidden)
        self.w_mix, self.b_mix = weights(2 * hidden, hidden), zeros(hidden)
        self.w_out, self.b_out = weights(hidden, 2, scale=0.1), zeros(2)
        self.drum = nn.Parameter(torch.full((len(gens), -(-ticks // BIN)), 0.5))
        self.state: Tensor | None = None

    def synchrony(self) -> Tensor:
        """r in (0, 1) per seed and bin, one half at birth."""
        return torch.sigmoid(8 * self.drum - 4)

    def think(self, t: int, seen: Seen) -> tuple[Tensor, Tensor]:
        shape = seen.field.shape
        told = (seen.gain, seen.was_told, seen.outcome)
        o = torch.stack((seen.field / 3, seen.private, seen.key, *told), -1)
        o = o.reshape(shape[0], -1, INPUTS)
        if t == 0:
            self.state = torch.zeros(shape[0], o.shape[1], self.hidden)
        h = self.state
        back = torch.bmm(h, self.w_back)
        gates, new = torch.baddbmm(self.b, o, self.w_in).split(
            (2 * self.hidden, self.hidden), -1
        )
        gates = torch.sigmoid(gates + back[..., : 2 * self.hidden])
        reset, keep = gates.split(self.hidden, -1)
        new = torch.tanh(new + reset * back[..., 2 * self.hidden :])
        self.state = h = torch.lerp(new, h, keep)
        both = torch.cat((h, torch.tanh(torch.bmm(o, self.w_now))), -1)
        out = torch.tanh(torch.baddbmm(self.b_mix, both, self.w_mix))
        out = torch.baddbmm(self.b_out, out, self.w_out)
        belief = out[..., 0].reshape(shape).clamp(-5, 5)
        return belief, out[..., 1].reshape(shape).clamp(-6, 3)


@dataclass(frozen=True)
class Schooling:
    hidden: int = 24
    steps: int = 300
    rate: float = 8e-3
    drum_rate: float = 2.5  # times the rate of the other weights, as the inventor had
    villages: int = VILLAGES
    ticks: int = TICKS


def train(
    world: str,
    seeds: Sequence[int],
    culture_of: Callable[[Listener], Culture],
    plan: Schooling,
) -> Listener:
    """Raise the energy growth of the village, costs included. No other signal."""
    net = Listener(seeds, plan.hidden, plan.ticks)
    minds = [p for name, p in net.named_parameters() if name != "drum"]
    groups = [{"params": minds}, {"params": [net.drum]}]
    peaks = [plan.rate, plan.rate * plan.drum_rate]
    optimiser = torch.optim.Adam(groups, lr=plan.rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, peaks, total_steps=plan.steps, pct_start=0.15
    )
    for step in range(plan.steps):
        season = draw(world, seeds, plan.villages, plan.ticks, stream=10 + step)
        growth = live(season, net, culture_of(net)).growth.mean((1, 2))
        optimiser.zero_grad()
        (-growth.sum()).backward()
        _clip_each_seed(net)
        optimiser.step()
        schedule.step()
    return net


def _clip_each_seed(net: nn.Module, limit: float = 1.0) -> None:
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    norm = torch.stack([g.flatten(1).square().sum(1) for g in grads]).sum(0).sqrt()
    scale = (limit / (norm + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(scale.view(-1, *[1] * (g.dim() - 1)))


def readout_gain(fields: Tensor, keys: Tensor) -> Tensor:
    """Estimate the echo from what each body saw, time first.

    ``fields[t]`` shows the tick in which the lie ``keys[t]`` was told. The lie
    knows nothing about the world, so world stickiness cannot bias the ratio.
    """
    told = (fields * keys).sum(0)
    returned = (fields[1:] * keys[:-1]).sum(0)
    return returned / told
