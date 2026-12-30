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

from kronos_lab.experiments.known_lie.world import (
    BIN,
    LEARNERS,
    SHARE,
    Culture,
    Seen,
    draw,
    live,
)

INPUTS = 6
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
        known = (seen.private, seen.key, seen.gain, seen.was_told, seen.outcome)
        o = torch.stack((seen.field / 3, *known), -1).flatten(1, 2)
        if t == 0:
            self.state = torch.zeros(*o.shape[:2], self.hidden)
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

    def whole_season(
        self, field: Tensor, gain: Tensor, push: Tensor, sight: Tensor, seen: Seen
    ) -> tuple[Tensor, Tensor, Tensor]:
        """``think`` for every tick of a season, with the village in the loop."""
        columns = (seen.private, seen.key, seen.gain, seen.was_told, seen.outcome)
        inputs = torch.stack((sight / 3, *columns), -1).transpose(1, 2).flatten(2, 3)
        weights = (self.w_in, self.w_back, self.b, self.w_now)
        weights += (self.w_mix, self.b_mix, self.w_out, self.b_out)
        out, fields = _ClosedLoop.apply(inputs, push, field, gain, *weights)
        return out[..., 0].clamp(-5, 5), out[..., 1].clamp(-6, 3), fields


class _ClosedLoop(torch.autograd.Function):
    """Minds and field together, tick by tick, as one node of the graph.

    Same arithmetic as ``Listener.think`` inside ``world.live``. Autograd would
    spend most of its time on bookkeeping for a hundred small steps.
    """

    @staticmethod
    def forward(ctx, inputs, push, field, gain, *weights):
        w_in, w_back, b, w_now, w_mix, b_mix, w_out, b_out = weights
        seeds, ticks, bodies, _ = inputs.shape
        villages, hidden = bodies // LEARNERS, w_back.shape[1]
        from_input = torch.empty(seeds, bodies, 3 * hidden)
        h = torch.zeros(seeds, bodies, hidden)
        tape, outs, fields = [], [], []
        for t in range(ticks):
            o = inputs[:, t].clone()
            o[..., 0] += field.repeat_interleave(LEARNERS, 1) / 3
            torch.baddbmm(b, o, w_in, out=from_input)
            before, back = h, torch.bmm(h, w_back)
            gates = (from_input[..., : 2 * hidden] + back[..., : 2 * hidden]).sigmoid_()
            reset, keep = gates[..., :hidden], gates[..., hidden:]
            echo = back[..., 2 * hidden :]
            new = torch.addcmul(from_input[..., 2 * hidden :], reset, echo).tanh_()
            change = h - new
            h = torch.addcmul(new, keep, change)
            now = torch.bmm(o, w_now).tanh_()
            both = torch.cat((h, now), -1)
            mix = torch.baddbmm(b_mix, both, w_mix).tanh_()
            out = torch.baddbmm(b_out, mix, w_out)
            belief = out[..., 0].clamp(-5, 5).view(seeds, villages, LEARNERS)
            field = gain[..., t] * field + push[..., t] + SHARE * belief.mean(-1)
            tape.append((o, before, gates, echo, new, change, now, both, mix))
            outs.append(out)
            fields.append(field)
        ctx.tape, ctx.gain, ctx.weights = tape, gain, weights
        outs = torch.stack(outs, 1)
        ctx.free = outs[..., 0].abs() < 5  # where the belief is not clamped
        shape = (seeds, ticks, villages, LEARNERS, 2)
        fields = torch.stack(fields, -1)
        ctx.mark_non_differentiable(fields)
        return outs.view(shape).transpose(1, 2), fields

    @staticmethod
    def backward(ctx, d_outs, _):
        w_in, w_back, _, w_now, w_mix, _, w_out, _ = ctx.weights
        d_weights = [torch.zeros_like(w) for w in ctx.weights]
        in_t, back_t, now_t, mix_t, out_t = (
            w.transpose(1, 2) for w in (w_in, w_back, w_now, w_mix, w_out)
        )
        seeds, villages, ticks, _, _ = d_outs.shape
        bodies, hidden = villages * LEARNERS, w_back.shape[1]
        d_outs = d_outs.transpose(1, 2).reshape(seeds, ticks, bodies, 2).clone()
        d_field = torch.zeros(seeds, villages)
        d_h = torch.zeros(seeds, bodies, hidden)
        d_inputs, d_push = torch.empty(seeds, ticks, bodies, INPUTS), []
        for t in reversed(range(ticks)):
            o, before, gates, echo, new, change, now, both, mix = ctx.tape.pop()
            d_push.append(d_field)
            pull = (SHARE / LEARNERS * d_field).repeat_interleave(LEARNERS, 1)
            d_out = d_outs[:, t]
            d_out[..., 0] += pull * ctx.free[:, t]
            d_mix = torch.bmm(d_out, out_t).mul_(1 - mix * mix)
            d_both = torch.bmm(d_mix, mix_t)
            d_now = d_both[..., hidden:] * (1 - now * now)
            d_h = d_h + d_both[..., :hidden]
            reset, keep = gates[..., :hidden], gates[..., hidden:]
            d_new = d_h * (1 - keep) * (1 - new * new)
            d_gates = torch.cat((d_new * echo, d_h * change), -1)
            d_gates.mul_(gates * (1 - gates))
            d_cell = torch.cat((d_gates, d_new), -1)
            d_back = torch.cat((d_gates, d_new * reset), -1)
            d_h = torch.baddbmm(d_h * keep, d_back, back_t)
            d_o = torch.baddbmm(torch.bmm(d_cell, in_t), d_now, now_t)
            d_inputs[:, t] = d_o
            shown = d_o[..., 0].view(seeds, villages, LEARNERS).sum(-1) / 3
            d_field = ctx.gain[..., t] * d_field + shown
            causes = (o, before, None, o, both, None, mix, None)
            effects = (d_cell, d_back, d_cell, d_now, d_mix, d_mix, d_out, d_out)
            for total, cause, effect in zip(d_weights, causes, effects, strict=True):
                if cause is None:
                    total += effect.sum(1, keepdim=True)
                else:
                    total.baddbmm_(cause.transpose(1, 2), effect)
        d_push = torch.stack(d_push[::-1], -1)
        return d_inputs, d_push, None, None, *d_weights


@dataclass(frozen=True)
class Schooling:
    hidden: int = 16
    steps: int = 500
    rate: float = 3.2e-2
    villages: int = 48  # new villages per step
    ticks: int = TICKS


def train(
    world: str,
    seeds: Sequence[int],
    culture_of: Callable[[Listener], Culture],
    plan: Schooling,
) -> Listener:
    """Raise the energy growth of the village, costs included. No other signal."""
    net = Listener(seeds, plan.hidden, plan.ticks)
    optimiser = torch.optim.Adam(net.parameters(), lr=plan.rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, plan.rate, total_steps=plan.steps, pct_start=0.15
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
