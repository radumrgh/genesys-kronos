"""The world: things whose effects mostly follow their appearance, with deadly exceptions.

A scene is 14 discrete tokens, one-hot in 40 numbers: 8 binary tokens of appearance and
6 effects (one per part or use of the thing) with 4 values each. Effects follow a hidden
rule of the appearance, except that each one breaks the rule with a small probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

N_LOOK, N_SLOT, N_VAL = 8, 6, 4
LOOK_WIDTH = 2 * N_LOOK
WIDTH = LOOK_WIDTH + N_SLOT * N_VAL
TOKENS = N_LOOK + N_SLOT
EXCEPTION_RATE = 0.12

_LOOK_BITS = 2 ** torch.arange(N_LOOK)
ALL_LOOKS = (torch.arange(2**N_LOOK)[:, None] // _LOOK_BITS) % 2


def generator(*key: int) -> torch.Generator:
    """An independent random stream for each key, so no arm can disturb another's draws."""
    state = np.random.SeedSequence([int(k) for k in key]).generate_state(2, np.uint32)
    return torch.Generator().manual_seed(int(state[0]) << 31 | int(state[1]) >> 1)


def encode(look: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    parts = (F.one_hot(look, 2).flatten(-2), F.one_hot(values, N_VAL).flatten(-2))
    return torch.cat(parts, -1).float()


def look_of(scene: torch.Tensor) -> torch.Tensor:
    return scene[..., :LOOK_WIDTH].unflatten(-1, (N_LOOK, 2)).argmax(-1)


def values_of(scene: torch.Tensor) -> torch.Tensor:
    return scene[..., LOOK_WIDTH:].unflatten(-1, (N_SLOT, N_VAL)).argmax(-1)


def look_index(look: torch.Tensor) -> torch.Tensor:
    return (look * _LOOK_BITS).sum(-1)


class World:
    """One hidden rule. Each effect depends on three of the eight appearance tokens."""

    def __init__(self, seed: int, exception_rate: float = EXCEPTION_RATE) -> None:
        gen = generator(seed, 10)
        self.seed, self.exception_rate = seed, exception_rate
        self.inputs = torch.stack([torch.randperm(N_LOOK, generator=gen)[:3] for _ in range(N_SLOT)])
        self.table = torch.randint(0, N_VAL, (N_SLOT, 8), generator=gen)

    def rule(self, look: torch.Tensor) -> torch.Tensor:
        key = (look[:, self.inputs] * torch.tensor([1, 2, 4])).sum(-1)
        return self.table[torch.arange(N_SLOT)[None], key]

    def sample(self, n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        look = torch.randint(0, 2, (n, N_LOOK), generator=gen)
        values = self.rule(look)
        broken = torch.rand(n, N_SLOT, generator=gen) < self.exception_rate
        shift = torch.randint(1, N_VAL, (n, N_SLOT), generator=gen)
        return look, torch.where(broken, (values + shift) % N_VAL, values)


@dataclass(frozen=True)
class Facts:
    """What eyewitnesses saw. ``expected_by_rule`` is for scoring only, no arm reads it."""

    look: torch.Tensor
    values: torch.Tensor
    expected_by_rule: torch.Tensor


def make_facts(world: World, n: int) -> Facts:
    look, values = world.sample(n, generator(world.seed, 11))
    return Facts(look, values, world.rule(look))
