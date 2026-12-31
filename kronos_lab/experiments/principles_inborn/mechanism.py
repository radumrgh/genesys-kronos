"""A mind born knowing what valleys can be like, which then learns which valley this is.

What is inborn is one small net, the same for everybody. It was fitted once on several hundred
OTHER valleys (lab seeds 200 to 999, all below 1000) from what anyone could see there: the look
of a pit, the recipe, the food. Nobody told it the equations. It carries a condition of
``STATE`` numbers from step to step, and it takes three things as given:

- a treatment has a nature, ``NATURE`` numbers that stay the same in the whole valley;
- a pit has a hidden character of ``HIDDEN`` numbers next to its look;
- both are close to what they were in most other valleys.

In a new valley the net stays as it is. Only the natures of the six treatments and the characters
of the pits are worked out from the pots of this valley. The guesses start from several places
and are kept side by side, so that the mind also knows where it is unsure.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import silu

from kronos_lab.experiments.principles import recipes
from kronos_lab.experiments.principles.learners import (
    DOSE, TREATMENTS, Neighbours, Stepwise, descend)
from kronos_lab.experiments.principles.recipes import STEPS
from kronos_lab.experiments.principles.valley import Heap

STATE, NATURE, HIDDEN, WIDE = 8, 16, 4, 96
INBORN = Path(__file__).parent / "inborn.npz"
LUCK = 0.2  # of one pot, in the logarithm of food
MIDDLE, WIDTH = -1.7, 0.9  # the logarithm of food is learned centred and scaled by these
LOOK = (2.3, -2.0)


def fresh_net(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)

    def draw(*shape, gain=1.0):
        return torch.randn(*shape, generator=generator) * gain / shape[0] ** 0.5

    return {
        "enter": draw(2 + HIDDEN, STATE), "begin": torch.zeros(STATE),
        "feel": draw(STATE, WIDE), "feel0": draw(WIDE) * 3,
        "lens": draw(NATURE + 1, WIDE), "lens0": torch.ones(WIDE),
        "shift": draw(NATURE + 1, WIDE),
        "mid": draw(WIDE, WIDE, gain=1.4), "mid0": torch.zeros(WIDE),
        "tool": draw(NATURE + 1, WIDE), "tool0": torch.ones(WIDE),
        "out": draw(WIDE, STATE, gain=0.3), "plain": draw(NATURE + 1, STATE, gain=0.3),
        "read": draw(STATE, WIDE, gain=1.4), "read0": draw(WIDE) * 3,
        "last": draw(WIDE, 1), "last0": torch.zeros(1),
        "usual": torch.randn(TREATMENTS, NATURE, generator=generator),
    }


def begin(net: Mapping, look: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    return torch.cat([look, hidden], -1) @ net["enter"] + net["begin"]


def treat(net: Mapping, state, nature, dose) -> torch.Tensor:
    """The nature of the treatment scales what the net feels of the state and what it does."""
    what = torch.cat([nature, dose], -1)
    seen = (state @ net["feel"] + net["feel0"]) * (what @ net["lens"] + net["lens0"])
    seen = silu(seen + what @ net["shift"])
    seen = silu(seen @ net["mid"] + net["mid0"]) * (what @ net["tool"] + net["tool0"])
    return state + seen @ net["out"] + what @ net["plain"]


def taste(net: Mapping, state) -> torch.Tensor:
    return (silu(state @ net["read"] + net["read0"]) @ net["last"] + net["last0"])[..., 0]


def cook(net: Mapping, look, hidden, natures, recipe) -> torch.Tensor:
    """``natures`` is (..., pots, TREATMENTS, NATURE) or broadcasts to it; ``recipe`` (..., pots, STEPS)."""
    state = begin(net, look, hidden)
    for j in range(STEPS):
        move = recipe[..., j]
        kind = (move.clamp(min=0) // 2)[..., None, None].expand(*move.shape, 1, NATURE)
        nature = torch.gather(natures, -2, kind)[..., 0, :]
        dose = torch.tensor(DOSE)[move.clamp(min=0) % 2][..., None]
        state = torch.where((move >= 0)[..., None], treat(net, state, nature, dose), state)
    return taste(net, state)


@lru_cache(maxsize=1)
def inborn() -> dict[str, torch.Tensor]:
    with np.load(INBORN) as stored:
        return {name: torch.tensor(stored[name], dtype=torch.float32) for name in stored.files}


class Inborn(Stepwise):
    """Works out the treatments of this valley with the inborn net."""

    def __init__(self, heap: Heap, seed: int, settings: Mapping, net: Mapping | None = None):
        torch.manual_seed(seed)
        self.s = s = settings
        self.net = inborn() if net is None else net
        self.members = m = s["members"]
        look = torch.tensor(heap.look - np.array(LOOK), dtype=torch.float32)
        target = torch.tensor((heap.log_food - MIDDLE) / WIDTH, dtype=torch.float32)
        recipe, pit = torch.tensor(heap.recipe), torch.tensor(heap.pit)
        noise = (LUCK**2 / heap.count + s["doubt"] ** 2) / WIDTH**2
        trust = torch.tensor(1 / noise, dtype=torch.float32)
        pits, rows = int(heap.pit.max()) + 1, len(target)
        # both in units of how much valleys and pits usually differ
        unlike = (s["scatter"] * torch.randn(m, TREATMENTS, NATURE)).requires_grad_()
        odd = (s["scatter"] * torch.randn(m, pits, HIDDEN)).requires_grad_()

        def loss(size=s["batch"]):
            pick = torch.randint(rows, (m, min(size, rows)))
            own = self.pits(torch.gather(odd, 1, pit[pick][..., None].expand(-1, -1, HIDDEN)))
            natures = self.treatments(unlike)[:, None].expand(-1, pick.shape[1], -1, -1)
            error = (cook(self.net, look[pick], own, natures, recipe[pick]) - target[pick]) ** 2
            fit = (error * trust[pick]).mean(1) * rows / 2
            prior = (unlike**2).sum((1, 2)) / 2 + (odd**2).sum((1, 2)) / 2
            self.evidence = -(fit + s["prior"] * prior).detach()
            return ((fit + s["prior"] * prior) / rows).sum()

        descend(loss, [unlike, odd], s["steps"], s["rate"], 0.0)
        with torch.no_grad():
            loss(8 * s["batch"])
            keep = self.evidence.argsort(descending=True)[: s["keep"]]
            self.natures = self.treatments(unlike)[keep]
        self.members = len(keep)

    def treatments(self, unlike):
        return self.net["usual"] + torch.einsum("mki,kji->mkj", unlike, self.net["nature_root"])

    def pits(self, odd):
        return self.net["pit_usual"] + odd @ self.net["pit_root"].T

    def start(self, look, pit):
        return begin(self.net, look, self.net["pit_usual"].expand(*look.shape[:-1], -1))

    def step(self, state, move):
        nature = self.natures[torch.arange(self.members)[:, None], move // 2]
        return treat(self.net, state, nature, torch.tensor(DOSE)[move % 2][..., None])

    def end(self, state):
        return taste(self.net, state)

    def promises(self, look, rows):
        near = torch.tensor(look - np.array(LOOK), dtype=torch.float32)
        with torch.no_grad():
            return (self.ask(near, rows) * WIDTH + MIDDLE).clamp(-3.7, 0.1).exp()


class Newborn(Inborn):
    """The same mind before its first pot: every treatment is as it usually is."""

    def __init__(self, net: Mapping | None = None):
        self.net, self.members = inborn() if net is None else net, 1
        self.natures = self.net["usual"][None]


class Corrected:
    """The inborn mind, corrected by memory: where its own guesses were off for a recipe at pits
    that look like this one, it expects to be off again. The memory is the contender of
    ``principles`` with its settings, applied to the errors instead of to the food."""

    def __init__(self, mind: Inborn, heap: Heap, settings: Mapping):
        self.mind, self.rows = mind, np.unique(recipes.number(heap.recipe))
        where = np.searchsorted(self.rows, recipes.number(heap.recipe))
        _, first = np.unique(heap.pit, return_index=True)
        guess = torch.stack([self._guess(heap.look[i], self.rows) for i in first]).numpy()
        errors = replace(heap, log_food=heap.log_food - guess[heap.pit, where])
        self.memory = Neighbours(errors, 0, {**settings, "scale": "log"})

    def _guess(self, look, rows):
        return self.mind.promises(look, rows).log().mean(0)

    def promises(self, look, rows):
        scale = self.memory.scale
        scale.food = lambda out: out * scale.width + scale.centre  # errors, not food
        error = self.memory.promises(look, rows)
        return (self._guess(look, rows) + error).clamp(-3.7, 0.1).exp()
