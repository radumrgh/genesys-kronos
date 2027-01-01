"""Instruments 2 and 3: ordinary learners that never merge repeats.

``Descent`` is told the form, like instrument 1. It sees one pot at a time in small random
handfuls, treats all noise as equal and goes downhill. A pot cooked a hundred times pulls a
hundred times as hard. ``Net`` is not told the form: a small neural net that gets the
recipe step by step and the look of the pit.
"""

from __future__ import annotations

import numpy as np
import torch

from kronos_lab.experiments.price_of_copying.craft import CODES, SETTINGS, STEPS, STRENGTHS, Pots, agents, ticks
from kronos_lab.experiments.price_of_copying.fitter import (
    HIDDEN, K, NUMBERS, PRIOR_MEAN, PRIOR_SD, ROOT_SD, root_guess,
)
from kronos_lab.experiments.price_of_copying.score import Exam, random_recipes, true_rate

HANDFUL = 256
EVEN_NOISE = 0.12  # of the square root of food, as in the prototype's fitter


def _tensor(values) -> torch.Tensor:
    return torch.tensor(np.asarray(values), dtype=torch.float32)


def descent(pots: Pots, looks, seed: int, starts: int = 4, steps: int = 700) -> np.ndarray:
    """The principles found by the start with the least error."""
    torch.set_num_threads(1)
    draw = torch.Generator().manual_seed(seed % 2**31)
    pits, where = np.unique(pots.pit, return_inverse=True)
    guess = _tensor([root_guess(looks[int(p)]) for p in pits])
    where, recipe = torch.tensor(where.ravel()), torch.tensor(pots.recipe)
    eaten = _tensor(np.sqrt(pots.food))
    mean, sd = _tensor(PRIOR_MEAN), _tensor(PRIOR_SD)
    jitter = torch.randn(starts, NUMBERS, generator=draw) * 0.6
    jitter[0] = 0
    numbers = (mean + sd * jitter).requires_grad_()
    roots = guess.repeat(starts, 1, 1).requires_grad_()
    dose = _tensor([0.6, 1.3])
    each = torch.arange(starts)[:, None]

    def error(rows, whole: bool):
        size = K * HIDDEN
        b, b2, g = (numbers[:, i * size:(i + 1) * size].reshape(starts, K, HIDDEN) for i in range(3))
        g, h = g / g.norm(dim=-1, keepdim=True), numbers[:, 3 * size:]
        x = roots[:, where[rows]]
        for j in range(STEPS):
            code = recipe[rows, j]
            k = code.clamp(min=0) // STRENGTHS
            strength = ((code >= 0) * dose[code.clamp(min=0) % STRENGTHS])[None, :, None]
            gate = torch.sigmoid(SETTINGS.beta * ((g[each, k[None]] * x).sum(-1) - h[each, k[None]]))
            gate = gate[..., None]
            x = x + strength * (gate * b[each, k[None]] + (1 - gate) * b2[each, k[None]])
        food = (SETTINGS.base + (1 + (x * x).sum(-1) / SETTINGS.width**2) ** -2).sqrt()
        fit = ((food - eaten[rows]) ** 2).mean(1) * len(eaten) / (2 * EVEN_NOISE**2)
        doubt = (((numbers - mean) / sd) ** 2).sum(1) / 2
        doubt = doubt + (((roots - guess) / _tensor(ROOT_SD)) ** 2).sum((1, 2)) / 2
        return fit + doubt

    optimiser = torch.optim.Adam([numbers, roots], lr=0.05)
    fall = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps, eta_min=0.003)
    for _ in range(steps):
        rows = torch.randint(len(eaten), (HANDFUL,), generator=draw)
        optimiser.zero_grad()
        (error(rows, False).sum() / len(eaten)).backward()
        optimiser.step()
        fall.step()
    with torch.no_grad():
        best = int(error(torch.arange(len(eaten)), True).argmin())
    return numbers[best].detach().numpy().astype(float)


def _shown(recipe: np.ndarray, look: np.ndarray) -> torch.Tensor:
    steps = np.eye(CODES + 1, dtype="f4")[recipe + 1].reshape(len(recipe), -1)
    return torch.tensor(np.concatenate([steps, np.asarray(look, "f4") * 0.5], 1))


def net_opening(pots: Pots, looks, test: Exam, seed: int, steps: int = 600) -> float:
    """Food at unseen pits of a pair of nets that were not told the form."""
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(seed % 2**31)
        seen = _shown(pots.recipe, np.array([looks[int(p)] for p in pots.pit]))
        eaten = _tensor(np.sqrt(pots.food))
        nets = [torch.nn.Sequential(torch.nn.Linear(seen.shape[1], 96), torch.nn.SiLU(),
                                    torch.nn.Linear(96, 96), torch.nn.SiLU(), torch.nn.Linear(96, 1))
                for _ in range(2)]
        for net in nets:
            optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
            for _ in range(steps):
                rows = torch.randint(len(eaten), (HANDFUL,))
                optimiser.zero_grad()
                ((net(seen[rows])[:, 0] - eaten[rows]) ** 2).mean().backward()
                optimiser.step()
    rng, share = np.random.default_rng([seed, 61]), []
    known = np.unique(pots.recipe, axis=0)
    with torch.no_grad():
        for pit, look in enumerate(test.looks):
            pool = np.concatenate([random_recipes(rng, 1500), known])
            for _ in range(2):  # look around the most promising ones
                hoped = _hope(nets, pool, look)
                top = pool[np.argsort(-hoped)[:60]]
                pool = np.concatenate([top] + [[agents.mutate(r, rng) for r in top] for _ in range(5)])
            pick = pool[_hope(nets, pool, look).argmax()]
            share.append(true_rate(test, pit, pick[None])[0] / test.best[pit])
    return float(np.mean(share))


def _hope(nets, recipe, look):
    shown = _shown(recipe, np.repeat(look[None], len(recipe), 0))
    food = sum(net(shown)[:, 0] for net in nets).numpy() / len(nets)
    return np.maximum(food, 0) ** 2 / ticks(recipe)
