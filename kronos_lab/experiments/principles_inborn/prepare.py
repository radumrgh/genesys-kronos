"""Makes ``inborn.npz``: one net fitted on many other valleys, as instinct was made once.

    python -m kronos_lab.experiments.principles_inborn.prepare

It sees looks, recipes and average food of 24 pits in each valley: random recipes, the best of 300
random ones, and ten rounds of copying and varying what worked at this pit or another, as cooks do. It never sees a hidden condition, a
principle, or a valley with a lab seed outside 200 to 999.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from kronos_lab.experiments.principles import recipes, valley
from kronos_lab.experiments.principles.learners import TREATMENTS
from kronos_lab.experiments.principles_inborn import mechanism as m

VALLEYS = range(200, 1000)
PITS, FIRST_TRIES, KEPT, ROUNDS, TRIES, BEST = 24, 300, 80, 10, 20, 5
STEPS, SETTLE, BATCH_VALLEYS, BATCH_POTS = 40_000, 6_000, 16, 192


def vary(row: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One random change to every recipe."""
    out = recipes.table()[row].copy()
    length = (out >= 0).sum(1)
    for i, n in enumerate(length):
        kind = rng.random()
        if n and kind < 0.5:
            out[i, rng.integers(n)] = rng.integers(recipes.MOVES)
        elif n > 1 and kind < 0.6:
            j = rng.integers(n - 1)
            out[i, [j, j + 1]] = out[i, [j + 1, j]]
        elif n < recipes.STEPS and kind < 0.9:
            j = rng.integers(n + 1)
            out[i, j + 1:] = out[i, j:-1].copy()
            out[i, j] = rng.integers(recipes.MOVES)
        elif n:
            j = rng.integers(n)
            out[i, j:-1] = out[i, j + 1:].copy()
            out[i, -1] = -1
    return recipes.number(out)


def experience(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Looks (pits, 2), recipes (pits, pots, steps) and the logarithm of mean food."""
    truth, rng = valley.physics(seed), np.random.default_rng([seed, 5])
    luck = truth.c.batch * rng.normal(size=(8, 1, 4))
    looks, known = [], []

    def eat(pit, rows):
        roots = np.broadcast_to((truth.pit(pit)[0] + luck).astype("f4"), (8, len(rows), 4))
        many = np.broadcast_to(recipes.table()[rows], (8, len(rows), recipes.STEPS))
        return np.log(truth.cook(roots, many)).mean(0)

    for pit in range(PITS):
        looks.append(truth.pit(pit)[1])
        length = rng.integers(0, recipes.STEPS + 1, FIRST_TRIES)
        rows = recipes.FIRST[length] + (rng.random(FIRST_TRIES) * 12.0**length).astype(int)
        gain = eat(pit, rows)
        order = np.argsort(-gain)
        keep = np.r_[order[:KEPT // 2], rng.choice(order[KEPT // 2:], KEPT // 2, replace=False)]
        known.append((rows[keep], gain[keep]))
    for _ in range(ROUNDS):
        best = np.array([rows[np.argsort(-gain)[:BEST]] for rows, gain in known])
        for pit, (rows, gain) in enumerate(known):
            ideas = np.r_[best[pit], rng.choice(best.ravel(), BEST)]  # own and other pits'
            new = np.r_[rng.choice(best.ravel(), BEST), vary(rng.choice(ideas, TRIES - BEST), rng)]
            known[pit] = np.r_[rows, new], np.r_[gain, eat(pit, new)]
    return (np.array(looks), np.array([recipes.table()[rows] for rows, _ in known]),
            np.array([gain for _, gain in known]))


class Memories:
    """The experience of many valleys as tensors, and codes for each valley and pit."""

    def __init__(self, valleys):
        seen = [valley.cached(f"experience-{v}", lambda v=v: experience(v)) for v in valleys]
        self.looks = torch.tensor(np.array([s[0] for s in seen]) - m.LOOK, dtype=torch.float32)
        self.eaten = torch.tensor(np.array([s[1] for s in seen]))
        self.food = torch.tensor((np.array([s[2] for s in seen]) - m.MIDDLE) / m.WIDTH,
                                 dtype=torch.float32)
        self.count, self.pits, self.pots = self.food.shape
        self.natures = 0.3 * torch.randn(self.count, TREATMENTS, m.NATURE)
        self.hidden = 0.3 * torch.randn(self.count, self.pits, m.HIDDEN)
        for codes in (self.natures, self.hidden):
            codes.requires_grad_()

    def loss(self, net) -> tuple[torch.Tensor, float]:
        v = torch.randint(self.count, (BATCH_VALLEYS,))[:, None].expand(-1, BATCH_POTS)
        p, q = torch.randint(self.pits, v.shape), torch.randint(self.pots, v.shape)
        own = (net["usual"] + self.natures[v[:, 0]])[:, None].expand(-1, BATCH_POTS, -1, -1)
        guess = m.cook(net, self.looks[v, p], self.hidden[v, p], own, self.eaten[v, p, q])
        error = ((guess - self.food[v, p, q]) ** 2).mean()
        # keeps the codes from growing without need
        prior = (self.natures[v[:, 0]] ** 2).sum((1, 2)).mean() / (self.pits * self.pots)
        prior = prior + (self.hidden[v, p] ** 2).sum(-1).mean() / self.pots
        return error + 0.02 * prior, error.item()


def descend(memories: Memories, net: dict, groups: list, rates: list, steps: int) -> None:
    parameters = [p for group in groups for p in group]
    optimiser = torch.optim.Adam([{"params": group} for group in groups])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rates, total_steps=steps,
                                                   pct_start=0.1)
    started, track = time.time(), 0.0
    for i in range(steps):
        loss, error = memories.loss(net)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimiser.step()
        schedule.step()
        track += error
        if (i + 1) % 1000 == 0:
            print(i + 1, "error", round(track / 1000, 4), "codes",
                  round(memories.natures.std().item(), 2), round(memories.hidden.std().item(), 2),
                  round(time.time() - started), "s", flush=True)
            track = 0.0


def grow(seed: int, memories: Memories, steps: int = STEPS) -> dict[str, torch.Tensor]:
    """The net itself, fitted together with a code for every valley and pit."""
    net = {name: value.requires_grad_() for name, value in m.fresh_net(seed).items()}
    descend(memories, net, [list(net.values()), [memories.natures, memories.hidden]],
            [4e-3, 3e-2], steps)
    return {name: value.detach() for name, value in net.items()}


def settle(net: dict, memories: Memories, steps: int = SETTLE) -> dict[str, np.ndarray]:
    """What valleys and pits are usually like in the terms of the net: mean and spread of the codes."""
    descend(memories, net, [[memories.natures, memories.hidden]], [5e-2], steps)
    natures, hidden = memories.natures.detach(), memories.hidden.detach().flatten(0, 1)
    out = dict(net)
    out["usual"] = net["usual"] + natures.mean(0)
    out["nature_root"] = torch.stack([torch.linalg.cholesky(torch.cov(natures[:, k].T))
                                      for k in range(TREATMENTS)])
    out["pit_usual"] = hidden.mean(0)
    out["pit_root"] = torch.linalg.cholesky(torch.cov(hidden.T))
    return {name: value.numpy().astype(np.float32) for name, value in out.items()}


def main(target: str) -> None:
    torch.manual_seed(0)
    memories = Memories(VALLEYS)
    net_file = valley.cached("inborn-net-film", lambda: grow(0, memories))
    torch.manual_seed(1)
    np.savez(target, **settle(net_file, Memories(VALLEYS)))


if __name__ == "__main__":
    main(m.INBORN if len(sys.argv) < 2 else sys.argv[1])
