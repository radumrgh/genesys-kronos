"""Training of the learned arms, on worlds whose seeds are all below the held-out ones.

    python -m kronos_lab.experiments.thick_present.train tissue 0

The signal is harvest: expected real mass is differentiable through the flows, so the
loss is backpropagated through several real ticks and all sweeps in them. Bodies move by
sampling; the gradient passes through their expectation (straight-through).

Each arm may also use one helper signal, chosen in tuning. The tissue can add the harvest
of its own imagined future, scored with what really opened. The flat automaton imagines
nothing, so it can instead be taught by the hand-written tissue for the first part of
training, which is a much easier task than finding the behaviour alone.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .learned import FlatAutomaton, LearnedTissue, Rule
from .mechanism import Law, Tissue, push
from .world import Spec, Worlds

WEIGHTS = Path(__file__).parent / "weights"
TRAINING_SEEDS = range(100, 1000)


@dataclass(frozen=True)
class Recipe:
    ticks: int = 1600  # real ticks of training, in each of ``worlds`` worlds at a time
    worlds: int = 4
    window: int = 10  # real ticks per backpropagation
    lesson: int = 2  # the same while a teacher is followed: many small steps
    step: float = 3e-3
    helper: float = 0.0  # weight of the helper signal
    taught: float = 0.5  # part of training in which the flat automaton has a teacher
    shown: bool = False  # the teacher moves the bodies in every second lesson world


def make(kind: str, law: Law, worlds: int, strands: int, size: int, seed: int, rule: Rule):
    if kind == "tissue":
        return LearnedTissue(law, worlds, strands, size, seed, rule)
    return FlatAutomaton(law, worlds, strands, size, rule)


def _quorum(mass: Tensor, spec: Spec) -> Tensor:
    return torch.sigmoid(1.5 * (mass + 0.5 - spec.quorum))


def _opening(world: Worlds, time: int) -> Tensor:
    return world.paint(world.open_at[:, :, time].float())


def train(kind: str, law: Law, spec: Spec, recipe: Recipe, replicate: int,
          strands: int = 2, log=None) -> Rule:
    rule = Rule(zero=kind == "tissue", seed=replicate)
    done = episode = 0
    optimiser = torch.optim.Adam(rule.parameters(), lr=recipe.step)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda i: min(1, (i + 1) / 10) * 0.5 * (1 + math.cos(math.pi * done / recipe.ticks)),
    )
    seeds = iter(TRAINING_SEEDS[(100 * replicate) % 900 :])
    labels = torch.arange(spec.mass).expand(spec.worlds, -1) % strands
    world = None
    while done < recipe.ticks:
        taught = kind == "flat" and recipe.helper > 0 and done < recipe.taught * recipe.ticks
        window = recipe.lesson if taught else recipe.window
        if world is None or world.time + window > spec.ticks:
            seed = next(seeds)
            episode += 1
            world = Worlds(spec, seed)
            mind = make(kind, law, spec.worlds, strands, spec.size, seed, rule)
            bodies = world.bodies(labels, strands)
            teacher = Tissue(law, spec.worlds, strands, spec.size, seed) if taught else None
        loss = torch.zeros(())
        for _ in range(window):
            view = world.observe(law.horizon)
            mind.attend(bodies, view)
            prob = moves = mind.flow_at(world.pos, labels)
            if taught:
                with torch.no_grad():
                    teacher.think(bodies.detach(), view.known + law.prior * view.unknown)
                    lesson = teacher.flow_at(world.pos, labels)
                    teacher.descend()
                moves = lesson if recipe.shown and episode % 2 else prob
                loss = loss - (lesson * torch.log(prob + 1e-6)).sum(-1).mean()
            elif kind == "tissue" and recipe.helper > 0:
                future = torch.stack(
                    [_opening(world, world.time + k) for k in range(1, law.horizon + 1)], 1)
                imagined = mind.by_strand(mind.mass[:, 1:]).sum(1)
                loss = loss - recipe.helper * (future * _quorum(imagined, spec)).sum() / (
                    spec.worlds * window)
            ground = bodies.reshape(-1, 1, spec.size, spec.size)
            expected = push(ground, mind.flow[:, :, :1]).view_as(bodies)
            world.step(moves.detach())
            bodies = world.bodies(labels, strands) + expected - expected.detach()
            if not taught:
                fed = _opening(world, world.time) * _quorum(bodies.sum(1), spec)
                loss = loss - fed.sum() / spec.worlds
            mind.descend()
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rule.parameters(), 1.0)
        optimiser.step()
        done += window
        schedule.step()
        mind.detach()
        bodies = bodies.detach()
        if log is not None and world.time >= spec.ticks:
            log(done, world.harvest().mean().item(), loss.item())
    return rule


def save(rule: Rule, name: str) -> Path:
    WEIGHTS.mkdir(exist_ok=True)
    path = WEIGHTS / f"{name}.npz"
    np.savez_compressed(path, **{k: v.numpy() for k, v in rule.state_dict().items()})
    return path


def load(name: str) -> Rule:
    rule = Rule()
    with np.load(WEIGHTS / f"{name}.npz") as arrays:
        rule.load_state_dict({k: torch.from_numpy(arrays[k]) for k in arrays.files})
    return rule.requires_grad_(False)


def main() -> None:
    from .arms import HIDDEN
    from .settings import LAWS, RECIPES

    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("tissue", "flat"))
    parser.add_argument("replicate", type=int)
    args = parser.parse_args()
    recipe = RECIPES[args.kind]
    started = time.process_time()

    def log(done: int, harvest: float, loss: float) -> None:
        spent = time.process_time() - started
        print(f"{done:5d} harvest {harvest:.3f} loss {loss:.3f} {spent:.0f}s", flush=True)

    rule = train(args.kind, LAWS["hand"], replace(HIDDEN, worlds=recipe.worlds), recipe,
                 args.replicate, log=log)
    print("saved", save(rule, f"{args.kind}_{args.replicate}"))


if __name__ == "__main__":
    main()
