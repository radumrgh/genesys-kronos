"""Thick Present: the world is shared, the mechanism works on cases with known answers,
and every ablation removes what it says it removes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kronos_lab.experiments.thick_present.mechanism import Law, Tissue, push
from kronos_lab.experiments.thick_present.world import Spec, Worlds, bench

SMALL = Spec(worlds=3, ticks=12)


def _episode_trace(spec: Spec, seed: int, prob: torch.Tensor):
    """Everything an arm could see while acting with one fixed policy."""
    world = Worlds(spec, seed)
    seen = [world.pos.clone()]
    for _ in range(spec.ticks):
        view = world.observe(6)
        seen += [view.known, view.unknown, view.witnessed, view.sites]
        world.step(prob.expand(spec.worlds, spec.mass, 5))
        seen.append(world.pos.clone())
    return seen, world.harvest()


@pytest.mark.parametrize("signs", ["all", "near", "none"])
def test_same_seed_gives_every_arm_the_same_world(signs):
    spec = Spec(worlds=3, ticks=12, signs=signs, lifespan=8)
    walk = torch.full((5,), 0.2)
    first, a = _episode_trace(spec, 7, walk)
    torch.manual_seed(999)  # global randomness must not leak into the world
    second, b = _episode_trace(spec, 7, walk)
    other, _ = _episode_trace(spec, 8, walk)
    assert all(torch.equal(x, y) for x, y in zip(first, second, strict=True))
    assert torch.equal(a, b)
    assert not all(torch.equal(x, y) for x, y in zip(first, other, strict=True))


def test_signs_reveal_only_the_next_opening_and_only_to_a_body_beside_it():
    world = bench(
        Spec(worlds=1, ticks=20, signs="near", mass=1, quorum=1),
        sites=[(5, 5), (0, 0)], openings=[(4, 5, 5), (9, 5, 5), (3, 0, 0)], start=[(5, 7)],
    )
    view = world.observe(12)
    assert view.known.sum() == 0
    assert view.unknown[0, :, 5, 5].all() and view.unknown[0, :, 0, 0].all()
    west = torch.eye(5)[2].expand(1, 1, 5)
    world.step(west)  # now at (5, 6), beside the site, at time 1
    view = world.observe(12)
    assert view.known.nonzero().tolist() == [[0, 2, 5, 5]]  # tau = 3, so time 4
    assert not view.unknown[0, :3, 5, 5].any() and view.unknown[0, 3:, 5, 5].all()


def _exact_values(belief: np.ndarray, law: Law) -> np.ndarray:
    """Backward induction in plain Python, written without looking at the tissue."""
    horizon, size, _ = belief.shape
    values = np.zeros((horizon + 1, size, size))
    values[horizon] = belief[horizon - 1]
    moves = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    for tau in range(horizon - 1, -1, -1):
        for y in range(size):
            for x in range(size):
                q = np.array([
                    law.discount * values[tau + 1, (y + dy) % size, (x + dx) % size]
                    - (law.move_cost if (dy or dx) else 0.0)
                    for dy, dx in moves
                ])
                w = np.exp((q - q.max()) / law.temperature)
                values[tau, y, x] = (w / w.sum() * q).sum()
                if tau:
                    values[tau, y, x] += belief[tau - 1, y, x]
    return values


def test_value_that_descends_the_tissue_equals_backward_induction():
    law = Law(horizon=5, sweeps=6, quorum=1, sharpness=200.0, temperature=0.05)
    belief = torch.zeros(1, 5, 7, 7)
    belief[0, 3, 2, 3] = 1.0
    belief[0, 4, 6, 6] = 1.0
    tissue = Tissue(law, worlds=1, strands=1, size=7, seed=0)
    bodies = torch.zeros(1, 1, 7, 7)
    bodies[0, 0, 0, 0] = 1.0
    tissue.think(bodies, belief)
    exact = _exact_values(belief[0].numpy(), law)
    np.testing.assert_allclose(tissue.value[0].numpy(), exact, atol=1e-5)


def test_imagined_mass_is_conserved_and_obeys_the_law_of_the_real_world():
    spec = Spec(worlds=2)
    world = Worlds(spec, 3)
    tissue = Tissue(Law(), worlds=2, strands=2, size=spec.size, seed=0)
    labels = torch.arange(spec.mass).expand(2, -1) % 2
    view = world.observe(12)
    for _ in range(3):
        tissue.think(world.bodies(labels, 2), view.known)
    assert torch.allclose(tissue.mass.sum((2, 3)), torch.full((4, 13), 6.0), atol=1e-4)
    # the world moves sampled units; its expectation is the tissue's own law
    prob = tissue.flow_at(world.pos, labels)
    expected = push(tissue.mass[:, :1], tissue.flow[:, :, :1])[:, 0]
    direct = torch.zeros(4, spec.size, spec.size)
    shifts = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    for e in range(2):
        for n in range(spec.mass):
            y, x = divmod(int(world.pos[e, n]), spec.size)
            for d, (dy, dx) in enumerate(shifts):
                direct[e * 2 + int(labels[e, n]), (y + dy) % 12, (x + dx) % 12] += prob[e, n, d]
    assert torch.allclose(expected, direct, atol=1e-5)


def _two_strands_two_sites(contact: str, worlds: int = 16) -> float:
    """Strand A can only reach the west site. Strand B is nearer the west site but can
    also reach the east one. Both sites open together, so the one right answer is A west,
    B east (harvest 1.0). Without knowing where A will be, B goes west too (0.5).
    """
    spec = Spec(worlds=worlds, ticks=4, mass=10, quorum=5)
    world = bench(spec, sites=[(6, 3), (6, 8)], openings=[(4, 6, 3), (4, 6, 8)],
                  start=[(6, 1), (6, 5)] * 5)
    labels = torch.arange(10).expand(worlds, -1) % 2
    law = Law(horizon=6, sweeps=30, sharpness=2.0, temperature=0.01)
    tissue = Tissue(law, worlds, 2, spec.size, seed=1, contact=contact)
    for _ in range(spec.ticks):
        tissue.think(world.bodies(labels, 2), world.observe(law.horizon).known)
        world.step(tissue.flow_at(world.pos, labels))
        tissue.descend()
    return world.harvest().mean().item()


def test_strands_divide_two_openings_only_when_their_futures_touch():
    assert _two_strands_two_sites("future") > 0.95
    assert _two_strands_two_sites("frozen") == 0.5
    assert _two_strands_two_sites("none") == 0.5
