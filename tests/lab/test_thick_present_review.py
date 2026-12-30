"""The reviewer's controls do what they say, on cases with a known answer."""

from __future__ import annotations

import pytest
import torch

from kronos_lab.experiments.thick_present import arms, review
from kronos_lab.experiments.thick_present.mechanism import Law
from kronos_lab.experiments.thick_present.review import CheapTalk, Planner, Slippery
from kronos_lab.experiments.thick_present.world import Spec, Worlds, bench


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_planner_regroups_bodies_where_fixed_teams_could_not():
    """Ten bodies, half of them beside each site, then both halves meet at a third one."""
    spec = Spec(worlds=1, ticks=12, mass=10)
    world = bench(spec, sites=[(2, 2), (8, 8), (5, 5)],
                  openings=[(2, 2, 2), (2, 8, 8), (9, 5, 5), (12, 2, 2)],
                  start=[(2, 3)] * 5 + [(8, 7)] * 5)
    mind = Planner(spec.size, spec.quorum)
    for _ in range(spec.ticks):
        world.step(mind.act(world.pos, world.observe(12)))
    assert world.harvest().item() == 1.0


def test_planner_sees_only_what_is_known():
    spec = Spec(worlds=1, ticks=6, mass=5, signs="near")
    world = bench(spec, sites=[(6, 6)], openings=[(6, 6, 6)], start=[(6, 2)] * 5)
    mind = Planner(spec.size, spec.quorum, patrol=False)
    world.step(mind.act(world.pos, world.observe(12)))
    assert not mind.last[0]  # the sign has not been read, so there is no duty
    assert (world.pos[0] == 6 * 12 + 2).sum() == 4  # and only one reader left


@pytest.mark.parametrize("talk", ["one_claim", "split_sites"])
def test_cheap_talk_divides_two_openings_without_contact(talk):
    """The builder's case: both strands are nearer the west site, one must go east. Without
    any coordination the answer is 0.5. A claim is heard one tick late, so there is one more."""
    spec = Spec(worlds=16, ticks=5, mass=10)
    world = bench(spec, sites=[(6, 3), (6, 8)], openings=[(5, 6, 3), (5, 6, 8)],
                  start=[(6, 1), (6, 5)] * 5)
    labels = torch.arange(10).expand(16, -1) % 2
    law = Law(horizon=6, sweeps=30, sharpness=2.0, temperature=0.01)
    tissue = CheapTalk(law, 16, 2, 12, 1, talk=talk, sites=world.observe(6).sites)
    for _ in range(spec.ticks):
        view = world.observe(law.horizon)
        tissue.listen(view.known)
        tissue.think(world.bodies(labels, 2), view.known)
        world.step(tissue.flow_at(world.pos, labels))
        tissue.descend()
    assert world.harvest().mean().item() > 0.9


def test_a_slippery_world_without_slip_is_the_same_world():
    prob = torch.full((2, 12, 5), 0.2)
    plain, same, slow = Worlds(Spec(worlds=2), 3), Slippery(Spec(worlds=2), 3), Slippery(
        Spec(worlds=2), 3)
    slow.slip = 1.0
    start = slow.pos.clone()
    for world in (plain, same, slow):
        world.step(prob)
    assert torch.equal(plain.pos, same.pos) and torch.equal(slow.pos, start)
    law = arms.LAWS["full"]
    a = arms.run_tissue(arms.Build(), law, Spec(worlds=2, ticks=8), 3)
    b = review.run_build(arms.Build(), law, Spec(worlds=2, ticks=8), 3)
    assert torch.equal(a.pos, b.pos)


def test_phases_leave_only_one_half_of_the_sites_open_at_a_time():
    world = Slippery(Spec(worlds=3), 5, phase=20)
    plain = Worlds(Spec(worlds=3), 5)
    assert not (world.open_at & ~plain.open_at).any()
    for w in range(3):
        half = torch.tensor([c in review.compact_half(world.site[w].tolist(), 12)
                             for c in world.site[w].tolist()])
        for start in range(0, 80, 20):
            opens = world.open_at[w, :, start : start + 20].any(1)
            assert not (opens[half].any() and opens[~half].any())
    assert world.open_at.any() and world.next_open.min() > 0


def test_told_about_restores_the_law_of_motion():
    before = review.mechanism.push
    with review.told_about(0.5):
        moved = review.mechanism.push(torch.ones(1, 1, 2, 2), torch.full((1, 5, 1, 2, 2), 0.2))
        assert torch.allclose(moved, torch.ones(1, 1, 2, 2))  # mass is still conserved
        assert review.mechanism.push is not before
    assert review.mechanism.push is before
