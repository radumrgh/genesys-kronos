"""Shared-Fate Mind: the world is common, the code is exact, the ablations ablate."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from kronos_lab.experiments.shared_fate.mechanism import Policy, SharedFate, Village
from kronos_lab.experiments.shared_fate.world import REGIMES, Regime, make_world


def tiny_world(losses, strikes, start=(0, 1, 2, -1), heads=4, cells=1, items=3, stakes=None):
    """A world written by hand: who dies and which blight strikes are given."""
    regime = Regime("tiny", heads=heads, cells=cells, items=items, gens=len(losses), rediscover=0.0)
    world = make_world(regime, seed=0)
    gens = len(losses)
    return dataclasses.replace(
        world,
        start=np.array(start),
        losses=tuple(np.array(lost, dtype=int) for lost in losses),
        strikes=np.array(strikes).reshape(gens, 1),
        stakes=np.ones(items) if stakes is None else np.array(stakes, dtype=float),
        foods=world.foods[:, :1],
        luck=world.luck[:, :1],
    )


def test_same_seed_gives_the_same_world_and_another_seed_does_not():
    for regime in REGIMES.values():
        a, b, c = make_world(regime, 5), make_world(regime, 5), make_world(regime, 6)
        assert a.tables == b.tables and a.tables != c.tables
        assert all(np.array_equal(x, y) for x, y in zip(a.losses, b.losses, strict=True))
        for name in ("start", "stakes", "strikes", "foods", "luck", "partner"):
            assert np.array_equal(getattr(a, name), getattr(b, name))


def test_target_world_meets_the_pressures_the_idea_needs():
    regime = REGIMES["target"]
    world = make_world(regime, 3)
    n = regime.heads * regime.cells
    assert regime.items == 0.75 * n  # memory too scarce to keep two copies
    lifetime = n / np.mean([len(lost) for lost in world.losses])
    assert regime.items / regime.blights > lifetime  # reuse comes later than death
    # A table says nothing without its bits: eating blindly loses energy.
    assert np.mean([world.forage(t, b, eat_all=True) for t in range(50) for b in range(3)]) < 0


def test_fate_mates_die_together_and_pairs_are_redrawn():
    world = make_world(REGIMES["shifting"], 3)
    cells = world.regime.cells
    for t, lost in enumerate(world.losses):
        whole = [h for h in range(world.regime.heads) if np.sum(lost // cells == h) == cells]
        assert any(world.partner[t][h] in whole for h in whole)
    redraw = world.regime.redraw
    assert np.array_equal(world.partner[0], world.partner[redraw - 1])
    assert not np.array_equal(world.partner[0], world.partner[redraw])


def test_parity_restores_exactly_what_a_dead_head_held():
    """Three heads hold one table each, a blank fourth head stores their XOR."""
    for dead in range(4):
        village = Village(tiny_world([[], [dead]], [0, dead % 3]), Policy(max_partners=3, horizon=1.0))
        village.step(0)
        assert sorted(village.circles[0]) == [0, 1, 2, 3]
        before = list(village.content)
        assert before[3] == before[0] ^ before[1] ^ before[2]
        assert before[:3] == list(village.world.tables)
        village.step(1)
        assert village.content == before
        assert village.log[1]["energy"] == 1.0


def test_two_deaths_in_one_circle_are_beyond_repair():
    village = Village(tiny_world([[], [0, 1]], [0, 0]), Policy(max_partners=3, horizon=1.0))
    village.step(0)
    village.step(1)
    assert village.known == {2}
    assert village.log[1]["energy"] == 0.0


def test_council_acts_on_a_table_that_no_head_holds():
    village = Village(tiny_world([[]], [1]), Policy(sleep=False, max_partners=0))
    a, b, c = village.world.tables
    village.overwrite(0, a ^ b, 0b011)
    village.overwrite(1, c, 0b100)
    village.overwrite(2, b ^ c, 0b110)
    village.step(0)
    assert village.log[0]["energy"] == 1.0
    assert village.log[0]["messages"] == 2  # both heads of the council must speak
    assert village.headless_share() == pytest.approx(2 / 3)


def test_shared_fate_is_inferred_from_losses_alone():
    fate = SharedFate(6)
    rng = np.random.default_rng(0)
    for _ in range(60):
        fate.observe(np.array([[0, 1], [2, 3], [4, 5]][rng.integers(3)]))
    assert fate.rho[0, 1] > 0.8 and fate.rho[0, 2] == 0.0


@pytest.mark.parametrize("regime", ["target", "shifting"])
def test_payloads_tags_and_circles_stay_consistent(regime):
    world = make_world(dataclasses.replace(REGIMES[regime], gens=30), 7)
    village = Village(world, Policy())
    for t in range(30):
        village.step(t)
        for content, tag in zip(village.content, village.tags, strict=True):
            expected = 0
            for m, table in enumerate(world.tables):
                if tag >> m & 1:
                    expected ^= table
            assert content == expected
        cover = np.zeros(village.size, int)
        for circle in village.circles:
            total = 0
            for cell in circle:
                total ^= village.content[cell]
                cover[cell] += 1
            assert total == 0
        assert np.array_equal(cover, village.cover)
