"""Shared-Fate Mind: the world is common, the code is exact, the ablations ablate."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from kronos_lab.experiments.shared_fate import EXPERIMENT, MEMORY, VILLAGE_ARMS, build, run
from kronos_lab.experiments.shared_fate.controls import Copying, Rule, Specialists, StorageRule
from kronos_lab.experiments.shared_fate.mechanism import Policy, SharedFate, Village
from kronos_lab.experiments.shared_fate.tuning import GRIDS, Apprentice, fit_predictor, watch_losses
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


# --- arms, controls and ablations ---------------------------------------------


def lived(arm, regime="target", gens=25, seed=11):
    village = build(arm, dataclasses.replace(REGIMES[regime], gens=gens), seed)
    for t in range(gens):
        village.step(t)
    return village


def heads_of(village, circle):
    return [int(village.skull[c]) for c in circle]


def with_boat(village, a=0, b=1, trips=20):
    """Teach the statistic that heads a and b always die together."""
    for t in range(trips):
        pair = (a, b) if t % 2 else (2, 2)
        village.fate.observe(np.flatnonzero(np.isin(village.skull, pair)))
    return village


def test_every_arm_gets_the_same_world_and_the_same_losses():
    worlds = [build(arm, REGIMES["shifting"], 4).world for arm in VILLAGE_ARMS]
    for world in worlds[1:]:
        assert world.tables == worlds[0].tables
        assert all(map(np.array_equal, world.losses, worlds[0].losses))
        for name in ("start", "stakes", "strikes", "foods", "luck", "partner"):
            assert np.array_equal(getattr(world, name), getattr(worlds[0], name))


def test_tuned_arms_had_the_same_budget():
    assert {len(grid) for grid in GRIDS.values()} == {12}
    assert set(GRIDS) == set(MEMORY["configs"])


def test_blind_cannot_tell_a_fate_mate_from_a_stranger():
    for arm, avoids in (("full", True), ("blind", False)):
        with_mate = 0
        for seed in range(12):
            village = with_boat(build(arm, REGIMES["target"], seed))
            _, partners = village.grow(0, village.at_risk())
            assert partners
            with_mate += 1 in heads_of(village, partners)
        assert (with_mate == 0) == avoids


def test_reach_limits_where_circles_may_go():
    inside, outside, full = lived("inside"), lived("outside"), lived("full")
    assert inside.circles and outside.circles
    assert all(len(set(heads_of(inside, c))) == 1 for c in inside.circles)
    assert all(len(set(heads_of(outside, c))) > 1 for c in outside.circles)
    assert any(len(c) > 2 for c in full.circles)


def test_copying_arms_never_mix_tables():
    assert {len(c) for c in lived("copy").circles} == {2}
    for arm in ("copy", "specialists"):
        assert max(tag.bit_count() for tag in lived(arm).tags) == 1


def test_specialists_copy_to_a_head_that_will_not_die_with_the_source():
    village = with_boat(build("specialists", REGIMES["target"], 2))
    best = next(int(village.bare[c]) for c in range(6, 12) if village.bare[c] >= 0)
    village.value[:] = 0.5
    village.value[best] = 5.0  # the dearest table sits with the fate-mate
    for cell, takes in ((0, False), (30, True)):
        village.overwrite(cell, 0, 0)
        village.fill(cell)
        assert village.bare[cell] >= 0 and (village.bare[cell] == best) == takes


def test_storage_rule_mends_before_it_builds():
    village = build("storage_rule", REGIMES["target"], 3)
    village.repair()
    circle = list(village.circles[0])
    before = village.content[circle[1]]
    village.lose(np.array([circle[1]]))
    village.repair()
    assert before in village.content
    assert {len(c) for c in village.circles} <= {village.rule.partners + 1}


def test_removing_value_council_and_sleep_changes_the_computation(monkeypatch):
    assert np.all(lived("no_value").value == 1.0) and np.any(lived("full").value != 1.0)

    village = build("no_council", REGIMES["target"], 1)
    village.overwrite(0, village.content[1] ^ village.content[2], village.tags[1] ^ village.tags[2])
    village.decoded = {5: 0b11}
    assert village.consult(5) == (None, 0)

    calls = []
    monkeypatch.setattr(Village, "dream", lambda self: calls.append(1))
    lived("no_sleep", gens=3)
    assert not calls
    lived("full", gens=3)
    assert len(calls) == 3


def test_without_memory_there_is_nothing_to_act_on():
    assert run("no_memory", 0, "smoke")["net_target"] == 0.0


def test_perfect_code_bounds_every_arm():
    for name in ("target", "shifting"):
        regime = dataclasses.replace(REGIMES[name], gens=20)
        bound = build("perfect_code", regime, 0).run()["net"]
        for arm in ("full", "copy", "specialists", "storage_rule"):
            assert build(arm, regime, 0).run()["net"] < bound


def test_predictor_learns_from_losses_that_fate_mates_are_a_bad_circle():
    phi, repaired = watch_losses(Policy(max_partners=5), seeds=[0], gens=60, explore=0.5)
    theta = fit_predictor(phi, repaired)
    assert 0.1 < repaired.mean() < 0.95
    village = with_boat(Village(make_world(REGIMES["target"], 0), Policy(theta=tuple(theta))))
    strangers, mates = village.describe(0, [20, 30]), village.describe(0, [6, 30])
    assert strangers @ theta > mates @ theta + 1.0


def test_a_run_is_a_pure_function_of_its_arguments():
    assert run("storage_rule", 1, "smoke") == run("storage_rule", 1, "smoke")
    assert lived("full", gens=10).log == lived("full", gens=10).log


def test_protection_by_a_circle_that_shares_a_fate_does_not_count():
    """Found while tuning: copies piled up in one head and were counted as safe."""
    village = with_boat(build("full", REGIMES["target"], 2))
    cells = [c for c in range(village.size) if village.bare[c] >= 0]
    first = [c for c in cells if village.skull[c] == 0]
    mate, far = (next(c for c in cells if village.skull[c] == h) for h in (1, 5))
    worth = village.worth()
    village.join([first[0], mate])
    village.join([first[1], far])
    risk = village.at_risk()
    assert risk[first[1]] / worth[first[1]] < risk[first[0]] / worth[first[0]] - 0.2


@pytest.mark.parametrize(
    "make",
    [
        lambda world: Village(world, Policy(max_partners=5)),
        lambda world: Village(world, Policy(max_partners=1)),
        lambda world: Specialists(world, Copying()),
        lambda world: StorageRule(world, Rule()),
    ],
    ids=["coding", "copying", "specialists", "storage_rule"],
)
def test_ample_memory_keeps_nearly_everything(make):
    """With default settings: tuning for scarce memory may let cheap tables go."""
    village = make(make_world(dataclasses.replace(REGIMES["roomy"], gens=50), 1))
    for t in range(50):
        village.step(t)
    assert np.mean([row["recall"] for row in village.log[25:]]) > 0.97


def test_each_member_lost_with_a_new_circle_is_one_example():
    """Found while tuning: long-lived circles were counted at every loss, and a
    double loss counted once although neither member came back."""
    once = Apprentice(tiny_world([[], [0], [1], [2]], [0, 0, 0, 0]), Policy(), explore=0.0)
    twice = Apprentice(tiny_world([[], [0, 1]], [0, 0]), Policy(), explore=0.0)
    for village in (once, twice):
        for t in range(village.world.regime.gens):
            village.step(t)
    assert [rebuilt for _, rebuilt in once.examples] == [True]
    assert [rebuilt for _, rebuilt in twice.examples] == [False, False]


def test_claims_are_not_softer_than_the_kill_test():
    needed = {(c.contender, c.opponent, c.metric): c.min_gain for c in EXPERIMENT.claims}
    assert needed[("full", "copy", "net_target")] >= 0.05
    assert needed[("full", "specialists", "net_target")] >= 0.05
    assert needed[("full", "blind", "net_shifting")] >= 0.05
    assert needed[("full", None, "mate_mixing")] <= 0.5
    assert needed[("full", "no_memory", "net_target")] >= 0.1
    assert needed[("full", "inside", "net_target")] >= 0.1
    assert EXPERIMENT.full_seeds >= 20
