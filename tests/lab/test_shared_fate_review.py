"""The reviewer's control, repairs and worlds do what they say."""

from __future__ import annotations

import dataclasses

import numpy as np

from kronos_lab.experiments.shared_fate import MEMORY
from kronos_lab.experiments.shared_fate.mechanism import Policy, Village
from kronos_lab.experiments.shared_fate.review import (
    ARMS,
    KeepsPlain,
    Librarian,
    Shelving,
    plague,
    strata,
)
from kronos_lab.experiments.shared_fate.world import REGIMES, make_world


def short(regime="target", gens=40, seed=3):
    return make_world(dataclasses.replace(REGIMES[regime], gens=gens), seed)


def test_librarian_keeps_the_dearest_tables_twice_and_never_mixes():
    village = Librarian(short(), Shelving(protect=20))
    for t in range(40):
        village.lose(village.world.losses[t])
        village.repair()
        held = village.holders()
        ranked = sorted(held, key=lambda item: -village.value[item])
        assert all(village.safe(held[item]) for item in ranked[:20])
        assert max(tag.bit_count() for tag in village.tags) == 1
        for cell, item in enumerate(village.bare.tolist()):
            assert item < 0 or village.content[cell] == village.world.tables[item]
        village.decode()
        village.act(t)


def test_librarian_moves_a_copy_that_comes_to_share_a_fate():
    village = Librarian(short(), Shelving(protect=30))
    village.repair()
    item, cells = next((i, c) for i, c in village.holders().items() if village.safe(c))
    a, b = (int(village.skull[c]) for c in cells[:2])
    for t in range(20):
        village.fate.observe(np.flatnonzero(np.isin(village.skull, (a, b) if t % 2 else (a + 20,))))
    village.value[item] = 50.0
    assert not village.safe(cells)
    village.repair()
    assert village.safe(village.holders()[item])


def test_keeps_plain_sleep_never_erases_the_last_plain_copy():
    for kind, erases in ((Village, True), (KeepsPlain, False)):
        policy = Policy(max_partners=5, theta=tuple(MEMORY["thetas"]["full"][0]), hold=0.0, worth=0.4, horizon=0.3)
        village, erased = kind(short(gens=40), policy), 0
        for t in range(40):
            village.lose(village.world.losses[t])
            village.repair()
            village.decode()
            before = {i for i in village.bare.tolist() if i >= 0}
            village.dream()
            erased += len(before - set(village.bare.tolist()))
            village.decode()
            village.act(t)
        assert (erased > 0) == erases


def test_new_worlds_change_only_who_is_lost():
    world = short(gens=300)
    usual = np.mean([len(lost) for lost in world.losses])
    for change in (strata, plague):
        other = change(world)
        assert other.tables is world.tables and other.strikes is world.strikes
        assert abs(np.mean([len(lost) for lost in other.losses]) - usual) < 0.6
        assert all(map(np.array_equal, other.losses, change(world).losses))


def test_every_reviewed_arm_had_twelve_settings():
    assert {len(settings) for _, settings in ARMS.values()} == {12}
