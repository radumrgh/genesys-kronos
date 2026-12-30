"""Mortmain: the world is shared, the money is a gradient, the dead teach exactly."""

from __future__ import annotations

import numpy as np
import pytest

from kronos_lab.experiments.mortmain.mechanism import Mortmain, Settings
from kronos_lab.experiments.mortmain.world import (
    BACKGROUND,
    KINDS,
    PRACTICES,
    World,
    live,
    plan,
)


def bodies(*sets, width=PRACTICES):
    out = np.zeros((len(sets), width))
    for row, practices in enumerate(sets):
        out[row, list(practices)] = 1
    return out


def village(seed=0, width=PRACTICES, **settings):
    return Mortmain(width, np.random.default_rng(seed), Settings(**settings))


@pytest.mark.parametrize("kind", KINDS)
def test_the_same_seed_gives_the_same_world(kind):
    one, two, other = World(3, kind, 12), World(3, kind, 12), World(4, kind, 12)
    probe = np.random.default_rng(0).random((50, one.width)) < 0.2
    for name in ("value", "available", "luck"):
        assert np.array_equal(getattr(one, name), getattr(two, name))
        assert not np.array_equal(getattr(one, name), getattr(other, name))
    for t in (0, 11):
        assert np.array_equal(one.hazard(probe, t), two.hazard(probe, t))


def test_causes_change_halfway_but_not_all_of_them():
    world = World(0, "sparse", 12)
    before, after = world.causes(5), world.causes(6)
    same = (before == after).all(axis=1)
    assert 0 < same.sum() < len(before)


def test_the_planner_only_uses_what_is_available():
    world = World(0, "sparse", 2)
    value, offer = world.value, world.available[0]
    chosen = plan(lambda h: h @ value, value, offer, np.random.default_rng(0))
    assert (chosen.sum(axis=1) == 8).all()
    assert not (chosen.astype(bool) & ~offer).any()
    best = np.sort(np.where(offer, value, 0), axis=1)[:, -8:].sum(axis=1)
    assert np.allclose(chosen @ value, best, rtol=0.05)


def test_settlement_is_the_exact_gradient_of_the_log_likelihood():
    v = village()
    rng = np.random.default_rng(1)
    v.creed[:5] = bodies([0], [1, 2], [3, 4, 5], [1], [6, 7])
    v.quorum[:5] = v.creed[:5].sum(axis=1)
    v.wealth[:5] = [0.3, 1.0, 0.7, 0.2, 2.0]
    x = (rng.random((200, PRACTICES)) < 0.5).astype(float)
    died = rng.random(200) < 0.5

    def log_likelihood(wealth):
        alive = (1 - BACKGROUND) * np.exp(-v.covers(x)[:, :5] @ wealth)
        return np.where(died, np.log(1 - alive), np.log(alive)).sum()

    step = 1e-6 * np.eye(5)
    numeric = [
        (log_likelihood(v.wealth[:5] + e) - log_likelihood(v.wealth[:5] - e)) / 2e-6
        for e in step
    ]
    assert np.allclose(v.cash_flow(x, died)[:5], numeric, rtol=1e-4)


def test_schism_reduces_a_death_to_its_cause():
    """Survivors did everything the dead man did except the lethal pair together."""
    v = village(readings=512)
    dead = bodies(range(8))[0]
    survivors = bodies([0, *range(2, 8)], range(1, 8))
    creed = v.schism(dead, survivors)
    assert np.flatnonzero(creed).tolist() == [0, 1]


def test_a_village_finds_the_one_lethal_pair():
    world = World(0, "sparse", 40)
    pair = np.zeros((1, PRACTICES))
    pair[0, np.argsort(-world.value)[:2]] = 1
    world.phases = [pair, pair]
    v = village()
    log = live(v, world)
    assert v.price(pair)[0] > 0.5
    assert log["auc"][-1] > 0.95
    assert log["hazard"][-10:].mean() < BACKGROUND + 0.005
    assert (v.creed[v.wealth > 0] == pair).all(axis=1).any()
