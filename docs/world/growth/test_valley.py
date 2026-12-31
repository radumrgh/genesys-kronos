"""python -m pytest test_valley.py   (about half a minute)"""
import numpy as np
import pytest

from frozen import agents, arms, world
from minds import MINDS, make
from valley import Land, Valley


def food(valley, mind, ticks):
    total = []
    for _ in range(ticks):
        kind, arg, note = mind.act()
        news, born = valley.step(kind, arg, note)
        mind.after(news, born)
        total.append(valley.made.sum())
    return np.array(total)


@pytest.mark.parametrize("name", ["random", "oracle", "rule", "alone", "watch", "both", "imitator", "table", "net", "net2", "told_prior", "told_pooled"])
def test_without_the_new_parts_it_is_the_prototype(name):
    ticks = 700 if name in ("table", "net", "net2", "told_pooled") else 1500
    old = world.Craft(101, world.Cfg(fixed_pits=True))
    cls, settings = arms.ARMS[name]
    new = Valley(101, Land())
    expected = food(old, cls(old, 101, **dict(settings)), ticks)
    assert (food(new, make(name, new, 101), ticks) == expected).all()
    assert (old.alive == new.alive).all() and old.births == new.births and old.deaths == new.deaths


def test_the_ground_settles_where_the_law_says():
    valley = Valley(100, Land(N=200, land=4.0, recover=100))
    sizes = []
    for _ in range(1500):
        valley.stock[:] = 1e9
        valley._dig(np.arange(4), np.zeros(200, int))
        sizes.append(valley.ground[0])
    assert np.isclose(sizes[-1], 0.5, atol=0.01)
    assert np.ptp(valley.ground) == 0


@pytest.mark.parametrize("diggers, size", [(1, 1.0), (2, 1.0), (4, 0.5), (8, 0.25)])
def test_a_pit_feeds_so_many_and_beyond_that_roots_shrink(diggers, size):
    valley = Valley(100, Land(N=200, feeds=12.0, recover=100))
    for _ in range(1500):
        valley.stock[:] = 1e9
        valley._dig(np.arange(diggers), np.zeros(200, int))
    assert np.isclose(valley.ground[0], size, atol=0.03) and np.allclose(valley.ground[1:], 1)


@pytest.mark.parametrize("crowd, every", [(5, 1), (50, 10), (200, 9)])
def test_a_crowd_that_digs_at_once_cannot_take_more_than_grows(crowd, every):
    valley = Valley(100, Land(N=200, feeds=6.0, recover=100))
    taken, ticks = 0.0, 3000
    for tick in range(ticks):
        valley.stock[:] = 1e9
        diggers = np.arange(crowd) if tick % every == 0 else np.zeros(0, int)
        valley._dig(diggers, np.zeros(200, int))
        taken += valley.root_size[diggers].sum()
    full_ground = 100  # what one pit holds when rested: feeds / 6 * recover
    assert 0.9 * ticks <= taken <= ticks + full_ground


@pytest.mark.parametrize("whole, lost", [(True, 1.0), (False, 0.25)])
def test_what_a_pit_loses_per_dig(whole, lost):
    valley = Valley(100, Land(N=200, feeds=6.0, whole_roots=whole))
    valley.stock[:] = 1000.0
    valley.ground[:] = 0.25
    valley._dig(np.arange(1), np.zeros(200, int))
    assert np.isclose(1000 - valley.stock[0], lost, atol=0.02) and valley.stock[1] == 1000


@pytest.mark.parametrize("name", ["rule", "alone", "watch", "imitator", "table", "net", "oracle", "told_prior", "told_pooled"])
def test_every_mind_leaves_a_pit_with_tiny_roots(name):
    valley = Valley(100, Land(N=200, feeds=6.0))
    mind = make(name, valley, 100)
    for _ in range(60):
        news, born = valley.step(*mind.act())
        mind.after(news, born)
    valley.ground[:] = 0.01
    valley.ground[3] = 1.0
    chosen = [plan[0][1] for plan in (mind.decide(i) for i in range(50)) if plan[0][0] == world.GATHER]
    if name == "imitator":  # it holds one recipe and moves only when it sees something better
        slot = [valley.pit_id[0], np.array([1, -1, -1, -1, -1]), 0.3, valley.look[0]]
        assert mind.v([valley.pit_id[3], *slot[1:3]]) > 50 * mind.v(slot)
    else:
        assert np.mean(np.array(chosen) == 3) > 0.8


def test_energy_is_neither_made_nor_lost():
    config = Land(N=200, land=5.0)
    valley = Valley(102, config)
    mind = make("watch", valley, 102)
    for _ in range(600):
        before, alive = valley.e[valley.alive].sum(), valley.alive.sum()
        births, migrants, wasted = valley.births, valley.migrants, valley.wasted
        kind, arg, note = mind.act()
        news, born = valley.step(kind, arg, note)
        mind.after(news, born)
        dead = valley.just_died
        now = valley.e[valley.alive].sum() + sum(valley.e[q] for q in np.flatnonzero(dead) if not valley.alive[q])
        gained = valley.made.sum() - (valley.wasted - wasted) - alive * config.burn + (valley.migrants - migrants)
        assert np.isclose(now - before, gained), (valley.births - births)


def test_the_tired_ground_is_hidden_from_minds():
    valley = Valley(100, Land(N=200, land=5.0))
    with pytest.raises(AttributeError):
        agents.Eyes(valley).ground
    assert set(MINDS) >= {"rule", "alone", "watch", "net2"}
