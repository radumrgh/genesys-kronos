"""The rules of the valley, each checked where the answer is known."""

import numpy as np
import pytest

from kronos_world.physics import MAX_STEPS, Config, Physics, best_recipe
from kronos_world.valley import (
    FINISH,
    GATHER,
    HAS_READ,
    READ,
    REST,
    SAW,
    WATCH,
    WORK,
    WORN,
    WRITE,
    Inscription,
    Valley,
)

PEOPLE = Config().people


def orders(**each):
    """Everybody rests, except ``p3=(WATCH, 4)`` and the like."""
    kind, argument = np.full(PEOPLE, REST), np.zeros(PEOPLE, int)
    for person, (action, value) in each.items():
        kind[int(person[1:])], argument[int(person[1:])] = action, value
    return kind, argument


def eat(valley, person, place, codes):
    """Cook one pot from start to end; returns the news of the last tick."""
    who = f"p{person}"
    valley.step(*orders(**{who: (GATHER, place)}))
    while valley.busy[person]:
        valley.step(*orders())
    for code in codes:
        valley.step(*orders(**{who: (WORK, code)}))
    return valley.step(*orders(**{who: (FINISH, 0)}))[0]


def test_a_pot_takes_six_ticks_and_one_per_treatment():
    valley = Valley(3)
    (news,) = eat(valley, 0, 2, [4, 7, 1])
    assert valley.tick == 5 + 3 + 1
    assert news.person == news.source == 0
    assert news.pit == valley.pit_number[2]
    assert news.recipe.tolist() == [4, 7, 1, -1, -1]
    assert valley.made[0] == news.food > 0


def test_food_without_noise_follows_the_written_equations():
    config = Config(batch_noise=0.0, luck=0.0)
    valley = Valley(3, config)
    p, x = valley.physics, valley.pit_condition[1].astype(float)
    (news,) = eat(valley, 0, 1, [4, 7])
    for treatment, dose in ((2, 0.6), (3, 1.3)):
        g = 1 / (1 + np.exp(-4.0 * (p.sense[treatment] @ x - p.threshold[treatment])))
        x = x + dose * (g * p.push[treatment] + (1 - g) * p.other_push[treatment])
    assert news.food == pytest.approx(0.03 + (1 + x @ x / 1.8**2) ** -2, rel=1e-5)


def test_the_search_finds_the_best_of_all_recipes():
    config = Config(batch_noise=0.0)
    physics = Physics(5, config)
    condition = physics.pit(0)[0]
    recipe, rate = best_recipe(physics, condition)
    random = np.random.default_rng(0)
    others = random.integers(0, 12, (20_000, MAX_STEPS))
    others[np.arange(MAX_STEPS) >= random.integers(0, MAX_STEPS + 1, 20_000)[:, None]] = -1
    food = physics.cook(np.broadcast_to(condition, (20_000, 4)), others)
    assert rate >= (food / (6 + (others >= 0).sum(1))).max() - 1e-6
    assert rate == pytest.approx(float(physics.cook(condition, recipe)) / (6 + (recipe >= 0).sum()))


def test_energy_is_burned_capped_and_counted_as_waste():
    valley = Valley(3)
    valley.energy[0] = 2.999
    food = eat(valley, 0, 0, [])[0].food
    before = 2.999 - 5 * 0.01
    assert valley.energy[0] == pytest.approx(min(before + food, 3.0) - 0.01)
    assert valley.wasted[0] == pytest.approx(max(before + food - 3.0, 0))


def test_who_is_not_fed_starves_and_the_place_stays_empty_for_a_tick():
    valley = Valley(3)
    valley.lifespan[:] = 10_000
    valley.energy[:] = 1.0
    valley.energy[7] = 0.015
    valley.energy[8] = 2.5  # can afford a child
    valley.step(*orders())
    news, born = valley.step(*orders())
    assert valley.died.tolist() == valley.starved.tolist() == [7]
    assert not valley.alive[7] and born == []
    before = valley.energy[8]
    _, born = valley.step(*orders())
    assert born == [(7, 8)]
    assert valley.energy[8] == pytest.approx(before - 0.01 - 1)
    assert valley.births == 1 and valley.age[7] == 0


def test_a_watcher_sees_treatments_right_and_strengths_sometimes_wrong():
    valley = Valley(3, Config(migrant_chance=0))
    valley.lifespan[:] = 10_000
    eat(valley, 0, 0, [4, 7, 1])
    seen = []
    for _ in range(60):
        news, _ = valley.step(*orders(p1=(WATCH, 0), p2=(WATCH, 2), p3=(WATCH, 9)))
        assert [n.person for n in news] == [1]  # nothing to see at an own or an unused door
        assert news[0].how == SAW and news[0].source == 0
        seen.append(news[0])
    recipes = np.array([n.recipe for n in seen])
    assert (recipes[:, :3] // 2 == [2, 3, 0]).all() and (recipes[:, 3:] == -1).all()
    wrong = (recipes[:, :3] != [4, 7, 1]).mean()
    assert 0.05 < wrong < 0.25  # a shift out of range is clipped, so half of 25%
    assert len({n.food for n in seen}) == 60


def test_a_tablet_says_what_was_written_until_weather_wipes_it():
    valley = Valley(3)
    note = {0: Inscription(np.array([1.0, 2.0]), 77, np.array([3, 1, -1, -1, -1]), 9.0)}
    valley.step(*orders(p0=(WRITE, 0)), note)
    assert valley.busy[0] == 5
    (news,), _ = valley.step(*orders(p1=(READ, 0)))
    assert (news.how, news.pit, news.food) == (HAS_READ, 77, 9.0)
    assert news.recipe[0] in (3, WORN)
    for _ in range(300):
        valley.tablet_worn[0, 4] = False  # keeps it standing
        valley.step(*orders())
    assert WORN in valley.step(*orders(p2=(READ, 0)))[0][0].recipe or not valley.alive[2]


def test_orders_outside_the_valley_are_refused():
    valley = Valley(3)
    for action, value in ((GATHER, 6), (WATCH, -1), (READ, 40)):
        with pytest.raises(ValueError):
            valley.step(*orders(p0=(action, value)))


def test_an_unknown_action_is_refused():
    for action in (-1, 7):
        with pytest.raises(ValueError, match="action"):
            Valley(3).step(*orders(p0=(action, 0)))


def test_a_valley_needs_people_and_pits():
    for wrong in ({"people": 0}, {"open_pits": 0}, {"tablet_places": -1}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            Config(**wrong)


def test_where_no_tablet_can_stand_writing_only_costs_time():
    valley = Valley(3, Config(tablet_places=0))
    note = {0: Inscription(np.zeros(2), 0, np.array([3, -1, -1, -1, -1]), 1.0)}
    news, _ = valley.step(*orders(p0=(WRITE, 0)), note)
    assert news == [] and valley.busy[0] == 5


def test_the_nth_pit_is_the_same_whatever_people_do():
    """Paired runs may only differ by behaviour."""
    idle, busy = Valley(4), Valley(4, Config(pit_stock=40.0))
    pits = {}
    for tick in range(600):
        idle.step(*orders())
        kind = np.full(PEOPLE, GATHER if tick % 7 == 0 else REST)
        busy.step(kind, np.arange(PEOPLE) % 6)
        for place in range(6):
            number = int(busy.pit_number[place])
            seen = (*busy.pit_condition[place], *busy.pit_look[place])
            assert pits.setdefault(number, seen) == seen
    assert busy.pits_opened > 30
    for number, seen in pits.items():
        condition, look = idle.physics.pit(number)
        assert (*condition, *look) == seen
