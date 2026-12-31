"""Nothing hidden reaches a mind, and looking changes nothing."""

import gc

import numpy as np
import pytest

from kronos_world.eyes import KNOWN_RULES, VISIBLE, Eyes, HiddenError, visible_part
from kronos_world.minds import Arm, Mind, PersonalMind
from kronos_world.physics import Physics
from kronos_world.run import ARMS, Run
from kronos_world.valley import Valley
from tests.world.minds_for_tests import LittleWatcher


@pytest.fixture
def valley():
    return Valley(1)


def test_every_hidden_fact_raises(valley):
    eyes = Eyes(visible_part(valley), 3)
    hidden = {*vars(valley), *vars(valley.config), *vars(valley.physics)}
    hidden |= {"physics", "config", "random", "made", "step", "valley", "_valley"}
    hidden -= {*VISIBLE, *KNOWN_RULES, "clock"}
    assert {"pit_condition", "pit_stock", "last_food", "last_recipe", "lifespan", "push",
            "tablet_recipe", "hand_pit", "estate", "departure"} <= hidden
    for name in hidden:
        with pytest.raises(HiddenError):
            getattr(eyes, name)
    for name in (*VISIBLE, *KNOWN_RULES, "tick", "my_energy", "my_age"):
        getattr(eyes, name)


def reachable(start):
    """Every object that can be reached from another one, except through code."""
    found, queue = {}, [start]
    while queue:
        thing = queue.pop()
        if id(thing) in found or isinstance(thing, type) or callable(thing):
            continue
        found[id(thing)] = thing
        queue += gc.get_referents(thing)
        if isinstance(thing, np.ndarray) and thing.base is not None:
            queue.append(thing.base)
    return list(found.values())


def test_no_path_leads_from_the_eyes_to_the_valley(valley):
    things = reachable(Eyes(visible_part(valley), 3))
    assert not any(isinstance(thing, (Valley, Physics)) for thing in things)
    arrays = {id(thing) for thing in things if isinstance(thing, np.ndarray)}
    for name, value in vars(valley).items():
        if isinstance(value, np.ndarray):
            assert (id(value) in arrays) == (name in (*VISIBLE, "clock")), name


def test_the_mind_of_a_person_has_no_path_to_other_minds_or_the_valley():
    going = Run(Arm("little", LittleWatcher), 1).advance(300)
    minds = going.mind.minds
    for mind in minds[:5]:
        things = reachable(mind)
        assert not any(isinstance(thing, (Valley, Physics)) for thing in things)
        assert [thing for thing in things if isinstance(thing, PersonalMind)] == [mind]


def test_looking_cannot_change_the_world(valley):
    eyes = Eyes(visible_part(valley), 3)
    before = {name: getattr(valley, name).copy() for name in VISIBLE}
    for name in VISIBLE:
        getattr(eyes, name)[0] = 1
    eyes.neighbours_with_a_pot()
    for name in VISIBLE:
        np.testing.assert_array_equal(getattr(valley, name), before[name])


def test_the_view_follows_the_valley(valley):
    eyes = Eyes(visible_part(valley), 3)
    rest = np.zeros(50, int)
    for _ in range(4):
        valley.step(rest, rest)
    assert eyes.tick == 4
    assert eyes.my_energy == valley.energy[3] == pytest.approx(0.96)


@pytest.mark.parametrize("name", [n for n, arm in ARMS.items() if arm.legal])
def test_no_legal_rival_holds_the_valley(name):
    mind = Run(name, 1).advance(20).mind
    assert not any(isinstance(thing, (Valley, Physics)) for thing in reachable(mind))


def test_a_mind_that_sees_hidden_state_must_say_so(valley):
    class Quiet(Mind):
        needs_valley = True

    with pytest.raises(TypeError, match="must say so"):
        Quiet(valley, 0)
    for setting in ("needs_valley", "breaks_physics"):
        with pytest.raises(TypeError, match="belongs to the class"):
            Mind(valley, 0, **{setting: ""})
