"""The contract for a mind of one person, and what passes between lives."""

import numpy as np
import pytest

from kronos_world.minds import Arm, PersonalMind, cook, rest
from kronos_world.run import Run, run, scale_ends, score
from tests.world.minds_for_tests import Heir, LittleWatcher

LITTLE = Arm("little", LittleWatcher)
LONELY = Arm("lonely", LittleWatcher, {"watch_chance": 0.0, "watch_chance_young": 0.0})
HEIR = Arm("heir", Heir)


def test_the_contract_is_enough_for_a_watching_learner():
    """It learns more than instinct, and more from others than by itself."""
    length = {"ticks": 2000, "warmup": 800}
    ends = scale_ends(103, **length)
    little, lonely, rule = (
        score(run(arm, 103, **length)["food"], ends) for arm in (LITTLE, LONELY, "rule")
    )
    assert little > lonely + 0.1
    assert lonely > rule + 0.1


def test_everybody_gets_only_their_own_news_and_a_stream_of_their_own():
    class Diary(LittleWatcher):
        def setup(self):
            super().setup()
            self.news = []
            self.first = self.random.random()

        def learn(self, news):
            self.news.append(news)
            super().learn(news)

    going = Run(Arm("diary", Diary), 2).advance(400)
    minds = going.mind.minds
    assert sum(len(mind.news) for mind in minds) > 1000
    for person, mind in enumerate(minds):
        assert mind.eyes.me == person
        assert {news.person for news in mind.news} <= {person}
    assert len({mind.first for mind in minds}) == len(minds)


def test_a_newcomer_starts_with_an_empty_head_unless_a_hook_fills_it():
    going = Run(LITTLE, 2)
    born = 0
    while not born:
        before = list(going.mind.minds)
        going.advance(1)
        for person, mind in enumerate(going.mind.minds):
            if mind is not before[person]:
                born += 1
                assert mind.pots == [] and going.valley.age[person] == 0
    assert going.valley.estate.numbers_given == going.valley.estate.numbers_left == 0


def test_what_passes_between_lives_is_counted_and_kept_by_the_village():
    going = Run(HEIR, 103, warmup=100).advance(1500)
    result, valley = going.result(), going.valley
    assert result["gift_numbers"] == valley.births > 5
    assert result["testament_numbers"] == 2 * valley.deaths > 0
    standing = valley.estate.testaments
    assert len(standing) == 3  # the oldest gave way
    assert [t.tick for t in standing] == sorted(t.tick for t in standing)
    age, energy = standing[-1].numbers
    assert age > 0 and energy < 3
    gift, shown = next(m.inherited for m in going.mind.minds[::-1] if m.inherited is not None)
    assert len(gift) <= 1 and len(shown) <= 3
    assert result["testament_numbers_shown"] > 0


def one_person_gives(**hooks):
    kind = type("Giver", (Heir,), hooks)
    return Run(Arm("giver", kind), 103)


@pytest.mark.parametrize(
    "hooks",
    [
        {"testament": lambda self: [1.0, 2.0, 3.0]},  # more than the two it states
        {"testament": lambda self: [np.nan]},
        {"testament": lambda self: [{"not": "a number"}]},
        {"gift": lambda self: [1.0, 2.0]},
    ],
)
def test_more_than_the_stated_size_or_other_things_than_numbers_are_refused(hooks):
    with pytest.raises((ValueError, TypeError)):
        one_person_gives(**hooks).advance(1500)


def test_what_passed_cannot_be_changed_afterwards():
    going = Run(HEIR, 2).advance(900)
    with pytest.raises(ValueError):
        going.valley.estate.testaments[0].numbers[0] = 5


def test_a_misspelt_setting_is_refused():
    for settings in ({"watch_chanse": 0.5}, {"decide": 3}, {"_settings": 1}):
        with pytest.raises(TypeError, match="no setting"):
            Run(Arm("little", LittleWatcher, settings), 0)


def test_a_plan_is_carried_out_one_action_per_free_tick():
    calls = []

    class Planner(PersonalMind):
        def decide(self):
            calls.append((self.eyes.me, self.eyes.tick))
            return cook(0, [3, 4]) if self.eyes.me == 0 else rest(50)

    going = Run(Arm("planner", Planner), 2).advance(17)
    assert [tick for me, tick in calls if me == 0] == [0, 8, 16]
    assert going.valley.pots == 2


def test_a_plan_that_cannot_be_carried_out_is_refused():
    class Idle(PersonalMind):
        def decide(self):
            return []

    with pytest.raises(ValueError, match="empty plan"):
        Run(Arm("idle", Idle), 1).advance(1)
    with pytest.raises(ValueError, match="at most 5"):
        cook(0, [1, 2, 3, 4, 5, 6])
    assert len(cook(0, [1, -1, 3, -1, -1, -1])) == 4  # unused steps do not count
