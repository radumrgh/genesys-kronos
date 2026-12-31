"""Ways in which one mind, or one run, could reach another without anybody meaning it."""

import json

import numpy as np
import pytest

from kronos_world.gates import run_many
from kronos_world.minds import Arm, PersonalMind, cook, rest
from kronos_world.physics import Config, Physics
from kronos_world.reference import ToldPrinciples
from kronos_world.run import Run
from kronos_world.valley import WRITE, Inscription, Valley

SHORT = {"ticks": 60, "warmup": 20}


class Resting(PersonalMind):
    weights = None

    def decide(self):
        return rest()


class Nostalgic(PersonalMind):
    """Keeps what it once saw and compares it with what is there now."""

    def setup(self):
        self.first = self.eyes.pit_look[0]

    def decide(self):
        same = np.array_equal(self.first, self.eyes.pit_look[0])
        return cook(0, [3] if same else [5, 7])


def test_the_world_cannot_be_changed_through_what_the_eyes_return():
    going = Run("watch", 1)
    before = going.valley.energy.copy()
    seen = going.mind.eyes[3].energy
    if seen.base is not None and isinstance(seen.base, np.ndarray):
        seen.base[3] = 2.5
    seen.flags.writeable = True
    seen[4] = 2.5
    np.testing.assert_array_equal(going.valley.energy, before)


def test_a_remembered_look_stays_as_it_was_seen():
    going = Run(Arm("nostalgic", Nostalgic), 1, config=Config(pit_stock=60.0))
    first = going.valley.pit_look[0].copy()
    going.advance(60)
    assert not np.array_equal(going.valley.pit_look[0], first)
    np.testing.assert_array_equal(going.mind.minds[0].first, first)


def test_a_mind_that_keeps_what_it_saw_can_be_resumed(tmp_path):
    arm = Arm("nostalgic", Nostalgic)
    going = Run(arm, 1, config=Config(pit_stock=60.0)).advance(30)
    going.save(tmp_path / "run")
    resumed = Run.resume(tmp_path / "run", arm)
    assert resumed.advance(200).fingerprint() == going.advance(200).fingerprint()


def test_a_setting_is_not_a_memory_shared_by_people_or_runs():
    class Writer(Resting):
        notes = None

        def decide(self):
            self.notes.append(self.eyes.me)
            return rest()

    arm = Arm("writer", Writer, {"notes": []})
    going = Run(arm, 1).advance(3)
    assert [len(mind.notes) for mind in going.mind.minds] == [3] * 50
    assert Run(arm, 1).mind.minds[0].notes == []


def test_a_testament_cannot_be_rewritten_by_who_reads_it():
    class Author(Resting):
        testament_size = 1

        def testament(self):
            return [1.0]

    going = Run(Arm("author", Author), 1).advance(300)
    with pytest.raises(ValueError):
        going.valley.estate.testaments[-1].numbers.flags.writeable = True


@pytest.mark.parametrize("place", [1000, 0])
def test_arms_with_different_arrays_do_not_share_stored_runs(tmp_path, place):
    told = []
    for value in (0.123456789, 0.123456788):  # equal in print; the middle is not even printed
        weights = np.zeros(2000)
        weights[place] = value
        arm = Arm("weighted", Resting, {"weights": weights})
        run_many([arm], [3], store=tmp_path / "runs", tell=told.append, **SHORT)
    assert len(told) == 2


def test_an_arm_with_an_array_or_a_fitted_guess_can_be_resumed(tmp_path):
    fitted = Physics(9, Config())
    for arm in (
        Arm("weighted", Resting, {"weights": np.arange(3.0)}),
        Arm("fitted", ToldPrinciples, {"physics": fitted, "learns_pits": False}),
    ):
        going = Run(arm, 3).advance(20)
        going.save(tmp_path / "run")
        resumed = Run.resume(tmp_path / "run", arm)
        assert resumed.advance(20).fingerprint() == going.advance(20).fingerprint()


def test_two_arms_of_one_name_are_refused():
    for arms in ([Arm("x", Resting), Arm("x", Nostalgic)], [Arm("random", Resting)]):
        with pytest.raises(ValueError, match="two arms"):
            run_many(arms, [3], **SHORT)


def test_a_store_whose_last_line_was_cut_off_is_still_of_use(tmp_path):
    store, told = tmp_path / "runs", []
    run_many(["rule"], [3, 4], store=store, **SHORT)
    store.write_text(store.read_text()[:-200])
    run_many(["rule"], [3, 4], store=store, tell=told.append, **SHORT)
    assert len(told) == 1
    assert [json.loads(line)["seed"] for line in store.read_text().splitlines()] == [3, 4]


def test_a_mind_cannot_change_what_is_measured():
    """The news it gets is its own to scribble on."""

    class Scribbler(PersonalMind):
        scribbles = False

        def decide(self):
            return cook(0, [3, 5, 7])

        def learn(self, news):
            if self.scribbles:
                news.recipe[:] = -1

    honest, scribbling = (
        Run(Arm("scribbler", Scribbler, {"scribbles": on}), 1).advance(100) for on in (False, True)
    )
    assert honest.fingerprint() == scribbling.fingerprint()
    assert honest.record.pit_rates == scribbling.record.pit_rates


def test_a_tablet_holds_a_recipe_and_not_five_free_numbers():
    valley = Valley(3)
    kind, argument = np.zeros(50, int), np.zeros(50, int)
    kind[0] = WRITE
    for recipe in ([10**17, 1, 2, 3, 4], [-2, 1, 1, 1, 1], [0.25, 1, 1, 1, 1], [1, 2]):
        with pytest.raises(ValueError, match="tablet"):
            valley.step(kind, argument, {0: Inscription(np.zeros(2), 0, np.array(recipe), 1.0)})
