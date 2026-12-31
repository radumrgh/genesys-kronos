"""Ways in which one mind, or one run, could reach another without anybody meaning it."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kronos_world.checkpoint import settings_key
from kronos_world.gates import run_many
from kronos_world.minds import Arm, PersonalMind, cook, rest
from kronos_world.physics import Config, Physics
from kronos_world.reference import ToldPrinciples
from kronos_world.run import ARMS, ResumeError, Run
from kronos_world.valley import WRITE, Inscription, Valley

ROOT = Path(__file__).resolve().parents[2]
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


def test_equal_settings_have_equal_keys_in_every_process():
    code = """
from kronos_world.checkpoint import settings_key
one, other = ("".join(["po", "ol"]) for _ in range(2))
print(settings_key({"kinds": [{"dry", "soak", "grind"}], "a": one, "b": other}))
print(settings_key({"kinds": [{"grind", "dry", "soak"}], "a": one, "b": one}))"""
    keys = set()
    for salt in "123":
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                              text=True, check=True, env={**os.environ, "PYTHONHASHSEED": salt})
        keys |= set(done.stdout.split())
    assert len(keys) == 1


def test_settings_that_point_to_themselves_have_a_key():
    cyclic = Config()
    object.__setattr__(cyclic, "me", cyclic)
    assert settings_key({"x": cyclic}) == settings_key({"x": cyclic})


def test_a_mind_without_a_file_can_run_but_not_be_kept():
    """Nobody could tell later whether its code is still the same."""
    code = """
from kronos_world.gates import run_many
from kronos_world.minds import Arm, PersonalMind, rest
from kronos_world.run import Run
class Typed(PersonalMind):
    def decide(self): return rest()
arm = Arm("typed", Typed)
print(len(run_many([arm], [3], ticks=30, warmup=10)["typed"]))
try:
    Run(arm, 3).save("never")
except ValueError as error:
    print(error)"""
    for how in (["-c", code], ["-"]):
        done = subprocess.run([sys.executable, *how], cwd=ROOT, capture_output=True, text=True,
                              check=True, input=code)
        assert done.stdout.splitlines() == [
            "1", "Typed is not in a file, so its runs cannot be kept"]


@pytest.fixture
def small_project(tmp_path, monkeypatch):
    """A mind in one file, which uses others in every way an import can be written."""
    monkeypatch.syspath_prepend(tmp_path)
    folder = tmp_path / "craft_try"
    (folder / "deep").mkdir(parents=True)
    files = {
        "__init__.py": "",
        "mind.py": "import numpy, json\nfrom craft_try import first\nfrom . import second\n"
                   "from kronos_world.minds import PersonalMind, rest\n"
                   "class Mine(PersonalMind):\n    model = None\n"
                   "    def decide(self):\n        import craft_try.deep.late\n        return rest()\n",
        "first.py": "from .third import x\n",
        "second.py": "",
        "third.py": "x = 1\n",
        "deep/__init__.py": "",
        "deep/late.py": "",
        "model.py": "class Model:\n    size = 3\n",
        "unused.py": "",
    }
    for name, text in files.items():
        (folder / name).write_text(text)
    yield folder
    for name in [name for name in sys.modules if name.split(".")[0] == "craft_try"]:
        del sys.modules[name]


@pytest.mark.parametrize("changed, runs", [
    ("first.py", 2), ("second.py", 2), ("third.py", 2), ("deep/late.py", 2), ("model.py", 2),
    ("unused.py", 1),
])
def test_a_change_in_a_file_that_the_mind_uses_makes_its_old_runs_useless(
    small_project, changed, runs
):
    mind = importlib.import_module("craft_try.mind").Mine
    model = importlib.import_module("craft_try.model").Model()
    arm, told = Arm("mine", mind, {"model": model}), []
    Run(arm, 3).advance(5).save(small_project / "run")
    for _ in range(2):
        run_many([arm], [3], store=small_project / "runs", tell=told.append, **SHORT)
        (small_project / changed).write_text("# changed\n")
    assert len(told) == runs
    if runs == 2:
        with pytest.raises(ResumeError, match="code has changed"):
            Run.resume(small_project / "run", arm)


def test_a_mind_that_may_not_see_hidden_state_is_not_given_the_seed():
    """With it, all hidden physics could be computed."""
    seed = 987_654_321
    for arm in [arm for arm in ARMS.values() if arm.legal]:
        mind = Run(arm, seed).advance(5).mind
        assert not hasattr(mind, "seed")
        entropy = mind.random.bit_generator.seed_seq.entropy
        assert seed not in np.ravel(entropy).tolist()
    # The stream is still the one of the prototype.
    np.testing.assert_array_equal(
        Run("watch", seed).mind.random.random(9), np.random.default_rng([seed, 9]).random(9)
    )


def test_a_tablet_refuses_what_is_not_a_number():
    kind, argument = np.zeros(50, int), np.zeros(50, int)
    kind[0] = WRITE
    recipe = np.array([1, 2, -1, -1, -1])
    for look, food in (([np.nan, 0], 1.0), ([1e300, 0], 1.0), ([0, 0], np.inf), ([0, 0], np.nan)):
        with pytest.raises(ValueError, match="tablet"):
            Valley(3).step(kind, argument, {0: Inscription(np.array(look), 0, recipe, food)})
