"""Fast tests of the principles experiment: every part is checked where the answer is known."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from kronos_lab.experiments.principles import (
    EXPERIMENT, arms, controls, learners, planner, power, recipes, valley)
from kronos_lab.experiments.principles.adapter import PROTOTYPE, prototype, valley_of

NET = {"members": 2, "scale": "log", "doubt": 0.2, "blur": 0.0, "batch": 128, "steps": 5,
       "rate": 0.02, "decay": 0.01, "own": 1.0, "width": 8, "kinds": 2}


@pytest.fixture(scope="module")
def heap():
    """Pots of random recipes at six pits of one valley, without luck."""
    truth, rng = valley.physics(0), np.random.default_rng(0)
    rows = rng.integers(0, recipes.COUNT, 300)
    pit = rng.integers(0, 6, 300)
    chosen = recipes.table()[rows]
    food = truth.cook(np.array([truth.pit(p)[0] for p in pit]), chosen)
    return valley.heap(valley.Lesson(pit, chosen, food, {p: truth.pit(p)[1] for p in range(6)}))


# --- the door to the prototype ---------------------------------------------------


def test_the_prototype_gives_its_recorded_food_and_stays_untouched():
    before = sorted(os.listdir(PROTOTYPE))
    names = ("world", "agents", "arms", "go")
    loaded = {name: sys.modules.get(name) for name in names}  # other tests may have packages so named
    prototype.cache_clear()
    proto = prototype()
    kind, settings = proto.arms.ARMS["rule"]
    got = proto.agents.run(lambda w, s: kind(w, s, **settings), 6000, c=proto.config)
    recorded = [json.loads(line) for line in (PROTOTYPE / "final.jsonl").read_text().splitlines()]
    assert got["food"] == next(r["food"] for r in recorded if (
        r["stage"], r["arm"], r["seed"]) == ("base", "rule", 6000))
    assert sorted(os.listdir(PROTOTYPE)) == before
    assert Path(proto.world.__file__).parent == PROTOTYPE
    assert {name: sys.modules.get(name) for name in names} == loaded


def test_lab_seeds_lead_to_valleys_the_design_never_saw():
    assert min(valley_of(seed) for seed in range(1100)) > 100_000
    assert len({valley_of(seed) for seed in range(1100)}) == 1100


# --- recipes ---------------------------------------------------------------------


def test_every_recipe_has_one_number():
    table = recipes.table()
    assert len(table) == 271_453
    np.testing.assert_array_equal(recipes.number(table), np.arange(len(table)))


def test_one_change_reaches_exactly_the_neighbours():
    start = [3, 7, 7]
    expected = {tuple(start)}
    for j in range(4):
        for move in range(12):
            expected.add((*start[:j], move, *start[j:]))
            if j < 3:
                expected.add((*start[:j], move, *start[j + 1:]))
    expected |= {(7, 7), (3, 7), (7, 3, 7)}
    row = recipes.number(np.array([[*start, -1, -1]]))
    got = {tuple(int(a) for a in r if a >= 0) for r in recipes.table()[recipes.one_change(row)]}
    assert got == expected


@pytest.mark.parametrize("kind", ["recurrent", "small_state", "form_only"])
def test_shared_beginnings_give_the_same_as_walking_each_recipe(kind, heap):
    learner = learners.LEARNERS[kind](heap, 0, NET)
    rows = np.sort(np.random.default_rng(1).choice(recipes.COUNT, 500, replace=False))
    look = np.array([2.0, -1.5])
    near = torch.tensor(look - learner.middle, dtype=torch.float32)
    state = learner.start(near.expand(learner.members, len(rows), 2), None)
    for move in torch.tensor(recipes.table()[rows]).T:
        after = learner.step(state, move.clamp(min=0).expand(learner.members, -1))
        state = torch.where((move >= 0)[None, :, None], after, state)
    torch.testing.assert_close(learner.promises(look, rows), learner.scale.food(learner.end(state)))


# --- lessons ---------------------------------------------------------------------


def test_equal_pots_are_put_together():
    lesson = valley.Lesson(np.array([4, 4, 2]), np.array([[1, -1, -1, -1, -1]] * 3),
                           np.array([0.2, 0.4, 0.9]), {4: np.zeros(2), 2: np.ones(2)})
    got = valley.heap(lesson)
    np.testing.assert_array_equal(got.count, [1, 2])
    np.testing.assert_allclose(got.food, [0.9, 0.3])
    np.testing.assert_allclose(got.log_food[1], np.log(0.08) / 2)
    np.testing.assert_array_equal(got.look[:, 0], [1, 0])


# --- villagers with a plan -------------------------------------------------------


def test_villagers_see_only_what_people_can_see():
    kind = valley.followers(lambda look: (np.full(5, -1), 0.1))
    villagers = kind(prototype().world.Craft(0, prototype().config), 0)
    assert villagers.w.look.shape == (6, 2)
    for hidden in ("pit_x", "ph", "stock"):
        with pytest.raises(AttributeError):
            getattr(villagers.w, hidden)


def test_the_plan_with_the_true_principles_equals_the_prototypes_villagers():
    """``told_prior`` averages 800 guesses of the root, so its recipe may differ now and then."""
    truth = valley.physics(3)
    ours = valley.village_with(controls.told_plan(truth), 3, 600)
    theirs = valley.village("told_prior", 3, 600)
    assert ours["score"] == pytest.approx(theirs["score"], abs=0.35)
    assert ours["fresh"] > 0.4


def test_villagers_dig_where_most_is_promised():
    kind = valley.followers(lambda look: (np.full(5, -1), float(look[0])))
    world = prototype().world.Craft(0, prototype().config)
    actions = kind(world, 0).decide(0)
    assert actions[0][1] == int(world.look[:, 0].argmax())


# --- planner ---------------------------------------------------------------------


class Fixed:
    """Promises food 0.5 for every recipe of ``sure`` and 0.6 or 0.8 for one that is unsure."""

    def __init__(self, sure, unsure):
        self.sure, self.unsure = sure, unsure

    def promises(self, look, rows):
        food = np.zeros((2, len(rows)), np.float32)
        food[:, rows == self.sure] = 0.5
        food[:, rows == self.unsure] = [[0.4], [0.8]]
        return torch.tensor(food)


def test_caution_lowers_unsure_promises_and_reach_keeps_to_what_was_eaten(heap):
    eaten = recipes.number(heap.recipe)[recipes.ticks()[recipes.number(heap.recipe)] == 11]
    beyond = recipes.within(eaten[:1], 1)
    beyond = next(r for r in beyond if r not in recipes.number(heap.recipe)
                  and recipes.ticks()[r] == 11)
    learner = Fixed(eaten[0], beyond)
    plans = planner.planners(learner, heap, [(0.0, 1), (2.0, 1), (0.0, 0)])
    cooked = {guard: recipes.number(plan(np.zeros(2))[0])[0] for guard, plan in plans.items()}
    assert cooked == {(0.0, 1): beyond, (2.0, 1): eaten[0], (0.0, 0): eaten[0]}


# --- learners and controls -------------------------------------------------------


def test_told_the_form_and_the_numbers_a_learner_is_the_true_physics(heap):
    """Shows that ``form_only`` really is the prototype's process."""
    truth = valley.physics(0)
    learner = learners.FormOnly(heap, 0, {**NET, "steps": 1})
    root = np.array([2.2, -1.9, 1.5, -1.2])
    learner.middle, learner.rest = root[:2], torch.tensor(root, dtype=torch.float32).expand(2, 1, 4)
    learner.push, learner.other, learner.line = (
        torch.tensor(a).expand(2, -1, -1) for a in (truth.B, truth.B2, truth.G))
    learner.edge = torch.tensor(truth.H).expand(2, -1)
    rows = np.arange(0, recipes.COUNT, 997)
    food = truth.cook(np.tile(root.astype("f4"), (len(rows), 1)), recipes.table()[rows])
    np.testing.assert_allclose(learner.promises(root[:2], rows)[0], food, rtol=1e-3)


@pytest.mark.parametrize("kind", ["features", "recurrent", "regimes", "small_state"])
def test_every_net_learns_the_pots_it_is_given(kind, heap):
    settings = {**NET, "width": 16, "decay": 0.0, "steps": 400, "own": 0.01}
    learner = learners.LEARNERS[kind](heap, 0, settings)
    every = torch.arange(len(heap.count)).expand(2, -1)
    look = torch.tensor(heap.look - learner.middle, dtype=torch.float32)[every]
    with torch.no_grad():
        error = (learner.guess(look, every).numpy() - learner.scale.target) ** 2
    assert error.mean() < 0.4 * learner.scale.target.var()


def test_neighbours_repeat_what_they_saw_at_the_pit_they_saw(heap):
    settings = {"scale": "log", "near": 1.0, "order": 1.0, "amount": 1.0, "sight": 0.5,
                "apart": 0.0, "doubt": 0.01}
    learner = learners.Neighbours(heap, 0, settings)
    here = heap.pit == 2
    rows, order = np.unique(recipes.number(heap.recipe[here]), return_index=True)
    got = learner.promises(heap.look[here][0], rows).log().mean(0).numpy()
    assert np.corrcoef(got, heap.log_food[here][order])[0, 1] > 0.9


def test_a_recipe_book_with_short_sight_uses_the_nearest_pit_alone():
    recipe = np.array([[1, -1, -1, -1, -1], [2, -1, -1, -1, -1]])
    heap = valley.Heap(np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([0, 1]), recipe,
                       np.array([50, 50]), np.array([0.4, 0.6]), np.log([0.4, 0.6]))
    near = controls.recipe_book(heap, {"sight": 0.05, "prior": 1.0})
    far = controls.recipe_book(heap, {"sight": 50.0, "prior": 1.0})
    assert near(np.array([0.1, 0.0]))[0][0] == 1
    assert far(np.array([0.1, 0.0]))[0][0] == 2


def test_a_run_is_a_pure_function():
    first = arms.run("features", 0, "smoke")
    again = arms.run("features", 0, "smoke")
    assert {k: v for k, v in first.items() if k != "cpu"} == {
        k: v for k, v in again.items() if k != "cpu"}


# --- the contract ----------------------------------------------------------------


def test_every_arm_runs_and_every_claim_has_its_metric():
    first = {arm: arms.run(arm, 1, "smoke") for arm in EXPERIMENT.arms}
    for claim in EXPERIMENT.claims:
        for arm in filter(None, (claim.contender, claim.opponent)):
            assert np.isfinite(first[arm][claim.metric])
    assert first["neighbours"]["new"] == 0  # it was found best to keep to recipes people ate


def test_thresholds_seeds_and_contender_follow_from_the_rule():
    record = json.loads(power.RECORD.read_text("utf-8"))
    assert max(record["seeds"]) < 1000
    assert EXPERIMENT.claims[0].min_gain == power.SCORE_AT_LEAST
    assert EXPERIMENT.claims[2].min_gain == power.gain_over_recipes(record)
    assert EXPERIMENT.full_seeds == power.full_seeds(record)
    second = json.loads((arms.FOLDER / "tuning" / "second.json").read_text("utf-8"))
    scores = {kind: entry["score"] for kind, entry in second.items() if kind != "recipes"}
    assert max(scores, key=scores.get) == arms.CONTENDER == record["contender_is"]
    assert set(scores) <= set(arms.UNPREPARED)


def test_the_control_was_searched_as_hard_as_the_learners():
    def trials(name):
        return len(json.loads((arms.FOLDER / "tuning" / f"{name}.json").read_text())["trials"])

    assert trials("recipes") == trials("recurrent") == 32
    assert {trials(name) for name in ("features", "regimes", "neighbours")} == {24}
    second = json.loads((arms.FOLDER / "tuning" / "second.json").read_text("utf-8"))
    assert len(second["recipes"]["trials"]) == len(second["neighbours"]["trials"]) == 24


def test_the_saved_result_is_one_full_run_of_the_frozen_claims_on_unseen_valleys():
    result = json.loads((arms.FOLDER / "result.json").read_text("utf-8"))
    frozen = json.loads((arms.FOLDER / "claims.json").read_text("utf-8"))
    assert [c["name"] for c in result["claims"]] == [c["name"] for c in frozen["claims"]]
    assert result["seeds"] == list(range(1000, 1000 + EXPERIMENT.full_seeds))
    assert set(result["arms"]) == set(EXPERIMENT.arms)
    assert all(len(series["score"]) == 48 for series in result["arms"].values())
