"""Tests of the independent review of the principles experiment."""

import json

import numpy as np
import pytest

from kronos_lab.experiments.principles import arms, planner, recipes, review, valley
from kronos_lab.experiments.principles.adapter import prototype

BOOK = {"scale": "log", "sight": 5.0, "apart": 0.5, "level": 0.0, "low": 1.0, "doubt": 0.05}


def heap(rows):
    """``rows``: (pit, first treatment, pots, food). All pits look alike."""
    pit, move, count, food = (np.array(column) for column in zip(*rows, strict=True))
    recipe = np.full((len(rows), recipes.STEPS), -1)
    recipe[:, 0] = move
    return valley.Heap(np.zeros((len(rows), 2)), pit, recipe, count, food, np.log(food))


def promise(rows, move, **settings):
    mind = review.Stored(heap(rows), 0, {**BOOK, **settings})
    asked = recipes.number(np.array([[move, -1, -1, -1, -1]]))
    return float(mind.promises(np.zeros(2), asked).mean())


def test_a_stored_recipe_says_nothing_about_another_one():
    rows = [(0, 1, 50, 0.3), (1, 1, 50, 0.3), (0, 2, 50, 0.1)]
    better = [(0, 1, 50, 0.3), (1, 1, 50, 0.3), (0, 2, 50, 0.1), (1, 3, 1, 0.1)]
    mind = review.Stored(heap(rows), 0, BOOK)
    never_eaten = recipes.number(np.array([[0, -1, -1, -1, -1], [1, 2, -1, -1, -1]]))
    promised = mind.promises(np.zeros(2), never_eaten).mean(0).numpy()
    assert promised[0] == pytest.approx(promised[1])
    assert promise(better, 1) == pytest.approx(promise(rows, 1), abs=0.03)


def test_a_second_pit_proves_more_than_many_pots_at_one():
    rows = [(0, 1, 3000, 0.5), (1, 2, 20, 0.5), (2, 2, 20, 0.5), (3, 2, 20, 0.5), (0, 3, 500, 0.1)]
    assert promise(rows, 2) > promise(rows, 1)


def test_all_recipes_are_averaged_in_the_order_of_the_table():
    truth = valley.physics(0)
    root = np.array([2.2, -1.9, 1.5, -1.2], "f4")
    rows = np.arange(0, recipes.COUNT, 911)
    food = truth.cook(np.tile(root, (len(rows), 1)), recipes.table()[rows])
    np.testing.assert_allclose(review.every_food(truth, root)[rows], food, rtol=1e-4)


def test_a_plan_made_for_unseen_numbers_does_better_on_average_than_one_for_the_average_pit():
    truth = valley.physics(0)
    look = truth.pit(200)[1]
    roots = review._roots(look, 2000, np.random.default_rng(1))

    def worth(plan):
        recipe = plan(look)[0]
        food = truth.cook(roots, np.tile(recipe, (len(roots), 1))).mean()
        return valley.rate(float(food), recipe)

    from kronos_lab.experiments.principles import controls
    assert worth(review.averaged_plan([truth])) >= 0.97 * worth(controls.told_plan(truth))


def test_the_village_on_new_ground_never_meets_a_pit_of_a_lesson(monkeypatch):
    met = set()

    class Noted(type(valley.physics(0))):
        def pit(self, name):
            met.add(int(name))
            return super().pit(name)

    monkeypatch.setattr(prototype().world, "Physics", Noted)
    monkeypatch.setattr(valley, "TICKS", 50)
    monkeypatch.setattr(valley, "SCORED_FROM", 10)
    review.new_ground(valley.followers(lambda look: (np.full(5, -1), 0.1)), 0)
    assert met == set(range(review.NEW_GROUND, review.NEW_GROUND + 6))


@pytest.mark.parametrize("kind", ["neighbours", "features", "recurrent", "regimes", "recipes"])
def test_a_learner_and_its_planner_work_with_the_truth_locked_away(kind, monkeypatch):
    given = valley.lesson(0, "life")
    look = valley.physics(0).pit(200)[1]

    def locked(*_, **__):
        raise AssertionError("the hidden process was read")

    world = prototype().world
    for name in ("pit", "apply", "quality", "food", "cook", "__init__"):
        monkeypatch.setattr(world.Physics, name, locked)
    for name in ("B0", "B1", "G0", "H0"):
        monkeypatch.setattr(world, name, None)
    monkeypatch.setattr(world, "best_recipe", locked)
    monkeypatch.setattr(valley, "physics", locked)
    recipe, food = arms.plan_of(kind, given, 0, "smoke")(look)
    assert np.isfinite(food)
    assert recipes.number(recipe)[0] in planner.candidates(valley.heap(given), 0)


def test_the_quick_stand_in_moves_to_new_pits_and_comes_back():
    asked = []

    def plan(look):
        asked.append(tuple(np.asarray(look).tolist()))
        return np.full(5, -1), 0.1

    review.forecast_elsewhere(plan, 0)
    truth, usual = valley.physics(0), valley.forecast
    assert asked[0] == tuple(truth.pit(review.NEW_GROUND)[1].tolist())
    asked.clear()
    usual(plan, 0)
    assert asked[0] == tuple(truth.pit(0)[1].tolist())


def test_a_fitted_likeness_finds_the_treatment_that_matters():
    rng = np.random.default_rng(0)
    recipe = rng.integers(0, recipes.MOVES, (150, recipes.STEPS))
    food = np.where((recipe // 2 == 4).any(1), 0.6, 0.1) * np.exp(0.05 * rng.normal(size=150))
    pit = rng.integers(0, 4, 150)
    seen = valley.Heap(rng.normal(size=(4, 2))[pit], pit, recipe, np.full(150, 20), food, np.log(food))
    settings = arms.chosen("neighbours")[0]
    mind = review.Fitted(seen, 0, {**settings, "loose": 1.0})
    by_treatment = mind.size[-14:-8]
    assert by_treatment.argmax() == 4


def test_inventing_without_the_big_table_gives_what_the_planner_gives():
    given = valley.lesson(0, "life")
    settings, look = arms.chosen("neighbours")[0], valley.physics(0).pit(200)[1]
    mind = review.MINDS["neighbours"](valley.heap(given), 0, settings)
    ours = review.inventions(mind, (0.0, 0.5))
    theirs = planner.planners(mind, valley.heap(given), [(0.0, 9), (0.5, 9)])
    for caution in (0.0, 0.5):
        got, expected = ours[caution](look), theirs[caution, 9](look)
        np.testing.assert_array_equal(got[0], expected[0])
        assert got[1] == pytest.approx(expected[1], rel=1e-3)


def test_the_record_holds_what_the_review_says():
    record = json.loads(review.RECORD.read_text("utf-8"))
    fresh = {arm: {metric: {s: v for s, v in values.items() if int(s) in review.FRESH_SEEDS}
                   for metric, values in series.items()} for arm, series in record.items()}
    against = {rival: review.gain(fresh, "score", "neighbours", rival, 0.05)
               for rival in ("recipes", "stored")}
    assert all(verdict.seeds == len(review.FRESH_SEEDS) for verdict in against.values())
    assert against["recipes"].status == "undecided"
    assert against["stored"].status == "refuted"  # it comes within 0.05
    assert against["stored"].ci_low < 0


def test_the_stronger_book_was_searched_as_hard_as_the_contender():
    settings = json.loads(review.SETTINGS.read_text("utf-8"))
    trials = settings[f"stored@{arms.LESSON}"]["trials"]
    assert [t["seeds"] for t in trials] == [8] * 24 + [32] * 24
