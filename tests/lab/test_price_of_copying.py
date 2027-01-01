"""Fast tests of the price of copying: every part is checked where the answer is known."""

import hashlib
import json
import sys
from dataclasses import asdict

import numpy as np
import pytest

from kronos_lab.core import HELD_OUT_SEED
from kronos_lab.experiments.price_of_copying import (
    EXPERIMENT, TOLERANCE, VALLEYS, arms, checks, craft, exchange, fitter, forecast, garden,
    pieces, pots, rule, score, tuning,
)
from kronos_lab.experiments.price_of_copying.craft import Pots, agents, world

VALLEY = craft.valley(200)
PHYSICS = craft.physics_at(VALLEY, 0, False)
TRUE = fitter.truth(PHYSICS)


def some_pots(rng, how_many=400, pits=5):
    where = rng.integers(0, pits, how_many)
    return pots.boil(VALLEY, where, score.random_recipes(rng, how_many), rng)


LOOKS = {pit: PHYSICS.pit(pit)[1] for pit in range(50)}


# --- the world is the frozen prototype ---------------------------------------------


def test_the_prototype_is_unchanged_and_leaves_no_modules_behind():
    recorded = dict(reversed(line.split()) for line in
                    (craft.PROTOTYPE / "frozen.sha256").read_text("utf-8").splitlines())
    for name in ("world.py", "agents.py", "instinct.npz"):
        assert hashlib.sha256((craft.PROTOTYPE / name).read_bytes()).hexdigest() == recorded[name]
    assert "agents" not in sys.modules and "world" not in sys.modules


@pytest.mark.parametrize("share, settings", [(0.0, {}), (1.0, {"pwatch": 0.1, "ywatch": 0.5})])
def test_no_copiers_is_the_lonely_village_and_all_copiers_the_watching_one(share, settings):
    place = world.Craft(VALLEY, craft.SETTINGS)
    people, made = agents.Learner(place, VALLEY, **settings), 0.0
    for _ in range(150):
        people.after(*place.step(*people.act()))
        made += place.made.sum()
    ours = craft.live(VALLEY, 150, share)
    assert ours.food == pytest.approx(made / (150 * craft.SETTINGS.N))


def test_half_a_village_of_copiers_watches_about_half_as_much():
    whole, half = (craft.live(VALLEY, 200, share).watching for share in (1.0, 0.5))
    assert 0.3 * whole < half < 0.7 * whole


# --- instrument 1 -------------------------------------------------------------------


def test_the_fitter_cooks_like_the_world():
    rng = np.random.default_rng(0)
    recipes = score.random_recipes(rng, 200)
    roots = craft.MEAN_ROOT + rng.standard_normal((200, 4))
    real = np.log(PHYSICS.cook(roots.astype("f4"), recipes))
    assert np.allclose(fitter.cook(TRUE, roots, recipes), real, atol=1e-5)


def test_slopes_equal_small_differences():
    rng = np.random.default_rng(1)
    recipes = score.random_recipes(rng, 30)
    roots = craft.MEAN_ROOT + rng.standard_normal((30, 4))
    point = TRUE * 1.1  # G of another length than 1
    _, slope = fitter.slopes(point, roots, recipes)
    for column in range(fitter.NUMBERS + 4):
        nudge = np.zeros(fitter.NUMBERS + 4)
        nudge[column] = 1e-6
        up, down = (fitter.cook(point + s * nudge[:-4], roots + s * nudge[-4:], recipes)
                    for s in (1, -1))
        assert np.allclose(slope[:, column], (up - down) / 2e-6, atol=1e-6)


def test_the_noise_model_is_that_of_the_world_and_repeats_are_not_capped():
    rng = np.random.default_rng(2)
    kinds = score.random_recipes(rng, 60)
    recipe = np.repeat(kinds, 60, 0)
    where = np.repeat(rng.integers(0, 5, 60), 60)
    known = fitter.Fitter(fitter.add_up(pots.boil(VALLEY, where, recipe, rng), LOOKS))
    point = np.concatenate([TRUE, *(PHYSICS.pit(int(p))[0] for p in known.e.pits)])
    centre, variance = known.expected(point)
    surprise = (known.e.mean - centre) * np.sqrt(known.e.count / variance)
    assert 0.6 < (surprise**2).mean() < 1.5
    twice = fitter.Evidence(known.e.pits, known.e.guess, known.e.pit, known.e.recipe,
                            2 * known.e.count, known.e.mean, 2 * known.e.scatter)
    assert np.allclose(fitter.Fitter(twice).curvature(point)[1], 2 * known.curvature(point)[1])


def test_the_fit_explains_the_pots_as_well_as_the_truth_does():
    known = fitter.Fitter(fitter.add_up(some_pots(np.random.default_rng(3)), LOOKS))
    point = np.concatenate([TRUE, *(PHYSICS.pit(int(p))[0] for p in known.e.pits)])
    found = known.fit(0, starts=4, hops=2)
    assert found.misfit < known.misfit(point)
    assert found.misfit < known.misfit(known.mean) - 100


def test_more_pots_leave_less_doubt():
    test = score.exam(VALLEY, 2)
    left = []
    for how_many in (50, 500):
        known = fitter.Fitter(fitter.add_up(some_pots(np.random.default_rng(4), how_many), LOOKS))
        point = np.concatenate([TRUE, *(PHYSICS.pit(int(p))[0] for p in known.e.pits)])
        left.append(score.openness(known.doubt_left(point), test)["near"])
    assert 0 < left[1] < left[0]


# --- the score ----------------------------------------------------------------------


def test_leaders_find_the_oracles_recipe_and_the_truth_beats_ignorance():
    root = PHYSICS.pit(7)[0]
    best = tuple(world.best_recipe(PHYSICS, root)[0])
    assert best in set(map(tuple, score.leaders(TRUE, root)))
    test = score.exam(VALLEY, 6)
    told = score.opening(TRUE, np.repeat(TRUE[None], 16, 0), test)
    blind = score.opening(fitter.PRIOR_MEAN, fitter.PRIOR_MEAN[None].repeat(16, 0), test)
    assert told["free"] > blind["free"] + 0.1
    assert told["free"] <= 1.05


# --- sets of pots ---------------------------------------------------------------------


def test_matched_sets_have_the_same_pits_and_pots_per_pit():
    rng = np.random.default_rng(5)
    one, two = some_pots(rng, 600, 6), some_pots(rng, 900, 5)
    quota = pots.quotas([one, two], 300)
    assert sum(quota.values()) == 300
    for source in (one, two):
        taken = pots.matched(source, quota, rng)
        assert {int(p): int(n) for p, n in zip(*np.unique(taken.pit, return_counts=True))} == quota


def test_controls_do_what_they_say():
    rng = np.random.default_rng(6)
    run = craft.live(VALLEY, 400, 1.0)
    village = pots.matched(run.pots, pots.quotas([run.pots], 400), rng)
    loose = pots.at_random(VALLEY, village, rng)
    varied = pots.distinct_per_pit(loose)
    same = pots.distinct_per_pit(village)
    assert sum(same.values()) < sum(varied.values())
    assert pots.distinct_per_pit(pots.narrow(VALLEY, village, rng)) == same
    assert pots.distinct_per_pit(pots.changed(VALLEY, village, varied, rng)) == varied
    good = pots.varied_and_good(VALLEY, village, varied, rng)
    assert pots.distinct_per_pit(good) == varied
    assert good.food.mean() == pytest.approx(village.food.mean(), rel=0.15)
    assert good.food.mean() > 1.5 * loose.food.mean()


def test_every_recipe_once():
    table = pots.every_recipe()
    assert len(table) == 271_453 == len(np.unique(pots.names(table)))


def test_coverage_counts():
    recipe = np.array([[0, 3, -1, -1, -1], [0, 3, -1, -1, -1], [5, -1, -1, -1, -1]])
    seen = np.exp(pots.craft_coverage(Pots(np.array([0, 0, 1]), recipe, np.array([1.0, 0.1, 0.1]))))
    assert np.allclose(seen[:4], [3, 2, 2, 1.5])
    assert seen[5] == pytest.approx(1)
    assert np.log(seen[6]) == pytest.approx(1 / 3)


# --- worlds where the answer is known ----------------------------------------------------


def test_in_the_null_valley_every_pit_has_its_own_treatments():
    one, two = (craft.physics_at(VALLEY, pit, True) for pit in (0, 1))
    assert not np.allclose(one.B, two.B)
    place = craft.NullValley(VALLEY, craft.SETTINGS)
    everybody = np.ones(50, int)
    place.step(everybody * world.GATHER, np.arange(50) % 6)
    for _ in range(4):
        place.step(everybody * world.REST, everybody)
    before = place.x.copy()
    place.step(everybody * world.WORK, everybody * 3)
    for person in range(12):
        at = craft.physics_at(VALLEY, int(place.hold[person]), True)
        assert np.allclose(place.x[person], at.apply(before[person], np.array(3)), atol=1e-5)


def test_the_garden_teaches_what_is_calculated():
    measured, calculated = [], []
    for seed in range(24):
        valley = garden.Valley(seed, garden.Garden())
        rng = np.random.default_rng(seed)
        blank = garden.Harvest(rng.integers(0, 8, 600), np.zeros((600, 12), int), np.zeros(600))
        lesson = garden.lesson(valley, garden.at_random(valley, blank, rng))
        measured.append(lesson["knowledge"])
        calculated.append(lesson["calculated"])
    gap = np.subtract(measured, calculated)
    assert abs(gap.mean()) < 3 * gap.std(ddof=1) / len(gap) ** 0.5
    assert abs(gap.mean()) < 0.03


def test_the_rule_for_the_number_of_valleys():
    assert rule.valleys_needed(0.05, 0.05) == 24
    assert rule.valleys_needed(0.12, 0.05) == 96
    assert rule.tolerance(0.06) == pytest.approx(0.03)
    assert rule.tolerance(0.2) == rule.SMALLEST


def test_tolerance_and_valleys_follow_from_the_tuning_record():
    found = tuning.power(json.loads(forecast.TUNING.read_text("utf-8"))["craft"])
    assert found["forecast"]["threshold"] == TOLERANCE
    assert max(one["valleys"] for one in found.values()) == VALLEYS == EXPERIMENT.full_seeds
    assert {claim.min_gain for claim in EXPERIMENT.claims} == {rule.SMALLEST, -TOLERANCE}


def test_the_frozen_forecast_is_what_the_tuning_valleys_give():
    known = json.loads(forecast.TUNING.read_text("utf-8"))
    for place, rules in arms.frozen()["rules"].items():
        for kind, frozen in rules.items():
            assert np.allclose(forecast.fit(known[place], kind)["weights"], frozen["weights"])


# --- the bookkeeping -----------------------------------------------------------------------


def test_a_forecast_recovers_a_law_and_ignores_how_hard_a_valley_is():
    rng, valleys = np.random.default_rng(7), []
    for _ in range(10):
        hard, valley = rng.normal(), {}
        for arm in range(8):
            seen = rng.normal(size=7)
            valley[f"set {arm}"] = {"coverage": seen.tolist(), "knowledge": hard + 0.3 * seen[1]}
        valleys.append(valley)
    weights = np.array(forecast.fit(valleys, "coverage")["weights"])
    assert np.allclose(weights, [0, 0.3, 0, 0, 0, 0, 0], atol=0.02)
    assert forecast.left_out(valleys, "distinct")["explained"] > 0.99


def test_the_horizon_is_the_lead_divided_by_the_loss():
    found = exchange.horizon(np.full(5, 0.1), np.full(5, 0.02), 3000)
    assert found["repaid after ticks"] == 15000
    assert exchange.horizon(np.full(5, 0.1), np.full(5, -0.02), 3000)["repaid after ticks"] == "never"


def test_later_valleys_hold_the_claims_only(monkeypatch, tmp_path):
    monkeypatch.setenv("PRICE_OF_COPYING_PIECES", str(tmp_path))
    piece = {"copiers_0": {"food": 0.5, "knowledge": 0.6, "coverage": [0.0] * 7, "each": [0.6]}}
    late = HELD_OUT_SEED + pieces.EVERY_ARM
    (tmp_path / f"craft-{late}-{pieces.MARK}.json").write_text(json.dumps({"arms": piece}))
    assert arms.run("random", late, "full") == {}
    found = arms.run("copiers_0", late, "full")
    start = arms.frozen()["rules"]["craft"]["coverage"]["start"]
    assert found["beyond_coverage"] == pytest.approx(0.6 - start)
    assert "each" not in found


def test_a_garden_piece_is_whole_and_repeatable(monkeypatch, tmp_path):
    monkeypatch.setenv("PRICE_OF_COPYING_PIECES", str(tmp_path))
    first = pieces.piece("garden", 3, keep=False)
    assert set(first) == {arm.removeprefix("garden_") for arm in arms.ARMS if "garden_" in arm}
    assert first == json.loads(json.dumps(pieces.garden_piece(3)))


def test_claims_and_checks_are_the_frozen_ones():
    folder = craft.Path(checks.__file__).parent
    if (folder / "claims.json").exists():
        frozen = json.loads((folder / "claims.json").read_text("utf-8"))["claims"]
        assert frozen == [asdict(claim) for claim in EXPERIMENT.claims]
        assert json.loads((folder / "checks.json").read_text("utf-8")) == [
            asdict(check) for check in checks.CHECKS]
