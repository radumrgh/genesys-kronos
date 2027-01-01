"""The reviewer's own tools for the price of copying, checked where the answer is known."""

import json
import sys

import numpy as np
import pytest

from kronos_lab.experiments.price_of_copying import review
from kronos_lab.experiments.price_of_copying.review import Neighbours, Pots, Reader, Valley


@pytest.fixture(scope="module")
def valley():
    return Valley("craft", 730)


def some(valley, how_many=300, pits=4, seed=0):
    rng = np.random.default_rng(seed)
    like = Pots(rng.integers(0, pits, how_many), None, None)
    return review.random_set(valley, like, rng)


def test_loading_leaves_no_modules_behind_and_can_change_the_treatments(valley):
    assert valley.world.K == 6 and "world" not in sys.modules and "agents" not in sys.modules
    assert valley.world.Physics(1, valley.c).B.shape == (6, 4)


def test_the_reader_cooks_like_the_world(valley):
    reader, pots = Reader(valley, 0), some(valley)
    truth = Reader.truth_of(valley)
    roots = np.array([valley.root(p) for p in pots.pit])
    said = reader.many(truth[None], roots[None], pots.recipe)[0]
    assert np.allclose(said, np.log(valley.physics.cook(roots, pots.recipe)), atol=1e-4)


def test_slopes_agree_with_small_differences(valley):
    reader = Reader(valley, 0)
    reader.gather(some(valley, 40))
    point = reader.truth() * 1.05
    _, slope = reader.slopes(point)
    for column in (0, 13, 30, 60, 75, 78, 81):
        move = np.zeros(len(point))
        move[column] = 1e-5
        up, down = (reader.slopes(point + z * move)[0] for z in (1, -1))
        assert np.allclose(slope[:, column], (up - down) / 2e-5, atol=1e-5)


def test_the_search_ends_as_low_as_the_truth_and_the_reader_learns(valley):
    reader, pots = Reader(valley, 0), some(valley, 800, 6)
    cloud, ends = reader.read(pots)
    assert ends[0] < reader.walk(reader.truth())[1] + 5
    blank = reader.mean + reader.sd * np.random.default_rng(0).standard_normal((32, reader.size))
    assert review.opening(reader, cloud) > review.opening(reader, blank) + 0.1


def test_the_four_corners(valley):
    rng = np.random.default_rng(1)
    few = some(valley, 12, 2)
    village = few.pick(rng.integers(0, 12, 200))
    out = review.replaced(valley, village, rng)
    kinds = {k: len(np.unique(np.column_stack([p.pit, p.recipe]), axis=0)) for k, p in out.items()}
    assert kinds["far_once"] == kinds["near_once"] == 200
    assert kinds["far_repeated"] == len(np.unique(np.column_stack([village.pit, village.recipe]), axis=0))
    promised = [np.log([valley.physics.cook(valley.root(p)[None], r[None])[0]
                        for p, r in zip(z.pit, z.recipe)]).mean() for z in (village, *out.values())]
    assert np.ptp(promised) < 0.06

    def moved(name):
        return (out[name].recipe // 2 != village.recipe // 2).sum()
    assert moved("near_once") < moved("far_once")


def test_the_neighbours_remember_what_they_ate(valley):
    pots, free = some(valley, 400, 2), Neighbours(valley)
    free.read(pots)
    best = pots.recipe[pots.food.argmax()]
    look = valley.look(int(pots.pit[pots.food.argmax()]))
    hoped = free.hope(np.array([best, valley.agents.tidy([0, 0, 0, 0, 0])]), look)
    assert hoped[0] > hoped[1]


def test_more_pots_leave_less_open(valley):
    reader = Reader(valley, 0)
    menus = [(valley.look(review.UNSEEN), some(valley, 20).recipe)]
    few, many = (review.still_open(reader, some(valley, n), menus, 300) for n in (30, 600))
    assert many["open_after"] < few["open_after"] < few["open_before"] + 1e-9


def test_a_garden_without_pots_teaches_nothing_and_endless_pots_everything():
    prior, rng = np.zeros((3, 4)), np.random.default_rng(2)
    looks = rng.standard_normal((9, 3))
    blind, _ = review.garden_answer(looks, np.zeros((9, 4, 4)), prior, 0.3, 2.0, rng)
    full, open_ = review.garden_answer(looks, np.repeat(np.eye(4)[None] * 1e6, 9, 0), prior, 0.3, 2.0, rng)
    assert abs(blind) < 0.1 and full > 0.99 and open_ < 1e-3


def test_equal_shares_are_equal():
    a, b = (Pots(np.repeat([0, 1], n), np.zeros((sum(n), 5), int), np.ones(sum(n))) for n in ([50, 90], [80, 40]))
    share = review.equal_shares([a, b], 45)
    assert share == {0: 25, 1: 20}
    assert (np.bincount(review.draw(a, share, np.random.default_rng(0)).pit) == [25, 20]).all()


def test_one_number_finds_the_count_that_rules_and_ignores_hard_valleys():
    rng, arms = np.random.default_rng(3), []
    for _ in range(12):
        hard, valley = rng.normal(), {}
        for arm in range(6):
            seen = {key: float(rng.uniform(1, 2)) for key in review.ONE_NUMBER}
            valley[str(arm)] = seen | {"told_form": hard - 0.4 * seen["open_after"]}
        arms.append(valley)
    found = review.one_number(arms, "told_form")
    assert found["open_after"]["valleys"] > 0.99 and found["open_after"]["slope"] == pytest.approx(-0.4)
    assert found["success"]["valleys"] < 0.5


def test_the_kept_table_is_what_the_kept_valleys_give():
    folder = review.Path(review.__file__).parent
    runs = [json.loads(line) for line in (folder / "review_runs.jsonl").read_text("utf-8").splitlines()]
    kept = json.loads((folder / "review.json").read_text("utf-8"))
    assert review.table(runs) == kept["valleys"]
    assert len({(run["world"], run["seed"]) for run in runs}) == len(runs)
