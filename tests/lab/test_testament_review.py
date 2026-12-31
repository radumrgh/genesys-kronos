"""The reviewer's library and worlds do what they say."""

import json
from dataclasses import replace

import numpy as np
import pytest

from kronos_lab.experiments.testament import EXPERIMENT, power, review
from kronos_lab.experiments.testament.review import (
    WORLDS, BlendingLibrary, Place, TwoPeoples, corrupt, lie)
from kronos_lab.experiments.zestrea.world import Ecology, World

SMALL = Ecology(cues=12, relevant=2, delays=4, meals=24, lives=12, era=6, generations=12)
READER = {"spread": 0.5, "even": 0.1, "candour": 0.4, "stranger": 0.1, "bonus": 0.3,
          "doubt": 0.7, "memory": 2}


def grown(generations=12, eco=SMALL, seed=0, **changes):
    world, shelf = World(eco, seed), BlendingLibrary(eco, **{**READER, **changes})
    for g in range(generations):
        shelf.generation(world.season(g, era=0))
    return shelf, world


def inside(memos, basis):
    """Share of the memories' length that lies in the relevant directions."""
    return float(((memos @ basis) ** 2).sum() / (memos**2).sum())


def test_the_blending_library_finds_the_directions_without_being_told_how_many():
    shelf, world = grown()
    basis, delay = world.truth(0)
    assert inside(shelf.memos, basis) > 0.85
    assert (shelf.trust @ shelf.votes).argmax() == delay
    # the rank an ecology names changes nothing for the same season
    other = BlendingLibrary(replace(SMALL, relevant=5), **READER)
    same = BlendingLibrary(SMALL, **READER)
    for g in range(3):
        season = world.season(g, era=0)
        np.testing.assert_array_equal(other.generation(season).eaten, same.generation(season).eaten)


def test_it_keeps_no_more_memories_than_the_library_and_they_are_whole_gardens():
    shelf, _ = grown(doubt=0.0)
    assert shelf.memos.shape == (2 * SMALL.lives, SMALL.cues)
    np.testing.assert_allclose(np.linalg.norm(shelf.memos, axis=1), 1)


def test_doubt_takes_the_elders_of_a_dead_era_off_the_shelf():
    shelf, world = grown(memory=50)
    new, _ = world.truth(SMALL.era)
    before = inside(shelf.memos, new)
    for g in range(100, 104):
        shelf.generation(world.season(g, era=1))
    assert before < 0.5 < 0.75 < inside(shelf.memos, new)
    assert shelf.born.min() >= 12 - 1


def test_two_peoples_use_their_own_plane_and_share_everything_else():
    eco = replace(SMALL, relevant=4)
    world, plain = TwoPeoples(eco, 3), World(eco, 3)
    season, usual = world.season(1), plain.season(1)
    np.testing.assert_array_equal(season.cues, usual.cues)
    inner = season.facts @ world.truth(1)[0]
    used = np.stack([(inner[:, :2] ** 2).sum(1), (inner[:, 2:] ** 2).sum(1)], 1)
    np.testing.assert_allclose(np.sort(used, 1), np.tile([0.0, 1.0], (eco.lives, 1)), atol=1e-12)
    np.testing.assert_array_equal(used.argmax(1), world.people(1, eco.lives))
    np.testing.assert_allclose(season.worth, (season.cues @ season.facts[..., None])[..., 0])


@pytest.mark.parametrize("arm", list(review.CULTURES))
def test_the_same_dead_tell_the_same_lie_in_every_culture(arm):
    world = World(SMALL, 0)
    settings = READER if arm == "blending" else {
        **review.FIXED.get(arm, {}),
        **review.arms.first_settings("testament" if arm == "capped" else arm, "base")}
    culture = review.CULTURES[arm](SMALL, **settings)
    told, name = [], "_last_words" if arm == "library" else "last_words"
    corrupt(culture, world, 0.5)
    speak = getattr(culture, name)
    setattr(culture, name, lambda *a: told.append(speak(*a)) or told[-1])
    for g in range(2):
        culture.generation(world.season(g))
    for g in range(2):
        liars, garden, delay = lie(world, g, 0.5)
        assert 0 < liars.sum() < SMALL.lives and delay != world.truth(g)[1]
        for i, lies in enumerate(liars):
            belief, vote = told[g * SMALL.lives + i][:2]
            same = belief.size == garden.size and np.allclose(belief.ravel(), garden.ravel())
            assert same == lies
            assert (vote[delay] == 1) or not lies


def test_one_loud_belief_takes_over_the_object_unless_its_length_is_capped():
    settings = review.arms.first_settings("testament", "base")
    lied = np.eye(SMALL.cues)[:1]
    share = []
    for kind in (review.Testament, review.CappedTestament):
        will, world = kind(SMALL, **settings), World(SMALL, 0)
        for g in range(6):
            will.generation(world.season(g, era=0))
        will.write(10 * lied.T, np.eye(SMALL.delays)[0], 0.0)
        share.append(float(((lied @ will.where) ** 2).sum() / (will.where**2).sum()))
    assert share[0] > 0.5 > 0.2 > share[1]


def test_the_reviewed_curve_of_the_authors_arms_is_his_curve():
    place = Place(replace(SMALL, generations=5))
    for arm in ("testament", "library", "bayes", "oracle"):
        settings = review.arms.first_settings(arm, "base")
        np.testing.assert_array_equal(review.curve(arm, place, 1, settings),
                                      review.arms.curve(arm, place.ecology, 1, settings))


def test_every_arm_had_its_budget_and_fresh_seeds_were_never_tuned_on():
    record = json.loads(review.RECORD.read_text("utf-8"))
    assert max(review.SEEDS) < 1000 and min(review.FRESH) == 7000
    assert set(record) == set(WORLDS)
    for name in WORLDS:
        for arm in review.plan(name):
            assert len(record[name][arm]["trials"]) == (32 if name in review.AUTHORS else 24)


def test_the_recovery_claim_is_passed_even_by_those_who_inherit_nothing():
    """So it is no evidence: every arm is compared with its own settled food."""
    folder = review.RECORD.parent
    result = json.loads((folder / "result.json").read_text("utf-8"))
    passes = review.who_else_passes(result, EXPERIMENT.claims)
    assert set(passes[power.RECOVERS]) == set(EXPERIMENT.arms) - {"testament"}
    assert passes[power.EXPIRES] == ["oracle"]
