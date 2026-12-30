"""Tests of the independent review of Farkas Minds: its controls and its worlds."""

import numpy as np
import pytest

from kronos_lab.experiments.farkas import review
from kronos_lab.experiments.farkas.arms import ARMS
from kronos_lab.experiments.farkas.mechanism import Body
from kronos_lab.experiments.farkas.settings import SETTINGS
from kronos_lab.experiments.farkas.world import STATED_EPS, build_society, measure

SETTINGS_ALL = {**SETTINGS, **review.CHOSEN}


@pytest.fixture(scope="module")
def village():
    return build_society(2, "ring5").of_listeners(2)


def minds(arm, society):
    return review.REVIEW_ARMS[arm].minds(society, SETTINGS_ALL)


def test_the_evidence_mind_hears_what_a_farkas_mind_hears(village):
    farkas = ARMS["farkas"].minds(village, SETTINGS)
    for me, mind in minds("evidence", village).items():
        assert np.array_equal(mind.said.uid, farkas[me].said.uid)
        assert np.array_equal(mind.rows, farkas[me].rows)


def test_the_evidence_mind_accuses_liars_and_nobody_in_an_honest_village(village):
    for mind in minds("evidence", village).values():
        accused = set(mind.said.author[mind.suspicion() >= 10])
        assert accused and accused <= set(village.liars)
    for mind in minds("evidence", build_society(2, "honest").of_listeners(2)).values():
        assert not (mind.suspicion() >= 10).any()
        assert mind.alarm == 0


def test_the_new_hybrid_tries_like_farkas_and_acts_like_robust(village):
    farkas, robust = ARMS["farkas"].minds(village, SETTINGS), ARMS["robust"].minds(village, SETTINGS)
    sites = village.options[0, 0]
    for me, mind in minds("proof_then_robust", village).items():
        assert mind.tension == farkas[me].tension
        assert np.allclose(mind.predict(sites), robust[me].predict(sites))


def test_a_message_about_an_unknown_place_carries_almost_no_weight():
    society = build_society(2, "honest").of_listeners(2)
    for me, mind in minds("calibrated_predictions", society).items():
        heard = mind.said.author != me
        assert heard.any() and mind.said.eps[heard].max() > 10 * mind.said.eps[heard].min()
        assert (mind.said.eps[heard] > 0).all()


def test_vague_villagers_state_their_own_precision_truthfully():
    society = review.WORLDS["vague"](3, "ring3")
    said = society.said
    error = np.abs(measure(society.truth, said) - said.b)
    honest = ~np.isin(said.author, society.liars)
    assert (error <= said.eps)[honest].all()
    assert said.eps.max() > 5 * STATED_EPS > 5 * said.eps.min()


def test_the_cliff_world_is_restored_afterwards():
    before = build_society(3, "honest").fingerprint()
    cliff = review.WORLDS["cliffs"](3, "honest")
    assert cliff.fingerprint() != before
    assert build_society(3, "honest").fingerprint() == before
    x = np.random.default_rng(0).normal(size=(50, 4))
    jump = np.abs(cliff.truth(x) - build_society(3, "honest").truth(x))
    assert set(np.round(jump, 9)) == {0.0, 1.0}


def test_precision_weighting_changes_nothing_when_all_are_equally_sure(village):
    x = Body(np.random.default_rng(0), 200)  # any body: the two minds share it
    one = review.PreciseRobust(x, 0, **SETTINGS["robust"])
    two = review.RobustMind(x, 0, **SETTINGS["robust"])
    for mind in (one, two):
        mind.add(village.said)
        mind.settle()
    assert np.allclose(one.predict(village.options[0, 0]), two.predict(village.options[0, 0]))
