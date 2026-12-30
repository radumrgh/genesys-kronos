"""Fast tests of the Farkas Minds experiment: known answers, then removed parts."""

import numpy as np
import pytest

from kronos_lab.experiments.farkas.mechanism import (
    Body,
    FarkasMind,
    Mind,
    rederives,
    shrink_proof,
)
from kronos_lab.experiments.farkas.world import (
    FEATURES,
    SCENARIOS,
    Sentences,
    build_society,
    join,
)


def value(x, b, eps, author):
    """'This is worth b, give or take eps.'"""
    x = np.asarray(x, float)
    return Sentences(
        x=np.stack([x, 0 * x])[None], a=np.array([[1.0, 0.0]]), b=np.array([float(b)]),
        eps=np.array([float(eps)]), author=np.array([author]), uid=np.array([-1]),
    )


def relation(x, y, b, eps, author):
    """'x beats y by b.'"""
    return Sentences(
        x=np.stack([x, y])[None].astype(float), a=np.array([[1.0, -1.0]]),
        b=np.array([float(b)]), eps=np.array([float(eps)]), author=np.array([author]),
        uid=np.array([-1]),
    )


def body(seed, width=300):
    return Body(np.random.default_rng(seed), width)


HERE, THERE = np.zeros(FEATURES), np.full(FEATURES, 0.8)


# --- the world -------------------------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_same_seed_gives_the_same_society(scenario):
    one, two = build_society(3, scenario), build_society(3, scenario)
    assert one.fingerprint() == two.fingerprint()
    assert one.fingerprint() != build_society(4, scenario).fingerprint()


def test_honest_sentences_are_true_and_ring_sentences_are_not():
    society = build_society(1, "ring5")
    said, truth = society.said, society.truth
    wrong = np.abs(truth(said.x[:, 0]) * said.a[:, 0] + truth(said.x[:, 1]) * said.a[:, 1]
                   - said.b) > said.eps
    lying = np.isin(said.author, society.liars)
    assert not wrong[~lying].any()
    assert wrong[lying].any()
    assert set(society.guilty) == set(said.author[wrong])


# --- hearing: cases with a known answer ------------------------------------


def test_one_sentence_moves_the_mind_exactly_to_the_edge_of_what_it_allows():
    mind = Mind(body(0))
    mind.hear(value(HERE, 2.0, 0.5, author=1))
    assert mind.predict(HERE[None])[0] == pytest.approx(1.5)
    assert np.linalg.norm(mind.weights) == pytest.approx(1.5)
    assert mind.tension == pytest.approx(1.5**2 / 2)


def test_a_repeated_rumour_changes_nothing():
    mind = Mind(body(0))
    mind.hear(value(HERE, 2.0, 0.5, author=1))
    before = mind.weights.copy()
    mind.hear(value(HERE, 2.0, 0.5, author=2))
    assert np.allclose(mind.weights, before)
    assert mind.multipliers[1] == pytest.approx(0.0, abs=1e-12)


def test_a_relation_teaches_an_order_without_any_value():
    mind = Mind(body(0))
    mind.hear(relation(THERE, HERE, 1.0, 0.0, author=1))
    there, here = mind.predict(np.stack([THERE, HERE]))
    assert there - here == pytest.approx(1.0)


def test_the_same_sentence_means_the_same_in_brains_of_different_width():
    for seed, width in ((1, 200), (2, 400)):
        mind = Mind(body(seed, width))
        mind.hear(value(HERE, 1.0, 0.0, author=1))
        assert mind.predict(HERE[None])[0] == pytest.approx(1.0)


def test_consistent_speakers_never_exceed_the_persuasion_budget():
    rng = np.random.default_rng(0)
    phi = body(0, 200)
    for _ in range(5):
        true_mind = rng.normal(size=200)
        true_mind *= 3.0 / np.linalg.norm(true_mind)
        said = [relation(x, y, (phi(x[None]) - phi(y[None]))[0] @ true_mind, 0.0, 1)
                for x, y in rng.normal(size=(40, 2, FEATURES))]
        mind = Mind(phi)
        mind.add(join(said))
        mind.ruminate(300)
        assert mind.tension <= 3.0**2 / 2 + 1e-9


def test_forgetting_an_author_removes_everything_it_did():
    both, clean = Mind(body(0)), Mind(body(0))
    both.add(join([value(HERE, 1.0, 0.1, 1), value(THERE, 3.0, 0.1, 2)]))
    both.ruminate(200)
    both.forget(2)
    both.ruminate(200)
    clean.hear(value(HERE, 1.0, 0.1, 1))
    assert np.allclose(both.weights, clean.weights, atol=1e-3)


# --- the proof: a case with a known answer ---------------------------------


def contradiction():
    """Two incompatible claims about HERE, buried among harmless talk."""
    rng = np.random.default_rng(1)
    chatter = [value(x, 0.3, 0.5, author=3) for x in rng.normal(size=(20, FEATURES)) * 2]
    return join([value(HERE, 1, 0.1, 1), value(HERE, -1, 0.1, 2), *chatter])


def test_a_contradiction_passes_any_bound_and_the_proof_quotes_only_its_authors():
    mind = Mind(body(0))
    mind.add(contradiction())
    mind.ruminate(500, stop=60.0)
    assert mind.tension > 60.0
    proof = shrink_proof(mind, bound=20.0)
    assert sorted(proof.author) == [1, 2]


def test_a_proof_convinces_other_brains_and_half_of_it_convinces_none():
    mind = Mind(body(0))
    mind.add(contradiction())
    mind.ruminate(500, stop=60.0)
    proof = shrink_proof(mind, bound=20.0)
    for seed, width in ((5, 200), (6, 400)):
        assert rederives(body(seed, width), proof, bound=20.0)
        assert not rederives(body(seed, width), proof.take(np.array([0])), bound=20.0)


def test_a_check_convicts_the_liar_and_closes_the_trial():
    mind = FarkasMind(body(0), me=0, radius=3.0)
    mind.add(contradiction())
    mind.settle()
    assert mind.alarmed()
    for _ in range(2):
        index = mind.choose_check()
        mind.record_check(index, measured=1.0, eps=0.05)
    assert mind.banned == {2}
    assert not mind.alarmed()
