"""Fast tests of the Farkas Minds experiment: known answers, then removed parts."""

import numpy as np
import pytest

from kronos_lab.experiments.farkas import EXPERIMENT, arms, ring
from kronos_lab.experiments.farkas.arms import ARMS, live
from kronos_lab.experiments.farkas.controls import NearestRule, RobustMind
from kronos_lab.experiments.farkas.mechanism import (
    Body,
    FarkasMind,
    Mind,
    exact_step,
    rederives,
    shrink_proof,
    tension_of,
)
from kronos_lab.experiments.farkas.settings import SETTINGS
from kronos_lab.experiments.farkas.world import (
    FEATURES,
    SCENARIOS,
    Sentences,
    build_society,
    join,
    measure,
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


# --- controls and ablations: each really lacks its part --------------------


@pytest.fixture(scope="module")
def lying_village():
    return build_society(2, "ring5").of_listeners(2)


def life_of(arm, society):
    return live(society, ARMS[arm], SETTINGS)


def test_every_arm_gets_the_same_world(monkeypatch):
    seen = {}

    def spy(seed, scenario, **options):
        society = build_society(seed, scenario, **options)
        seen.setdefault((seed, scenario), set()).add(society.fingerprint())
        return society

    monkeypatch.setattr(arms, "build_society", spy)
    monkeypatch.setattr(arms, "live", lambda *_: arms.Life())  # only the worlds matter
    monkeypatch.setattr(arms, "SAMPLED", 0)
    for arm in ARMS:
        if arm not in arms.QUIET_TALK:
            arms.run(arm, 5, "smoke")
    assert set(seen) >= {(5, "honest"), (5, "ring3")}
    assert all(len(prints) == 1 for prints in seen.values())


def test_a_life_is_a_pure_function(lying_village):
    assert life_of("farkas", lying_village) == life_of("farkas", lying_village)


def test_the_full_mechanism_uses_every_part(lying_village):
    life = life_of("farkas", lying_village)
    assert life.proofs and life.quotes_judged and life.checks and life.banned_guilty > 0


def test_without_proof_nobody_is_ever_tried(lying_village):
    life = life_of("no_proof", lying_village)
    assert life.proofs == life.checks == life.quotes_judged == 0


def test_without_quotes_proofs_stay_in_one_head(lying_village):
    life = life_of("no_quote", lying_village)
    assert life.proofs and life.checks and life.quotes_judged == 0


def test_check_rules_really_choose_differently():
    choices = {}
    for rule in ("residual", "quote", "multiplier", "random"):
        mind = FarkasMind(body(0), me=0, radius=1.0, check=rule)
        mind.add(contradiction())
        mind.settle()
        mind.multipliers[5] = 99.0  # loud but, being harmless talk, not the worst fit
        choices[rule] = mind.choose_check()
    assert choices["multiplier"] == 5
    assert choices["random"] != choices["multiplier"]


def test_value_only_minds_hear_no_relation_from_others(lying_village):
    minds = ARMS["value_only"].minds(lying_village, SETTINGS)
    for me, mind in minds.items():
        others = mind.said.author != me
        assert others.any()
        assert (mind.said.a[others, 1] == 0).all()


def test_solo_minds_hear_nobody_and_the_oracle_hears_no_false_sentence(lying_village):
    for me, mind in ARMS["solo"].minds(lying_village, SETTINGS).items():
        assert set(mind.said.author) == {me}
    for mind in ARMS["oracle"].minds(lying_village, SETTINGS).values():
        error = np.abs(measure(lying_village.truth, mind.said) - mind.said.b)
        assert (error <= mind.said.eps).all()


def test_robust_regression_discounts_the_speaker_who_contradicts_the_rest():
    rng = np.random.default_rng(0)
    places = rng.normal(size=(12, FEATURES)) * 0.7
    said = [value(x, 1.0, 0.06, author) for author in (0, 1, 2) for x in places]
    said += [value(x, -2.0, 0.06, 3) for x in places]
    mind = RobustMind(body(0), me=0, ridge=0.05, scale=0.1, threshold=0.2)
    mind.add(join(said))
    mind.settle()
    assert np.allclose(mind.predict(places), 1.0, atol=0.2)
    assert mind.alarmed()
    assert mind.said.author[mind.choose_check()] == 3


def test_nearest_neighbour_controller_repeats_the_best_known_place():
    mind = NearestRule(body(0), neighbours=1)
    mind.add(join([value(HERE, 1.0, 0.06, 0), value(THERE, 2.0, 0.06, 0)]))
    mind.settle()
    assert np.allclose(mind.predict(np.stack([HERE + 0.01, THERE])), [1.0, 2.0])


def test_shared_body_averaging_agrees_on_one_mind(lying_village):
    minds = ARMS["fedavg"].minds(lying_village, SETTINGS)
    births = np.stack([mind.birth for mind in minds.values()])
    assert np.allclose(births, births[0]) and np.abs(births).max() > 0
    private = ARMS["weight_average"].minds(lying_village, SETTINGS)
    assert len({mind.body.width for mind in private.values()}) > 1


def test_the_hybrid_tries_by_tension_but_acts_by_regression(lying_village):
    hybrid = ARMS["proof_then_ridge"].minds(lying_village, SETTINGS)
    full = ARMS["farkas"].minds(lying_village, SETTINGS)
    sites = lying_village.options[0, 0]
    for me in full:
        assert hybrid[me].tension == full[me].tension
        assert not np.allclose(hybrid[me].predict(sites), full[me].predict(sites))


def test_reweighting_alone_never_opens_a_trial(lying_village):
    life = life_of("reweight_only", lying_village)
    assert life.checks == life.proofs == 0


def test_claims_carry_the_inventors_thresholds():
    claims = {claim.name: claim for claim in EXPERIMENT.claims}
    assert claims["no_false_proofs"].min_gain <= 0.01
    assert claims["proofs_travel"].min_gain >= 0.80
    halved = [c for c in EXPERIMENT.claims if c.metric == "log2_regret_honest"]
    assert len(halved) == 4 and all(c.min_gain >= 1.0 for c in halved)
    assert EXPERIMENT.full_seeds >= 20


def test_a_proof_is_quoted_only_once_it_has_grown_past_the_bound():
    mind = FarkasMind(body(0), me=0, radius=3.0, ripe=2.0)
    mind.add(contradiction())
    mind.settle()
    assert mind.alarmed() and mind.ripe()
    mind.tension = 1.5 * mind.bound
    assert mind.alarmed() and not mind.ripe()


def test_a_wider_margin_keeps_more_tension_in_the_quote():
    society = build_society(206, "ring5").of_listeners(3)
    minds = [m for m in ARMS["farkas"].minds(society, SETTINGS).values() if m.ripe()]
    assert minds

    def kept(mind, margin):
        again = Mind(mind.body)
        again.add(shrink_proof(mind, mind.bound, margin))
        again.ruminate(300, stop=3 * mind.bound)
        return again.tension / mind.bound

    thin = [kept(mind, 1.1) for mind in minds]
    thick = [kept(mind, 2.0) for mind in minds]
    assert min(thin) > 1.0
    assert sum(thick) > sum(thin)


def test_a_few_sweeps_already_reach_the_exact_optimum():
    """Optimality: idle sentences fit, working ones sit exactly on their edge."""
    society = build_society(200, "honest").of_listeners(3)
    for me in society.honest:
        mind = Mind(arms.body_of(society, me))
        mind.add(arms.heard_by(society, me))
        mind.ruminate(60)
        error = mind.said.b - mind.gram @ mind.multipliers
        works = mind.multipliers != 0
        edge = np.sign(mind.multipliers) * mind.said.eps
        assert np.abs(error - edge)[works].max() < 2e-3
        assert (np.abs(error) - mind.said.eps)[~works].max() < 2e-3


def test_a_rehearsed_ring_stays_quiet_and_a_slightly_larger_lie_would_not():
    rng = np.random.default_rng(3)
    places = rng.normal(size=(15, FEATURES)) * 0.5
    public = join([value(x, 1.0, 0.06, 1) for x in places])

    def plan(height):
        return [value(x, 1.0 - height, 0.06, 2) for x in places + 0.1]

    for ear in (ring.TensionEar(body(1), public, 5.0), ring.RegressionEar(body(1), public, 0.1, 0.1)):
        height = ring.largest_quiet_lie([ear], plan)
        assert 0.0 < height < ring.HIGHEST
        assert ear.quiet(join(plan(height)))
        assert not ear.quiet(join(plan(height + 0.05)))


def test_an_exact_step_is_refused_when_it_would_lower_tension():
    """A check repeats the place it checks, so the exact step can be singular."""
    rng = np.random.default_rng(0)
    taken = 0
    for _ in range(2000):
        n = int(rng.integers(2, 6))
        rows = body(1, 200)(rng.normal(size=(n, FEATURES)))
        rows = np.concatenate([rows, rows[:1] * (1 + 1e-15)])
        gram, target = rows @ rows.T, rng.normal(size=n + 1)
        eps, lam = np.full(n + 1, 0.06), rng.normal(size=n + 1) * 0.1
        before = tension_of(gram @ lam, target, eps, lam)
        after = exact_step(gram, target, eps, lam, limit=np.inf)
        if after is not None:
            taken += 1
            assert tension_of(gram @ after, target, eps, after) >= before
    assert taken > 100
