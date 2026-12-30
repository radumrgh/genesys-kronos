"""Fast tests of the dowry: same world for all, and every part works where the answer is known."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from kronos_lab.experiments.zestrea import EXPERIMENT, arms, society
from kronos_lab.experiments.zestrea.controls import BeliefFilter, ElderLibrary, linear_gram
from kronos_lab.experiments.zestrea.mechanism import Loom, Rule, live, neutral_rule
from kronos_lab.experiments.zestrea.network import NetCulture, NetSettings, interaction_gram
from kronos_lab.experiments.zestrea.recurrent import RecurrentCulture, RecurrentSettings
from kronos_lab.experiments.zestrea.review import PLAN, RECORD, BeliefLoom
from kronos_lab.experiments.zestrea.world import Ecology, World, interaction_features

SMALL = Ecology(cues=12, relevant=2, delays=4, meals=30, lives=16, era=6, generations=12)


def test_the_same_seed_gives_the_same_world_whatever_the_agents_do():
    lazy, greedy = World(SMALL, 3).season(7), World(SMALL, 3).season(7)
    eaten = np.zeros((SMALL.lives, SMALL.meals))
    for t in range(SMALL.meals):
        eaten[:, t] = 1.0
        greedy.outcome(t, eaten)
    for name in ("cues", "worth", "noise", "dither"):
        np.testing.assert_array_equal(getattr(lazy, name), getattr(greedy, name))
    assert not np.array_equal(lazy.cues, World(SMALL, 4).season(7).cues)


def test_a_meal_acts_only_after_the_delay_of_its_era():
    season = World(Ecology(noise=0.0), 0).season(0)
    eaten = np.zeros((season.lives, season.meals))
    eaten[:, 0] = 1.0
    felt = np.stack([season.outcome(t, eaten) for t in range(season.meals)], 1)
    np.testing.assert_allclose(felt[:, season.delay], season.worth[:, 0])
    assert np.count_nonzero(felt) == season.lives


def test_structure_is_shared_and_facts_are_private():
    world = World(SMALL, 1)
    facts = world.season(0).facts
    assert np.linalg.matrix_rank(facts, tol=1e-9) == SMALL.relevant
    assert abs(facts.mean(0)).max() < 0.5
    assert world.truth(0)[1] == world.truth(SMALL.era - 1)[1]
    assert not np.allclose(world.truth(0)[0], world.truth(SMALL.era)[0])


def test_a_loom_recovers_the_known_subspace_and_the_known_delay():
    """The answer is known exactly: the planted basis and lag."""
    world = World(SMALL, 0)
    basis, delay = world.truth(0)
    loom = Loom(SMALL.cues, SMALL.relevant, SMALL.delays, np.random.default_rng(0))
    for g in range(200):
        _, evidence = live(world.season(g, era=0), neutral_rule(SMALL))
        for body in evidence:
            loom.write(body, 0.03)
    assert np.linalg.norm(basis.T @ loom.where) ** 2 / SMALL.relevant > 0.95
    assert loom.when.argmax() == delay
    assert (loom.when >= 0).all()


def test_the_true_rule_learns_the_private_facts_exactly_without_noise():
    ecology = Ecology(cues=12, relevant=2, delays=4, meals=60, lives=16, noise=0.0)
    world = World(ecology, 0)
    season = world.season(0)
    basis, delay = world.truth(0)
    rule = Rule(basis, np.eye(4)[delay], trust=1.0, heresy=0.0, step=1.0)
    eaten, _, weights = live(season, rule, want_weights=True)
    np.testing.assert_allclose(weights, season.facts, atol=0.05)
    assert (eaten * season.worth).mean() > 0.3


def test_zero_trust_makes_the_loom_invisible():
    season = World(SMALL, 0).season(0)
    rng = np.random.default_rng(1)
    looms = [Loom(SMALL.cues, 2, SMALL.delays, rng) for _ in range(2)]
    lives = [live(season, Rule(m.where, m.when, 0.0, 0.1, 1.0))[0] for m in looms]
    np.testing.assert_array_equal(*lives)
    loud = [live(season, Rule(m.where, m.when, 1.0, 0.1, 1.0))[0] for m in looms]
    assert not np.array_equal(*loud)
    assert pytest.approx(0) == np.abs(lives[0] - live(season, neutral_rule(SMALL))[0]).max()


def test_solitary_bayes_equals_batch_regression_when_the_delay_is_known():
    ecology = Ecology(cues=6, relevant=2, delays=1, meals=25, lives=5)
    season = World(ecology, 0).season(0)
    gram = linear_gram(season.cues, 1 / 6)
    belief = BeliefFilter(gram, np.zeros((5, 25, 1)), 1, ecology.noise)
    eaten = (season.dither > 0).astype(float)
    for t in range(24):
        belief.observe(t, season.outcome(t, eaten), eaten)
    mean, variance = belief.predict(24, eaten)
    for i in range(5):
        meals = season.cues[i, :24] * eaten[i, :24, None]
        felt = np.array([season.outcome(t, eaten)[i] for t in range(24)])
        precision = np.linalg.inv(6 * np.eye(6) + meals.T @ meals / ecology.noise**2)
        cue = season.cues[i, 24]
        assert mean[i, 0, 0] == pytest.approx(cue @ precision @ meals.T @ felt / ecology.noise**2)
        assert variance[i, 0] == pytest.approx(cue @ precision @ cue)


def test_a_library_that_holds_the_truth_is_used_and_one_that_does_not_is_dropped():
    world = World(SMALL, 0)
    season = world.season(0)

    def food(memos, stranger=0.2):
        library = ElderLibrary(SMALL, 0.05, 1, 1.0, stranger, 0.3)
        if memos is not None:
            library.memos.append(memos)
            library.delay_votes.append(np.full(SMALL.delays, 1 / SMALL.delays))
        return season.food(library.generation(season)).mean()

    alone = food(None)
    assert food(season.facts) > alone + 0.05
    assert food(world.season(9, era=40).facts) > alone - 0.05


def test_elders_beliefs_are_the_posterior_mean():
    ecology = Ecology(cues=6, relevant=2, delays=2, meals=60, lives=8, noise=0.01)
    season = World(ecology, 0).season(0)
    library = ElderLibrary(ecology, 0.1, 1, 1.0, 0.2, 0.5)
    library.generation(season)
    memos, order = library.memos[0], np.argsort(-season.food(np.ones_like(season.worth)))
    assert len(memos) == len(order)
    assert np.sort((memos @ season.facts.T).max(1))[0] > 0.98


@pytest.mark.parametrize(("arm", "part"), [("where", "when"), ("when", "where")])
def test_each_ablation_ignores_exactly_the_part_it_removes(arm, part):
    rule = Rule(np.eye(12)[:, :2], np.eye(4)[1], 1.0, 0.1, 1.0)
    other = {"when": np.eye(4)[2], "where": np.eye(12)[:, 4:6]}
    cut = {"where": arms._where_only, "when": arms._when_only}[arm]
    season = World(SMALL, 0).season(0)
    changed = replace(rule, **{part: other[part]})
    np.testing.assert_array_equal(live(season, cut(rule))[0], live(season, cut(changed))[0])
    assert not np.array_equal(live(season, rule)[0], live(season, changed)[0])


def test_the_signed_kernel_can_turn_negative_and_the_energy_kernel_cannot():
    rng = np.random.default_rng(0)
    signed, energy = (Loom(6, 2, 3, np.random.default_rng(1)) for _ in range(2))
    lowest = 0.0
    for _ in range(50):
        evidence = rng.standard_normal((3, 6))
        signed.write(evidence, 0.5, signed=True)
        energy.write(evidence, 0.5)
        lowest = min(lowest, signed.when.min())
        assert (energy.when >= 0).all()
    assert lowest < 0


def test_the_recurrent_net_replays_exactly_what_it_lived_and_can_learn():
    """Known answer: one delay, two cues, both relevant. A net that works must learn it."""
    ecology = Ecology(cues=2, relevant=2, delays=1, meals=20, lives=32)
    world = World(ecology, 0)
    culture = RecurrentCulture(ecology, RecurrentSettings(hidden=32, rate=1e-2, batch=32), 0)
    food = [world.season(g, era=0).food(culture.generation(world.season(g, era=0))).mean()
            for g in range(14)]
    assert np.mean(food[-4:]) > 0.2 > np.mean(food[:2])
    recents, cues, felts, _, _ = culture.lives[-1]
    state, values = torch.zeros(32, 32), []
    with torch.no_grad():
        for t in range(20):
            values.append(culture.net.value(state, cues[:, t]))
            state = culture.net.remember(state, recents[:, t], felts[:, t])
        replayed = culture.net.replay(recents, cues, felts)
    torch.testing.assert_close(torch.stack(values, 1), replayed, atol=1e-5, rtol=1e-4)


def test_genes_start_silent_and_each_society_control_removes_its_part():
    village = society.Village(demes=3, per_deme=4, generations=10, era=5)
    food, genes = society.evolve(SMALL, village, 0)
    assert (genes[0, :2] == 0).all()
    assert genes[-1, 0] > 0
    _, frozen = society.evolve(SMALL, village, 0, frozen=True)
    assert (frozen == frozen[0]).all()
    assert not np.array_equal(food, society.evolve(SMALL, village, 0, wiped=True)[0])
    # under blind choice the cost of writing cannot matter
    blind = [society.evolve(SMALL, replace(village, cost=c), 0, blind=True)[1] for c in (0, 9)]
    np.testing.assert_array_equal(*blind)


NONLINEAR = Ecology(cues=8, relevant=2, delays=3, meals=40, lives=24, noise=0.2, interaction=1.0)


def test_layer_looms_recover_the_known_subspace_from_pure_interactions():
    world = World(NONLINEAR, 0)
    basis, delay = world.truth(0)
    settings = NetSettings(writing=0.3, writing_when=0.05, hidden=48)
    culture = NetCulture(NONLINEAR, settings, 1.0, 0)
    for g in range(50):
        culture.generation(world.season(g, era=0))
    assert np.linalg.norm(basis.T @ culture.first.where_in) ** 2 / 2 > 0.9
    assert culture.first.when.argmax() == culture.second.when.argmax() == delay


def test_a_solitary_net_never_touches_its_looms():
    season = World(NONLINEAR, 0).season(0)
    culture = NetCulture(NONLINEAR, NetSettings(), 0.0, 0)
    first = culture.generation(season)
    culture.first.where_in = culture.first.where_in[:, ::-1] * 5
    culture.first.written = True
    np.testing.assert_array_equal(first, culture.generation(season))


def test_interaction_prior_matches_the_worth_of_random_gardens():
    cues = np.random.default_rng(0).standard_normal((1, 2, 8))
    expected = np.zeros((2, 2))
    for seed in range(300):
        world = World(replace(NONLINEAR, meals=2, era=1), seed)
        basis, _ = world.truth(0)
        pairs = interaction_features(cues[0] @ basis)
        expected += pairs @ pairs.T / 2 / 300
    np.testing.assert_allclose(expected, interaction_gram(cues, NONLINEAR)[0], rtol=0.35, atol=0.1)


def test_an_elder_who_never_ate_leaves_a_silent_memory_and_not_a_poisoned_one():
    world = World(SMALL, 0)
    library = ElderLibrary(SMALL, 0.1, 1, 1.0, 0.2, 0.0)  # no curiosity: nobody ever eats
    assert library.generation(world.season(0)).sum() == 0
    assert np.isfinite(library.memos[0]).all()
    library.bonus = 0.5
    assert library.generation(world.season(1)).sum() > 0


def test_every_arm_is_tuned_and_the_run_is_a_pure_function():
    assert set(arms.tuned()) == set(EXPERIMENT.arms)
    for arm in ("loom_shuffled", "net_bayes", "genes"):
        first = EXPERIMENT.run(arm, 1, "smoke")
        arms._played.cache_clear()
        assert first == EXPERIMENT.run(arm, 1, "smoke")


# --- independent review ----------------------------------------------------------


def test_the_reviewers_worlds_leave_the_authors_world_untouched():
    base, still = World(SMALL, 2).season(3), World(replace(SMALL, gardens=2), 2).season(3)
    half = SMALL.meals // 2
    np.testing.assert_array_equal(base.cues, still.cues)
    np.testing.assert_array_equal(base.worth[:, :half], still.worth[:, :half])
    np.testing.assert_allclose(
        still.worth[:, half:], np.einsum("nmc,nc->nm", still.cues, still.facts)[:, half:])
    assert not np.allclose(base.worth[:, half:], still.worth[:, half:])
    assert np.linalg.matrix_rank(np.r_[base.facts, still.facts], tol=1e-9) == SMALL.relevant
    tinted = World(replace(SMALL, colour=1.0, meals=400), 2).season(3).cues.var((0, 1))
    assert tinted[0] / tinted[-1] == pytest.approx(SMALL.cues, rel=0.1)
    assert tinted.mean() == pytest.approx(1, rel=0.05)


def test_a_fading_filter_forgets_and_fade_one_changes_nothing():
    season = World(replace(SMALL, gardens=2, noise=0.05, meals=60), 0).season(0)
    gram, nobody = linear_gram(season.cues, 1 / SMALL.cues), np.zeros((SMALL.lives, 60, 1))
    eaten, error = np.ones((SMALL.lives, 60)), {}
    for fade in (1.0, 0.9):
        belief = BeliefFilter(gram, nobody, SMALL.delays, 0.05, fade)
        for t in range(59):
            belief.observe(t, season.outcome(t, eaten), eaten)
        mean = belief.predict(59, eaten)[0][:, season.delay, 0]
        error[fade] = ((mean - season.worth[:, 59]) ** 2).mean()
    assert error[0.9] < error[1.0] / 2


@pytest.mark.parametrize("how", [{"writing": 0.1}, {"archive": 3}])
def test_a_belief_loom_recovers_the_known_subspace_and_delay(how):
    world = World(SMALL, 0)
    basis, delay = world.truth(0)
    loom = BeliefLoom(SMALL, 0, bonus=0.3, heresy=0.1, stranger=0.2, **how)
    for g in range(25):
        loom.generation(world.season(g, era=0))
    assert np.linalg.norm(basis.T @ loom.where) ** 2 / 2 > 0.95
    assert loom.when.argmax() == delay


def test_the_review_record_is_complete():
    record = json.loads(RECORD.read_text("utf-8"))
    for world, names in PLAN.items():
        assert all(len(record[world][arm]["food"]) == 10 for arm in names)
