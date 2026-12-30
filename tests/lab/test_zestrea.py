"""Fast tests of the dowry: same world for all, and every part works where the answer is known."""

import numpy as np
import pytest

from kronos_lab.experiments.zestrea.mechanism import Loom, Rule, live, neutral_rule
from kronos_lab.experiments.zestrea.world import Ecology, World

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
