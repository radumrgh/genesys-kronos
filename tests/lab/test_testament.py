"""Fast tests of the testament: every part is checked where the answer is known."""

import json
from dataclasses import replace

import numpy as np
import pytest

from kronos_lab.experiments.testament import EXPERIMENT, arms, power
from kronos_lab.experiments.testament.body import Prior, live
from kronos_lab.experiments.testament.controls import Library, Statistician
from kronos_lab.experiments.testament.mechanism import Testament, regress
from kronos_lab.experiments.zestrea.controls import BeliefFilter, bayes_live, linear_gram
from kronos_lab.experiments.zestrea.world import Ecology, World

SMALL = Ecology(cues=12, relevant=2, delays=4, meals=24, lives=12, era=6, generations=12)
READER = {"bonus": 0.3, "caution": 1.0, "stranger": 0.1, "inertia": 0.02, "doubt": 0.3}


def plain_prior(season, eco, elders=None, spread=1.0):
    guess = np.zeros((season.lives, season.meals, 1)) if elders is None else season.cues @ elders.T
    return Prior(spread * linear_gram(season.cues, 1 / eco.cues), guess,
                 np.full(eco.delays, -np.log(eco.delays)), 0.0)


def overlap(where, basis):
    return np.linalg.norm(basis.T @ np.linalg.qr(where)[0]) ** 2 / basis.shape[1]


# --- the body every Bayesian arm shares ----------------------------------------


def test_the_body_equals_the_exact_filter_of_the_earlier_experiment():
    season = World(SMALL, 0).season(0)
    elders = np.random.default_rng(1).standard_normal((3, SMALL.cues)) / SMALL.cues**0.5
    ours = live(season, [plain_prior(season, SMALL), plain_prior(season, SMALL, elders, 0.3)],
                SMALL.noise, bonus=0.4, prune=0.0)
    flat = np.full((1, SMALL.delays, 1), -np.log(SMALL.delays))
    filters = [
        BeliefFilter(linear_gram(season.cues, 1 / SMALL.cues),
                     np.zeros((SMALL.lives, SMALL.meals, 1)), SMALL.delays, SMALL.noise),
        BeliefFilter(linear_gram(season.cues, 0.3 / SMALL.cues), season.cues @ elders.T,
                     SMALL.delays, SMALL.noise)]
    eaten, chosen = bayes_live(season, filters, [flat, flat - np.log(3)], 0.4)
    np.testing.assert_array_equal(ours.eaten, eaten)
    np.testing.assert_allclose(ours.lags, sum(p.sum(2) for p in chosen), atol=1e-9)
    np.testing.assert_allclose(ours.parts[:, 1], chosen[1].sum((1, 2)), atol=1e-9)


def test_forgetting_unlikely_hypotheses_hardly_changes_a_life():
    season = World(SMALL, 0).season(0)
    full, pruned = (live(season, [plain_prior(season, SMALL)], SMALL.noise, 0.4, prune=p)
                    for p in (0.0, 1e-4))
    assert (full.eaten != pruned.eaten).mean() < 0.01


def test_a_body_that_knows_facts_expire_finds_the_moment_they_did():
    """Two known elders; the garden is the first one's, then the second one's."""
    eco = replace(SMALL, noise=0.1, delays=2)
    season = World(eco, 0).season(0)
    elders = np.eye(eco.cues)[:2] * 1.0
    worth = np.where(np.arange(eco.meals) < 12, season.cues[..., 0], season.cues[..., 1])
    season = replace(season, worth=worth)
    fixed, aware = (live(season, [plain_prior(season, eco, elders, 1e-4)], eco.noise, 0.0,
                         hazard=h) for h in (0.0, 0.1))
    best = np.maximum(worth, 0).mean()
    assert season.food(aware.eaten).mean() > 0.85 * best > season.food(fixed.eaten).mean() + 0.05
    assert all(12 in np.flatnonzero(cuts) for cuts in aware.cuts)


def test_without_change_the_body_reports_no_cut():
    season = World(SMALL, 0).season(0)
    assert not live(season, [plain_prior(season, SMALL)], SMALL.noise, 0.3).cuts.any()


# --- what an elder believes at death -------------------------------------------


@pytest.mark.parametrize("cut", [None, 10])
def test_a_deathbed_belief_is_the_exact_posterior(cut):
    """Checked against plain Bayesian regression in the space of gardens."""
    rng = np.random.default_rng(2)
    cues, eaten = rng.standard_normal((24, 12)), (rng.random(24) < 0.7).astype(float)
    felt, lag, noise = rng.standard_normal(24), 3, 0.5
    root = np.concatenate([0.6 * rng.standard_normal((12, 2)), 0.2 * np.eye(12)], 1)
    prior = root @ root.T
    cuts = np.zeros(24, bool)
    if cut:
        cuts[cut] = True
    got = regress(cues, eaten, felt, cuts, [lag], root, noise)
    for b, meals in enumerate(np.split(np.arange(24), [cut] if cut else [])):
        meals = meals[meals < 24 - lag]
        x, y = cues[meals] * eaten[meals, None], felt[meals + lag]
        cov = np.linalg.inv(np.linalg.inv(prior) + x.T @ x / noise**2)
        np.testing.assert_allclose(got.means[0, b], cov @ x.T @ y / noise**2, atol=1e-9)
        np.testing.assert_allclose(got.covariance(0, b), cov, atol=1e-9)
    from scipy.stats import multivariate_normal
    same = np.equal.outer(np.cumsum(cuts), np.cumsum(cuts))[: 24 - lag, : 24 - lag]
    x = cues[: 24 - lag] * eaten[: 24 - lag, None]
    exact = multivariate_normal(np.zeros(21), same * (x @ prior @ x.T) + 0.25 * np.eye(21))
    noise_only = multivariate_normal(np.zeros(3), 0.25 * np.eye(3)).logpdf(felt[:3])
    constant = 12 * np.log(2 * np.pi)
    np.testing.assert_allclose(got.log_evidence[0] - constant,
                               exact.logpdf(felt[3:]) + noise_only, atol=1e-8)


# --- the testament --------------------------------------------------------------


def grown(seed=0, generations=25, eco=SMALL, **changes):
    world = World(eco, seed)
    will = Testament(eco, **{**READER, **changes})
    for g in range(generations):
        will.generation(world.season(g, era=0))
    return will, world


@pytest.mark.parametrize("how", [{}, {"pooled": True}, {"means_only": True}])
def test_the_object_finds_the_planted_directions_and_delay(how):
    will, world = grown(**how)
    basis, delay = world.truth(0)
    assert overlap(will.where, basis) > 0.9
    assert will.when.argmax() == delay and will.when.max() > 0.7 * will.when.sum()


def test_the_object_holds_104_numbers_and_the_library_thirty_times_more():
    eco = Ecology(generations=3)
    will, shelf = Testament(eco, **READER), Library(eco, 0.24, 0.05, 0.5, memory=2)
    for g in range(3):
        season = World(eco, 0).season(g)
        will.generation(season)
        shelf.generation(season)
    assert will.size == 48 * 2 + 8 == 104
    assert shelf.size == 64 * 48 + 8
    assert shelf.size / will.size > 29


def test_deaths_write_one_at_a_time_and_only_the_past_is_read(monkeypatch):
    """The object after i deaths does not depend on anyone who dies later."""
    season = World(SMALL, 0).season(0)
    seen = []
    for change in (0.0, 5.0):
        will = Testament(SMALL, **READER)
        states = []
        write = Testament.write

        def spy(self, *args, states=states, **kw):
            write(self, *args, **kw)
            states.append(self.where.copy())

        monkeypatch.setattr(Testament, "write", spy)
        noise = season.noise.copy()
        noise[-1] += change  # only the last to die lives another life
        will.generation(replace(season, noise=noise))
        monkeypatch.setattr(Testament, "write", write)
        seen.append(states)
    assert len(seen[0]) == SMALL.lives
    for i in range(SMALL.lives - 1):
        np.testing.assert_array_equal(seen[0][i], seen[1][i])
    assert not np.allclose(seen[0][-1], seen[1][-1])


def test_after_a_revolution_the_doubt_of_the_dead_replaces_the_object():
    will, world = grown()
    new, _ = world.truth(SMALL.era)
    before = overlap(will.where, new)
    doubts = []
    for g in range(100, 112):
        will.generation(world.season(g, era=1))
        doubts.append(will.last_doubt)
    assert before < 0.6 < 0.85 < overlap(will.where, new)
    assert doubts[0] > 0.3 > 0.1 > doubts[-1]  # its first dead already repair it for the later


def test_certain_doubt_writes_a_finite_belief():
    """In this very case the chances of eight delays add up to a hair above one."""
    eco = replace(SMALL, delays=8, meals=10, lives=40)
    will = Testament(eco, **{**READER, "stranger": 1 - 2e-16})
    for g in range(3):
        will.generation(World(eco, 1).season(g))
        assert np.isfinite(will.where).all()


def test_a_newborn_can_refuse_a_false_object():
    eco = replace(SMALL, meals=40)
    will, _ = grown(eco=eco)
    other = World(eco, 9).season(0)
    life = will.live(other)
    assert life.parts[:, 0].mean() > 0.7  # belief that the object is false
    own = World(eco, 0).season(50, era=0)
    assert will.live(own).parts[:, 0].mean() < 0.2


@pytest.mark.parametrize("off, part", [
    ({"doubt": 0.0}, "doubt"), ({"reread": False}, "reread"), ({"means_only": True}, "spread")])
def test_each_ablation_changes_the_object(off, part):
    full, cut = grown(generations=4)[0], grown(generations=4, **off)[0]
    assert not np.allclose(full.where @ full.where.T, cut.where @ cut.where.T), part


def test_the_delay_alone_never_carries_a_direction():
    will, _ = grown(where_too=False)
    assert will.size == SMALL.delays
    assert np.count_nonzero(will.where) == 0


def test_visitors_at_a_revolution_leave_no_trace():
    settings = arms.first_settings("testament", "base")
    visitors = []
    with_them = arms.curve("testament", SMALL, 0, settings, visitors)
    np.testing.assert_array_equal(with_them, arms.curve("testament", SMALL, 0, settings))
    assert len(visitors) == arms.VISITS


# --- controls -------------------------------------------------------------------


def test_a_library_changes_elder_in_mid_life():
    """The library holds the truth about both gardens of every life."""
    eco = replace(SMALL, meals=40, gardens=2, noise=0.2, cues=12)
    world = World(eco, 0)
    season = world.season(0)
    basis, _ = world.truth(0)
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    elders = np.stack([np.cos(angles), np.sin(angles)], 1) @ basis.T
    food = []
    for hazard in (0.0, 0.1):
        shelf = Library(eco, 0.05, 0.01, 0.2, memory=1, hazard=hazard)
        shelf.memos.append(elders)
        shelf.votes.append(np.eye(eco.delays)[season.delay])
        food.append(season.food(shelf.generation(season).eaten).mean())
    assert food[1] > food[0] + 0.03


def test_elders_leave_one_memory_for_each_garden_they_knew():
    eco = replace(SMALL, meals=40, gardens=2, noise=0.1)
    world = World(eco, 0)
    shelf = Library(eco, 0.3, 0.05, 0.3, memory=1, hazard=0.1)
    for g in range(4):
        shelf.generation(world.season(g, era=0))
    assert len(shelf.memos[-1]) > 1.5 * eco.lives


def test_the_statistician_recovers_the_known_covariance():
    world = World(SMALL, 0)
    office = Statistician(SMALL, bonus=0.3, heresy=0.05, candour=0.5, stranger=0.1, window=4)
    for g in range(8):
        office.generation(world.season(g, era=0))
    assert overlap(office.where, world.truth(0)[0]) > 0.93


def test_every_arm_meets_the_same_world(monkeypatch):
    seen = {}
    season_of = World.season

    def spy(self, generation, *args, **kw):
        season = season_of(self, generation, *args, **kw)
        if self.key[1] == 0:
            seen.setdefault(arm, {})[generation] = float(season.cues.sum() + season.noise.sum())
        return season

    monkeypatch.setattr(World, "season", spy)
    for arm in arms.ARMS:
        arms.play(arm, "base", 1, "smoke", arms.first_settings(arm, "base"))
    full = seen["testament"]
    for arm, record in seen.items():
        assert record.items() <= full.items(), arm


# --- the contract ---------------------------------------------------------------


def test_newborns_start_undecided():
    for world, chosen in arms.tuned().items():
        for arm in set(chosen) & set(arms.FAMILY):
            assert chosen[arm]["stranger"] == 0.5, (world, arm)


def test_a_full_run_uses_seeds_from_6000():
    assert arms.world_seed(1000, "full") == 6000
    assert arms.world_seed(1015, "full") == 6015
    assert arms.world_seed(0, "smoke") == 0
    with pytest.raises(ValueError):
        arms.world_seed(3, "full")


def test_the_run_is_a_pure_function_and_every_claim_has_its_metric():
    arms.played.cache_clear()
    first = {a: arms.run(a, 0, "smoke") for a in EXPERIMENT.arms}
    arms.played.cache_clear()
    assert first["testament"] == arms.run("testament", 0, "smoke")
    for claim in EXPERIMENT.claims:
        for arm in filter(None, (claim.contender, claim.opponent)):
            assert np.isfinite(first[arm][claim.metric]), claim.name


def test_thresholds_follow_from_the_rule_and_the_tuning_seeds():
    record = json.loads(power.RECORD.read_text("utf-8"))
    assert max(record["seeds"]) < 1000
    expected = power.thresholds(record)
    for claim in EXPERIMENT.claims:
        assert claim.min_gain == pytest.approx(expected[claim.name]), claim.name


def test_all_arms_had_the_same_tuning_budget():
    record = json.loads(arms.TUNING_FILE.read_text("utf-8"))
    for world, entries in record.items():
        assert set(entries) == set(arms.PLAN[world])
        trials = {arm: len(entry["trials"]) for arm, entry in entries.items()}
        assert {trials.pop(a) for a in ("testament", "library", "statistician")} == {32}, world
        assert set(trials.values()) == {24}, world


def test_the_saved_result_is_one_full_run_of_the_frozen_claims_on_unseen_worlds():
    folder = arms.TUNING_FILE.parent
    result = json.loads((folder / "result.json").read_text("utf-8"))
    frozen = json.loads((folder / "claims.json").read_text("utf-8"))
    assert [c["name"] for c in result["claims"]] == [c["name"] for c in frozen["claims"]]
    for series in result["arms"].values():
        assert series["world_seed"] == [6000 + i for i in range(16)]
