"""Mortmain: the world is shared, the money is a gradient, the dead teach exactly."""

from __future__ import annotations

import numpy as np
import pytest

from kronos_lab.experiments.mortmain import EXPERIMENT, arms
from kronos_lab.experiments.mortmain.controls import (
    Central,
    Detective,
    Evolution,
    Ignorant,
    Networks,
    Oracle,
    Taboo,
    conjunctions,
)
from kronos_lab.experiments.mortmain.mechanism import Mortmain, Settings
from kronos_lab.experiments.mortmain.review import ReviewWorld
from kronos_lab.experiments.mortmain.world import (
    BACKGROUND,
    KINDS,
    PRACTICES,
    World,
    live,
    plan,
)


def bodies(*sets, width=PRACTICES):
    out = np.zeros((len(sets), width))
    for row, practices in enumerate(sets):
        out[row, list(practices)] = 1
    return out


def village(seed=0, width=PRACTICES, **settings):
    return Mortmain(width, np.random.default_rng(seed), Settings(**settings))


@pytest.mark.parametrize("kind", KINDS)
def test_the_same_seed_gives_the_same_world(kind):
    one, two, other = World(3, kind, 12), World(3, kind, 12), World(4, kind, 12)
    probe = np.random.default_rng(0).random((50, one.width)) < 0.2
    for name in ("value", "available", "luck"):
        assert np.array_equal(getattr(one, name), getattr(two, name))
        assert not np.array_equal(getattr(one, name), getattr(other, name))
    for t in (0, 11):
        assert np.array_equal(one.hazard(probe, t), two.hazard(probe, t))


def test_causes_change_halfway_but_not_all_of_them():
    world = World(0, "sparse", 12)
    before, after = world.causes(5), world.causes(6)
    same = (before == after).all(axis=1)
    assert 0 < same.sum() < len(before)


def test_the_planner_only_uses_what_is_available():
    world = World(0, "sparse", 2)
    value, offer = world.value, world.available[0]
    chosen = plan(lambda h: h @ value, value, offer, np.random.default_rng(0))
    assert (chosen.sum(axis=1) == 8).all()
    assert not (chosen.astype(bool) & ~offer).any()
    best = np.sort(np.where(offer, value, 0), axis=1)[:, -8:].sum(axis=1)
    assert np.allclose(chosen @ value, best, rtol=0.05)


def test_settlement_is_the_exact_gradient_of_the_log_likelihood():
    v = village()
    rng = np.random.default_rng(1)
    v.creed[:5] = bodies([0], [1, 2], [3, 4, 5], [1], [6, 7])
    v.quorum[:5] = v.creed[:5].sum(axis=1)
    v.wealth[:5] = [0.3, 1.0, 0.7, 0.2, 2.0]
    x = (rng.random((200, PRACTICES)) < 0.5).astype(float)
    died = rng.random(200) < 0.5

    def log_likelihood(wealth):
        alive = (1 - BACKGROUND) * np.exp(-(v.covers(x)[:, :5] @ wealth))
        return np.where(died, np.log(1 - alive), np.log(alive)).sum()

    step = 1e-6 * np.eye(5)
    numeric = [
        (log_likelihood(v.wealth[:5] + e) - log_likelihood(v.wealth[:5] - e)) / 2e-6
        for e in step
    ]
    assert np.allclose(v.cash_flow(x, died)[:5], numeric, rtol=1e-4)


def test_schism_reduces_a_death_to_its_cause():
    """Survivors did everything the dead man did except the lethal pair together."""
    v = village(readings=512)
    dead = bodies(range(8))[0]
    survivors = bodies([0, *range(2, 8)], range(1, 8))
    creed = v.schism(dead, survivors)
    assert np.flatnonzero(creed).tolist() == [0, 1]


def test_a_village_finds_the_one_lethal_pair():
    world = World(0, "sparse", 40)
    pair = np.zeros((1, PRACTICES))
    pair[0, np.argsort(-world.value)[:2]] = 1
    world.phases = [pair, pair]
    v = village()
    log = live(v, world)
    assert v.price(pair)[0] > 0.5
    assert log["auc"][-1] > 0.95
    assert log["hazard"][-10:].mean() < BACKGROUND + 0.005
    assert (v.creed[v.wealth > 0] == pair).all(axis=1).any()


def rich_village(**settings):
    """Two rich creeds and one poor one, plus a body for each."""
    v = village(**settings)
    v.creed[:3] = bodies([0], [1], [2])
    v.quorum[:3], v.wealth[:3] = 1, [2.0, 2.0, 0.1]
    return v


def test_wealth_is_frozen_without_a_market():
    x, died = bodies(range(8), range(8)), np.array([False, False])
    moving, frozen = rich_village(), rich_village(market=False, lifespan=2)
    moving.learn(x, died), frozen.learn(x, died)
    assert (moving.wealth[:3] < [2.0, 2.0, 0.1]).all()
    assert frozen.wealth[:3].tolist() == [2.0, 2.0, 0.1]
    frozen.learn(x, died)
    assert not frozen.wealth.any()  # creeds expire, whatever they were worth


def test_gossip_makes_poor_creeds_miss_some_ears_and_broadcast_does_not():
    poor = np.repeat(bodies([2]), 64, axis=0)
    rich = np.repeat(bodies([0]), 64, axis=0)
    gossip = rich_village(hear=10).beliefs()
    assert 0 < (gossip(poor) == 0).sum() and (gossip(rich) < 0).all()
    everyone = rich_village(gossip=False).beliefs()
    assert (everyone(poor) < 0).all()
    deaf = rich_village(gossip=False, deaf=0.5).beliefs()
    assert 10 < (deaf(poor) == 0).sum() < 54 and 10 < (deaf(rich) == 0).sum() < 54


def test_eviction_unseats_the_poorest_only_when_surprised():
    def full_house(**settings):
        v = village(**settings)
        v.creed[:] = bodies([39])
        v.quorum[:], v.wealth[:] = 1, np.linspace(0.5, 2, 64)
        return v

    x, died = bodies(range(8), range(8, 16), range(16, 24)), np.ones(3, bool)
    v, stubborn = full_house(), full_house(evict=0)
    v.learn(x, died), stubborn.learn(x, died)
    assert (v.creed[:3, 39] == 0).all() and (v.creed[3:, 39] == 1).all()
    assert (stubborn.creed[:, 39] == 1).all()


def test_without_schism_the_whole_life_is_the_creed():
    v = village(prune=False)
    v.learn(bodies(range(8), range(1, 9)), np.array([True, False]))
    assert (v.creed == bodies(range(8))).all()


def test_tolerance_accepts_a_creed_that_a_few_survivors_contradict():
    survivors = np.repeat(bodies([0], [2]), [1, 9], axis=0)
    body = bodies([0, 1])[0]
    strict, tolerant = village(), village(tolerance=0.2)
    assert all(strict.schism(body, survivors)[1] == 1 for _ in range(20))
    assert any(tolerant.schism(body, survivors)[1] == 0 for _ in range(20))


def test_shuffling_breaks_the_link_between_a_life_and_its_death():
    x = np.repeat(bodies(range(8), range(8, 16)), 32, axis=0)
    died = np.arange(64) < 32
    honest, shuffled = village(), village(shuffle=True)
    honest.learn(x, died), shuffled.learn(x, died)
    assert not honest.creed[:, 8:].any()
    assert shuffled.creed[:, 8:].any()


def test_the_registry_is_what_shows_a_grandparent():
    x, died = bodies([*range(8), *range(40, 48)], width=80), np.array([True])
    seeing, blind = village(width=80), village(width=80, registry=False)
    seeing.learn(x, died), blind.learn(x, died)
    assert seeing.creed[:, 40:].any()
    assert not blind.creed[:, 40:].any() and blind.creed[:, :40].any()


def test_a_council_with_every_vote_required_is_only_a_longer_creed():
    """The literal depth extension, creeds made of creeds, adds no function."""
    rng = np.random.default_rng(0)
    x = (rng.random((500, PRACTICES)) < 0.6).astype(float)
    v = village()
    v.creed[:4] = bodies([0, 1], [2, 3], [4], [0, 1, 2, 3, 4])
    v.quorum[:4], v.wealth[:4] = [2, 2, 3, 5], 1
    v.members[2, [0, 1]] = 1
    covered = v.covers(x)
    assert covered[:, 2].any() and np.array_equal(covered[:, 2], covered[:, 3])


def test_a_council_learns_a_dose_that_no_single_creed_can_state():
    """Any six of ten poisons kill. Survivors on record had at most five."""
    rng = np.random.default_rng(0)
    x = np.zeros((400, PRACTICES))
    np.put_along_axis(x, rng.random(x.shape).argsort(axis=1)[:, :8] % 14, 1, axis=1)
    died = x[:, :10].sum(axis=1) >= 6
    v = village(council=1.0, readings=512)
    body = bodies(range(6))[0]
    v._found(0, body, x[~died])
    assert v.quorum[0] == 6
    assert not v.covers(x[~died])[:, 0].any() and v.covers(body[None])[0, 0]


def run_against_one_pair(make, generations):
    """Known answer: exactly one pair kills, and it is the most tempting one."""
    world = World(0, "sparse", generations)
    pair = np.zeros((1, PRACTICES))
    pair[0, np.argsort(-world.value)[:2]] = 1
    world.phases = [pair, pair]
    log = live(make(world), world)
    return log["auc"][-1], log["hazard"][-10:].mean()


@pytest.mark.parametrize(
    "make, generations, least_auc, most_deaths",
    [
        (lambda w: Oracle(w), 10, 0.99, 0.031),
        (lambda w: Central(np.random.default_rng(0)), 40, 0.95, 0.06),
        (lambda w: Detective(np.random.default_rng(0)), 40, 0.95, 0.04),
        (lambda w: Taboo(np.random.default_rng(0)), 60, 0.90, 0.06),
        (lambda w: Networks(PRACTICES, np.random.default_rng(0)), 25, 0.90, 0.08),
        (lambda w: Evolution(w.value, PRACTICES, np.random.default_rng(0)), 60, 0.5, 0.2),
    ],
    ids=["oracle", "central", "detective", "taboo", "networks", "evolution"],
)
def test_every_control_works_when_the_answer_is_simple(
    make, generations, least_auc, most_deaths
):
    score, deaths = run_against_one_pair(make, generations)
    assert score >= least_auc
    assert deaths <= most_deaths


@pytest.mark.parametrize("head", ["sigmoid", "hazard"])
def test_the_networks_descend_the_true_gradient(head):
    rng = np.random.default_rng(0)
    net = Networks(PRACTICES, rng, fits=2, hidden=5, head=head)
    net.flat = net.flat.astype(float)
    net.layers = net._split(net.flat)
    x, died = (rng.random((30, PRACTICES)) < 0.3) * 1.0, rng.random(30) < 0.5
    copies = rng.poisson(1, (2, 30))
    _, gradient = net.loss_and_gradient(x, died, copies)
    for i in rng.integers(0, len(net.flat), 25):
        losses = []
        for step in (1e-6, -1e-6):
            net.flat[i] += step
            losses.append(net.loss_and_gradient(x, died, copies)[0])
            net.flat[i] -= step
        assert (losses[0] - losses[1]) / 2e-6 == pytest.approx(gradient[i], abs=1e-6)


def test_conjunctions_lists_every_small_set_of_a_life_once():
    sets, index = conjunctions(3)
    x = bodies([0, 3, 5, 7, 11, 13, 17, 39], range(8))
    for row, listed in zip(x, index(x), strict=True):
        assert len(set(listed)) == 8 + 28 + 56
        inside = np.flatnonzero(sets @ row == sets.sum(axis=1))
        assert sorted(listed) == inside.tolist()


def test_every_arm_meets_the_same_offers_and_the_same_luck(monkeypatch):
    seen = {}

    class Spy(World):
        def __init__(self, seed, kind, generations):
            super().__init__(seed, kind, generations)
            print_ = (self.value, self.available, self.luck, *self.phases)
            seen.setdefault(kind, []).append(b"".join(a.tobytes() for a in print_))

    monkeypatch.setattr(arms, "World", Spy)
    monkeypatch.setattr(arms, "GENERATIONS", {"smoke": 2})
    monkeypatch.setattr(arms, "ASKED_FROM", {"smoke": 1})
    monkeypatch.setattr(arms, "ASK_FOR", 12)
    reports = {arm: EXPERIMENT.run(arm, 5, "smoke") for arm in EXPERIMENT.arms}
    assert np.isfinite([v for r in reports.values() for v in r.values()]).all()
    for claim in EXPERIMENT.claims:
        assert claim.metric in reports[claim.contender]
        assert claim.opponent is None or claim.metric in reports[claim.opponent]
    assert set(seen) == set(KINDS)
    assert all(len(set(prints)) == 1 for prints in seen.values())


def test_a_run_is_a_pure_function_of_its_arguments():
    first = EXPERIMENT.run("ask_bounty", 1, "smoke")
    assert first == EXPERIMENT.run("ask_bounty", 1, "smoke")


def test_volunteers_go_where_they_are_sent():
    world, lives = World(0, "region", 3), []

    class Watcher(Ignorant):
        def learn(self, x, died):
            lives.append(x)

    for volunteers in ("region", "anywhere", "bounty"):
        live(Watcher(), world, volunteers=volunteers, asked_from=0)
    inside = [x[:, world.region].sum(axis=1).mean() for x in lives[::3]]
    assert inside[0] > 6 and inside[1] < 4 and inside[2] > 5.5


def test_the_detective_scores_a_subset_as_a_direct_count_does():
    rng = np.random.default_rng(0)
    lives = bodies(*(rng.permutation(12)[:8] for _ in range(60)))
    weight = rng.normal(size=60)
    detective = Detective(rng)
    practices = np.nonzero(lives[:2])[1].reshape(2, 8)
    shared = (lives.T[practices].transpose(0, 2, 1) @ (1 << np.arange(8))).astype(int)
    score = detective._score(shared, weight)
    for case in (0, 1):
        for code in (1, 6, 200, 255):
            subset = detective._decode(practices[case], np.array(code))
            covered = lives @ subset == subset.sum()
            expected = weight[covered].sum() + detective.prior[code]
            assert score[case, code] == pytest.approx(expected)


def test_the_review_worlds_change_one_thing():
    plain = World(2, "sparse", 40)
    x = np.maximum(plain.causes(0)[1:2], 0)  # does everything one cause needs
    antidote, weak = ReviewWorld(2, "antidote", 40), ReviewWorld(2, "weak", 40)
    assert np.array_equal(antidote.luck, plain.luck)
    assert antidote.hazard(x, 0)[0] == pytest.approx(plain.hazard(x, 0)[0])
    cured = np.maximum(x, antidote.antidote[0][1:2])
    assert antidote.hazard(cured, 0)[0] < plain.hazard(cured, 0)[0]
    assert 0.5 < weak.hazard(x, 0)[0] < 0.6
    plague = ReviewWorld(2, "plague", 40)
    nobody = np.zeros((1, PRACTICES))
    risks = {round(float(plague.hazard(nobody, t)[0]), 3) for t in range(40)}
    assert risks == {0.03, 0.4}
