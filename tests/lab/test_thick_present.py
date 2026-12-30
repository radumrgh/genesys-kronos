"""Thick Present: the world is shared, the mechanism works on cases with known answers,
and every ablation removes what it says it removes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kronos_lab.experiments.thick_present import EXPERIMENT, mechanism
from kronos_lab.experiments.thick_present.arms import ARMS, FAMILIES, run
from kronos_lab.experiments.thick_present.controls import Script, ScriptedTeams, reshuffle
from kronos_lab.experiments.thick_present.learned import FlatAutomaton, LearnedTissue, Rule
from kronos_lab.experiments.thick_present.mechanism import Law, Tissue, push
from kronos_lab.experiments.thick_present.place import PlaceMemory
from kronos_lab.experiments.thick_present.selves import Budding, BuddingTissue
from kronos_lab.experiments.thick_present.train import Recipe, train
from kronos_lab.experiments.thick_present.world import Spec, View, Worlds, bench


@pytest.fixture(autouse=True)
def one_thread():
    """Many tiny tensors: more threads only wait for each other."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _episode_trace(spec: Spec, seed: int, prob: torch.Tensor):
    """Everything an arm could see while acting with one fixed policy."""
    world = Worlds(spec, seed)
    seen = [world.pos.clone()]
    for _ in range(spec.ticks):
        view = world.observe(6)
        seen += [view.known, view.unknown, view.witnessed, view.sites]
        world.step(prob.expand(spec.worlds, spec.mass, 5))
        seen.append(world.pos.clone())
    return seen, world.harvest()


@pytest.mark.parametrize("signs", ["all", "near", "none"])
def test_same_seed_gives_every_arm_the_same_world(signs):
    spec = Spec(worlds=3, ticks=12, signs=signs, lifespan=8)
    walk = torch.full((5,), 0.2)
    first, a = _episode_trace(spec, 7, walk)
    torch.manual_seed(999)  # global randomness must not leak into the world
    second, b = _episode_trace(spec, 7, walk)
    other, _ = _episode_trace(spec, 8, walk)
    assert all(torch.equal(x, y) for x, y in zip(first, second, strict=True))
    assert torch.equal(a, b)
    assert not all(torch.equal(x, y) for x, y in zip(first, other, strict=True))


def test_signs_reveal_only_the_next_opening_and_only_to_a_body_beside_it():
    world = bench(
        Spec(worlds=1, ticks=20, signs="near", mass=1, quorum=1),
        sites=[(5, 5), (0, 0)], openings=[(4, 5, 5), (9, 5, 5), (3, 0, 0)], start=[(5, 7)],
    )
    view = world.observe(12)
    assert view.known.sum() == 0
    assert view.unknown[0, :, 5, 5].all() and view.unknown[0, :, 0, 0].all()
    west = torch.eye(5)[2].expand(1, 1, 5)
    world.step(west)  # now at (5, 6), beside the site, at time 1
    view = world.observe(12)
    assert view.known.nonzero().tolist() == [[0, 2, 5, 5]]  # tau = 3, so time 4
    assert not view.unknown[0, :3, 5, 5].any() and view.unknown[0, 3:, 5, 5].all()


def _exact_values(belief: np.ndarray, law: Law) -> np.ndarray:
    """Backward induction in plain Python, written without looking at the tissue."""
    horizon, size, _ = belief.shape
    values = np.zeros((horizon + 1, size, size))
    values[horizon] = belief[horizon - 1]
    moves = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    for tau in range(horizon - 1, -1, -1):
        for y in range(size):
            for x in range(size):
                q = np.array([
                    law.discount * values[tau + 1, (y + dy) % size, (x + dx) % size]
                    - (law.move_cost if (dy or dx) else 0.0)
                    for dy, dx in moves
                ])
                w = np.exp((q - q.max()) / law.temperature)
                values[tau, y, x] = (w / w.sum() * q).sum()
                if tau:
                    values[tau, y, x] += belief[tau - 1, y, x]
    return values


def test_value_that_descends_the_tissue_equals_backward_induction():
    law = Law(horizon=5, sweeps=6, quorum=1, sharpness=200.0, temperature=0.05)
    belief = torch.zeros(1, 5, 7, 7)
    belief[0, 3, 2, 3] = 1.0
    belief[0, 4, 6, 6] = 1.0
    tissue = Tissue(law, worlds=1, strands=1, size=7, seed=0)
    bodies = torch.zeros(1, 1, 7, 7)
    bodies[0, 0, 0, 0] = 1.0
    tissue.think(bodies, belief)
    exact = _exact_values(belief[0].numpy(), law)
    np.testing.assert_allclose(tissue.value[0].numpy(), exact, atol=1e-5)


def test_imagined_mass_is_conserved_and_obeys_the_law_of_the_real_world():
    spec = Spec(worlds=2)
    world = Worlds(spec, 3)
    tissue = Tissue(Law(), worlds=2, strands=2, size=spec.size, seed=0)
    labels = torch.arange(spec.mass).expand(2, -1) % 2
    view = world.observe(12)
    for _ in range(3):
        tissue.think(world.bodies(labels, 2), view.known)
    assert torch.allclose(tissue.mass.sum((2, 3)), torch.full((4, 13), 6.0), atol=1e-4)
    # the world moves sampled units; its expectation is the tissue's own law
    prob = tissue.flow_at(world.pos, labels)
    expected = push(tissue.mass[:, :1], tissue.flow[:, :, :1])[:, 0]
    direct = torch.zeros(4, spec.size, spec.size)
    shifts = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    for e in range(2):
        for n in range(spec.mass):
            y, x = divmod(int(world.pos[e, n]), spec.size)
            for d, (dy, dx) in enumerate(shifts):
                direct[e * 2 + int(labels[e, n]), (y + dy) % 12, (x + dx) % 12] += prob[e, n, d]
    assert torch.allclose(expected, direct, atol=1e-5)


def _two_strands_two_sites(contact: str, worlds: int = 16) -> float:
    """Strand A can only reach the west site. Strand B is nearer the west site but can
    also reach the east one. Both sites open together, so the one right answer is A west,
    B east (harvest 1.0). Without knowing where A will be, B goes west too (0.5).
    """
    spec = Spec(worlds=worlds, ticks=4, mass=10, quorum=5)
    world = bench(spec, sites=[(6, 3), (6, 8)], openings=[(4, 6, 3), (4, 6, 8)],
                  start=[(6, 1), (6, 5)] * 5)
    labels = torch.arange(10).expand(worlds, -1) % 2
    law = Law(horizon=6, sweeps=30, sharpness=2.0, temperature=0.01)
    tissue = Tissue(law, worlds, 2, spec.size, seed=1, contact=contact)
    for _ in range(spec.ticks):
        tissue.think(world.bodies(labels, 2), world.observe(law.horizon).known)
        world.step(tissue.flow_at(world.pos, labels))
        tissue.descend()
    return world.harvest().mean().item()


def test_strands_divide_two_openings_only_when_their_futures_touch():
    assert _two_strands_two_sites("future") > 0.95
    assert _two_strands_two_sites("frozen") == 0.5
    assert _two_strands_two_sites("none") == 0.5


# --- every control removes exactly the part it names ---------------------------------


def _believed_others(contact: str, imagined: torch.Tensor, present: torch.Tensor):
    tissue = Tissue(Law(horizon=3), worlds=2, strands=2, size=4, seed=0, contact=contact)
    return tissue.others(imagined, present)


def test_contact_controls_cut_the_imagined_future_of_the_others():
    rng = torch.Generator().manual_seed(0)
    imagined = torch.rand(2, 2, 3, 4, 4, generator=rng)
    present = torch.rand(2, 2, 4, 4, generator=rng)
    swapped = imagined.flip(1)
    assert torch.allclose(_believed_others("future", imagined, present), swapped)
    frozen = _believed_others("frozen", imagined, present)
    assert torch.allclose(frozen, present.flip(1)[:, :, None].expand(-1, -1, 3, -1, -1))
    assert torch.equal(frozen, _believed_others("frozen", imagined * 5, present))
    assert torch.allclose(_believed_others("otherworld", imagined, present), swapped.flip(0))
    assert not _believed_others("none", imagined, present).any()


def test_a_plan_that_never_descends_stays_where_it_was():
    for descends in (True, False):
        tissue = Tissue(Law(horizon=4), 1, 1, 5, seed=0, descends=descends)
        tissue.mass = torch.rand(1, 5, 5, 5)
        before = tissue.flow.clone()
        tissue.descend()
        assert torch.equal(tissue.flow, before) != descends
        if descends:
            assert torch.equal(tissue.flow[:, :, :-1], before[:, :, 1:])


def test_reshuffling_keeps_strand_sizes_but_not_membership():
    labels = torch.arange(12).expand(4, -1) % 2
    mixed = reshuffle(labels, torch.Generator().manual_seed(0))
    assert torch.equal(mixed.sum(1), labels.sum(1))
    assert not torch.equal(mixed, labels)


def _twin_world(mass: int, worlds: int = 4) -> Worlds:
    """Two far apart sites that always open together."""
    times = (9, 20, 31, 42)
    sites = [(2, 2), (8, 8)]
    return bench(Spec(worlds=worlds, ticks=44, mass=mass), sites=sites,
                 openings=[(t, *s) for t in times for s in sites], start=[(5, 5)] * mass)


@pytest.mark.parametrize("mass, selves", [(10, 2), (5, 1)])
def test_one_self_buds_only_when_half_of_it_could_live_alone(mass, selves):
    world = _twin_world(mass)
    labels = torch.zeros(4, mass, dtype=torch.long)
    law = Law(horizon=12, sweeps=6, sharpness=4.0, temperature=0.01)
    tissue = BuddingTissue(law, 4, 3, 12, seed=0, labels=labels, rule=Budding())
    for _ in range(20):
        tissue.imagine(world.bodies(tissue.labels, 3), world.observe(12).known)
        tissue.revise(world.pos)
        world.step(tissue.flow_at(world.pos, tissue.labels))
        tissue.descend()
    assert ((tissue.counts() > 0).sum(1) == selves).all()


def test_two_scripted_teams_harvest_what_one_cannot():
    for teams, expected in ((2, 1.0), (1, 0.5)):
        world = _twin_world(10)
        script = ScriptedTeams(Script(teams=teams), world.pos, 12, 5)
        for _ in range(44):
            world.step(script.act(world.pos, world.observe(12)))
        assert world.harvest().mean().item() == expected


def test_a_place_learns_its_rhythm_keeps_it_alone_and_loses_it_when_wiped():
    period, size = 15, 3
    memory = PlaceMemory(worlds=1, size=size, horizon=12)
    site = torch.zeros(1, size, size)
    site[0, 1, 1] = 1

    def pass_time(start: int, stop: int, watched: bool) -> None:
        for t in range(start, stop):
            now = site * float(t % period == 0)
            memory.live(View(site[:, None], site[:, None], site, site * watched, now * watched))

    pass_time(1, 2 * period + 1, watched=True)
    assert memory.memory[0, :, 1, 1].argmax().item() + 1 == period
    pass_time(2 * period + 1, 6 * period + 7, watched=False)  # nobody comes for four periods
    assert memory.dream[0, :, 1, 1].argmax().item() + 1 == period - 6
    assert memory.dream[0, :, 1, 1].max() > 0.5
    memory.forget()
    pass_time(6 * period + 7, 7 * period + 7, watched=False)
    assert memory.dream.max() == 0 and memory.beyond().max() == 0
    assert memory.trace.max() > 0  # the wipe took the memory, not the running activity
    memory.amnesia()
    assert not any(field.any() for field in (memory.memory, memory.trace, memory.dream))


# --- the learned part ----------------------------------------------------------------


def test_untrained_learned_tissue_is_exactly_the_hand_rule():
    spec = Spec(worlds=2, ticks=6, signs="near")
    law = Law(prior=0.08)
    worlds = [Worlds(spec, 4), Worlds(spec, 4)]
    labels = torch.arange(12).expand(2, -1) % 2
    hand = Tissue(law, 2, 2, 12, seed=0)
    learned = LearnedTissue(law, 2, 2, 12, seed=0, rule=Rule())
    for _ in range(spec.ticks):
        views = [world.observe(12) for world in worlds]
        hand.think(worlds[0].bodies(labels, 2), views[0].known + 0.08 * views[0].unknown)
        learned.attend(worlds[1].bodies(labels, 2), views[1])
        for world, mind in zip(worlds, (hand, learned), strict=True):
            world.step(mind.flow_at(world.pos, labels))
            mind.descend()
    assert torch.equal(worlds[0].pos, worlds[1].pos)
    assert torch.equal(hand.flow, learned.flow)


def test_flat_automaton_uses_no_law_and_no_descent(monkeypatch):
    def forbidden(*args):
        raise AssertionError("the flat control must not use the tissue's law")

    monkeypatch.setattr(mechanism, "push", forbidden)
    monkeypatch.setattr(mechanism, "pull", forbidden)
    world = Worlds(Spec(worlds=2, signs="near"), 0)
    labels = torch.arange(12).expand(2, -1) % 2
    rule = Rule(zero=False)
    flat = FlatAutomaton(Law(), 2, 2, 12, rule)
    flat.attend(world.bodies(labels, 2), world.observe(12))
    before = flat.logits.clone()
    flat.descend()
    assert torch.equal(flat.logits, before) and before.abs().max() > 0
    count = sum(p.numel() for p in rule.parameters())
    assert count == sum(p.numel() for p in Rule().parameters()) and 5000 < count < 20000


@pytest.mark.parametrize("kind, helper", [("tissue", 1.0), ("flat", 1.0)])
def test_training_changes_the_rule_and_its_loss_falls(kind, helper):
    spec = Spec(worlds=2, size=6, sites=2, mass=4, quorum=2, ticks=6, signs="all")
    losses = []
    recipe = Recipe(ticks=48 if kind == "flat" else 18, worlds=2, window=6, lesson=2, step=1e-2, helper=helper, taught=1.0)
    rule = train(kind, Law(horizon=4, sweeps=3, quorum=2), spec, recipe, 0,
                 log=lambda done, harvest, loss: losses.append(loss))
    start = Rule(zero=kind == "tissue", seed=0)
    assert not torch.equal(rule.write, start.write)
    assert all(np.isfinite(losses))
    if kind == "flat":  # a fixed lesson, so the loss itself must fall
        assert np.mean(losses[-2:]) < np.mean(losses[:2])


# --- the experiment ------------------------------------------------------------------


def test_every_arm_runs_and_every_claim_finds_its_metric():
    results = {arm: run(arm, 3, "smoke") for arm in ARMS}
    for metrics in results.values():
        assert metrics and all(np.isfinite(v) for v in metrics.values())
    for claim in EXPERIMENT.claims:
        for arm in filter(None, (claim.contender, claim.opponent)):
            assert claim.metric in results[arm]
    assert run("full", 3, "smoke") == results["full"]  # a pure function of its arguments


def test_arms_of_one_family_face_the_same_openings():
    for arms in (("full", "frozen_others", "one_self", "script_known"),
                 ("learned", "flat", "hand", "script_hidden"), ("place", "place_wiped")):
        specs = {FAMILIES[arm][1] for arm in arms}
        assert len(specs) == 1
