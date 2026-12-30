"""Mythos: knowledge stored in the fixed points of the village's own forgetting."""

import pytest
import torch

from kronos_lab.experiments.mythos import mechanism as mech
from kronos_lab.experiments.mythos.world import (
    N_LOOK,
    N_SLOT,
    N_VAL,
    WIDTH,
    World,
    encode,
    generator,
    look_of,
    make_facts,
    values_of,
)


torch.set_num_threads(1)  # many small matrices: more threads only fight over the cores


class ToyMind:
    """A memory whose forgetting is known exactly.

    It replaces a random token now and then, then snaps the scene to the nearest of a
    few prototypes. The prototypes are therefore its only fixed points, and a scene that
    is not a prototype is lost at the first retelling.
    """

    def __init__(self, prototypes, slip=0.05):
        self.prototypes, self.slip = prototypes, slip

    def hop(self, x, gen):
        look, values = look_of(x).clone(), values_of(x).clone()
        for part, base in ((look, 2), (values, N_VAL)):
            hit = torch.rand(part.shape, generator=gen) < self.slip
            part[hit] = torch.randint(0, base, part.shape, generator=gen)[hit]
        return self.prototypes[(encode(look, values) @ self.prototypes.T).argmax(-1)]


def toy_prototypes():
    """Ordinary scenes of a world whose rule is: every value equals the first look bit."""
    look = torch.tensor([[(k >> b) & 1 for b in range(N_LOOK)] for k in range(0, 256, 15)])
    return encode(look, look[:, :1].expand(-1, N_SLOT))


def test_same_seed_gives_the_same_world_and_facts():
    first, again, other = make_facts(World(3), 50), make_facts(World(3), 50), make_facts(World(4), 50)
    assert torch.equal(first.look, again.look) and torch.equal(first.values, again.values)
    assert not torch.equal(first.values, other.values)
    broken = (first.values != first.expected_by_rule).float().mean()
    assert 0.05 < broken < 0.2


def test_scene_encoding_round_trips():
    facts = make_facts(World(0), 20)
    scene = encode(facts.look, facts.values)
    assert scene.shape == (20, WIDTH)
    assert torch.equal(look_of(scene), facts.look) and torch.equal(values_of(scene), facts.values)


def test_dreaming_finds_exactly_the_fixed_points_of_a_known_mind():
    prototypes = toy_prototypes()
    book = mech.dream(ToyMind(prototypes), size=200, gen=generator(1), scenes=2048, hops=5)
    assert {tuple(s) for s in book.tolist()} == {tuple(s) for s in prototypes.tolist()}


def test_stories_carry_facts_that_the_same_mind_erases_when_told_literally():
    mind = ToyMind(toy_prototypes())
    look = torch.randint(0, 2, (300, N_LOOK), generator=generator(2))
    expected = torch.zeros(256, N_SLOT, dtype=torch.long)
    values = torch.zeros(300, N_SLOT, dtype=torch.long)
    values[torch.arange(300), torch.arange(300) % N_SLOT] = 1 + torch.arange(300) % 2
    codec = mech.build_codec(
        mind, expected, mech.dream(mind, 200, generator(3), scenes=2048, hops=5),
        lived=(look, values), gen=generator(4),
    )
    told, literal = codec.speak(look, values), encode(look, values)
    for _ in range(50):
        told, literal = mind.hop(told, generator(5)), mind.hop(literal, generator(6))
    assert torch.equal(codec.hear(look, told[:, None]), values)
    assert (values_of(literal)[values > 0] == values[values > 0]).float().mean() < 0.1


def test_shared_weights_give_every_agent_the_same_expectation_and_book():
    mind = mech.train_memory(World(0), steps=20, seed=0)
    assert torch.equal(mech.expectation(mind), mech.expectation(mind))
    assert torch.equal(mech.dream(mind, 16, generator(1)), mech.dream(mind, 16, generator(1)))


def test_training_a_memory_leaves_the_global_random_state_alone():
    torch.manual_seed(5)
    before = torch.random.get_rng_state()
    first = mech.train_memory(World(0), steps=3, seed=1)
    assert torch.equal(before, torch.random.get_rng_state())
    second = mech.train_memory(World(0), steps=3, seed=1)
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))


@pytest.mark.parametrize("copies", [1, 5])
def test_near_identical_witnesses_count_once_when_lineages_are_weighted(copies):
    book = toy_prototypes()
    heard = torch.stack([book[0]] * copies + [book[1]])[None]
    weights = mech.lineage_weights(heard, torch.ones(1, copies + 1, dtype=torch.bool), 0.95)
    assert weights[0, :copies].sum() == pytest.approx(1.0)
    assert weights[0, -1] == pytest.approx(1.0)
