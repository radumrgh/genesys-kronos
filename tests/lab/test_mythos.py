"""Mythos: knowledge stored in the fixed points of the village's own forgetting."""

import pytest
import torch

from kronos_lab.experiments.mythos import arms
from kronos_lab.experiments.mythos import mechanism as mech
from kronos_lab.experiments.mythos import village as village_module
from kronos_lab.experiments.mythos.village import Rules, Village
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
    assert torch.equal(mech.expectation(mind, runs=3), mech.expectation(mind, runs=3))
    books = [mech.dream(mind, 16, generator(1), scenes=256) for _ in range(2)]
    assert torch.equal(*books)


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


# Every arm sees the same luck, and every ablation removes what it names. -----------------

TINY = Rules(agents=8, species=10, nights=12, generation=4)


def smoke_codec(**changes):
    return arms.codec_for(arms.Setup(size=24, **changes), 0, "smoke")


def test_every_arm_gets_the_same_world_offers_and_memory():
    villages = [Village(World(1), [smoke_codec()], TINY, source) for source in ("stories", "nothing", "taboo")]
    for other in villages[1:]:
        for name, value in vars(villages[0].script).items():
            assert torch.equal(value, vars(other.script)[name]), name
    assert smoke_codec().channel is smoke_codec(book="random").channel
    assert torch.equal(smoke_codec().expected, smoke_codec(book="lived").expected)
    assert torch.equal(smoke_codec().patterns, smoke_codec(book="random").patterns)


@pytest.mark.parametrize("book", ["alien", "lived", "random", "random_stable"])
def test_replacing_the_dream_changes_the_book_and_nothing_else(book):
    own, other = smoke_codec(), smoke_codec(book=book)
    assert not torch.equal(own.book, other.book)
    assert torch.equal(own.expected, other.expected) and own.channel is other.channel


def test_without_expectation_the_effects_themselves_are_coded():
    codec = smoke_codec(expect=False)
    look, values = World(0).sample(5, generator(9))
    assert (codec.assume(look) == 0).all()
    assert smoke_codec().assume(look).any()


def test_nearest_story_listening_never_simulates_a_retelling(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("simulated")

    monkeypatch.setattr(mech, "imagined_likelihood", fail)
    lived = World(0).sample(500, generator(9))
    expected, book = torch.zeros(256, N_SLOT, dtype=torch.long), toy_prototypes()
    mech.build_codec(ToyMind(book), expected, book, lived, generator(1), simulate=False)
    with pytest.raises(AssertionError, match="simulated"):
        mech.build_codec(ToyMind(book), expected, book, lived, generator(1))


def test_translation_keeps_meaning_and_its_ablation_never_translates(monkeypatch):
    """The new mind gives every story another meaning: only a translated canon survives."""
    prototypes = mech.spread_out(toy_prototypes(), 6, generator(1))
    expected = torch.zeros(256, N_SLOT, dtype=torch.long)
    look, _ = World(0).sample(400, generator(9))
    values = torch.zeros(400, N_SLOT, dtype=torch.long)
    values[torch.arange(400), torch.arange(400) % N_SLOT] = 1
    old, new = (
        mech.build_codec(ToyMind(prototypes), expected, book, (look, values), generator(1))
        for book in (prototypes, prototypes.roll(1, 0))
    )
    heard = old.speak(look, values)[:, None].repeat(1, 6, 1)
    told = mech.translate(old, new, look, heard)
    assert torch.equal(new.hear(look, new.retell(look, told, generator(3))), values)
    assert not (new.hear(look, new.retell(look, heard, generator(3))) == values).all(-1).any()

    calls = []
    monkeypatch.setattr(village_module, "translate", lambda *a: calls.append(1) or mech.translate(*a))
    codecs = [arms.codec_for(arms.Setup(size=24), 0, "smoke", g) for g in range(3)]
    Village(World(0), codecs, TINY, translated=False).run()
    assert not calls
    Village(World(0), codecs, TINY).run()
    assert calls


def test_a_known_trap_is_avoided_only_by_those_who_can_read_its_tale():
    """One deadly exception, known to all: exact tellers live, tellers of nothing walk in."""
    world, codec = World(1), smoke_codec(telling="exact")
    for source, expected_deaths in (("stories", 0), ("taboo", 0), ("nothing", TINY.agents)):
        village = Village(world, [codec], TINY, source)
        look = village.script.look[:1]
        expected = codec.assume(look)[0]
        part = int(expected.argmax())
        village.script.values[0] = expected
        village.script.values[0, part] = 0
        village.script.offer_species[:], village.script.offer_part[:] = 0, part
        village.energy[:] = 1.0
        if source != "nothing":
            everyone = village.everyone
            village.tell_first_hand(
                everyone, torch.zeros_like(everyone), torch.full_like(everyone, part),
                torch.zeros_like(everyone),
            )
        assert int(village.day(0).sum()) == expected_deaths, source


def test_literal_telling_loses_strange_facts_to_the_memory_and_exact_telling_does_not():
    facts = make_facts(World(0), 50)
    for telling, survives in (("literal", False), ("exact", True)):
        codec = smoke_codec(telling=telling)
        heard = codec.speak(facts.look, facts.values)[:, None]
        for hop in range(5):
            heard = codec.retell(facts.look[:, None], heard, generator(hop))
        assert torch.equal(codec.hear(facts.look, heard), facts.values) == survives


def test_a_run_is_a_pure_function_of_arm_seed_and_scale():
    first = arms.run("mythos", 0, "smoke")
    arms.codec_for.cache_clear()
    arms.run("literal", 0, "smoke")
    assert arms.run("mythos", 0, "smoke") == first
