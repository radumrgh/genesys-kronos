"""The reviewer's controls for mythos do what their names say, in cases with known answers."""

import torch

from kronos_lab.experiments.mythos import arms
from kronos_lab.experiments.mythos import review
from kronos_lab.experiments.mythos.controls import LiteralTelling
from kronos_lab.experiments.mythos.world import (
    ALL_LOOKS,
    N_LOOK,
    N_SLOT,
    World,
    encode,
    generator,
    look_index,
    look_of,
    values_of,
)

torch.set_num_threads(1)


class Merging:
    """A memory that keeps every scene except that it turns ``lost`` into ``kept``."""

    def __init__(self, lost, kept):
        self.lost, self.kept = lost, kept

    def hop(self, x, gen):
        hit = (x == self.lost).all(-1)
        return torch.where(hit[..., None], self.kept, x)


class Bending:
    """A memory with a known, repeatable error: a 3 in the first effect is recalled as a 2."""

    def hop(self, x, gen):
        look, values = look_of(x), values_of(x).clone()
        values[..., 0][values[..., 0] == 3] = 2
        return encode(look, values)


def test_family_world_has_16_appearances_and_the_same_share_of_exceptions():
    world = review.FamilyWorld(3)
    look, values = world.sample(20_000, generator(1))
    assert len(look.unique(dim=0)) == 16
    assert torch.equal(look[:, : N_LOOK // 2], look[:, N_LOOK // 2 :])
    assert abs((values != world.rule(look)).float().mean() - world.exception_rate) < 0.01


def test_ordinary_stories_are_exactly_what_everyone_would_assume():
    mind, expected = arms.shared_minds(0, "smoke", arms.BITS)[0], arms.assumed(0, "smoke", arms.BITS, 0)
    book = review.ordinary_book(mind, expected, 40, generator(1))
    assert len(book.unique(dim=0)) == 40
    assert torch.equal(values_of(book), expected[look_index(look_of(book))])


def test_separable_stories_are_never_two_that_the_memory_merges():
    pool = encode(ALL_LOOKS[:8], torch.zeros(8, N_SLOT, dtype=torch.long))
    book = review.separable_book(Merging(pool[0], pool[1]), pool, 7, generator(1), hops=2, repeats=2)
    in_book = [(book == scene).all(-1).any().item() for scene in pool[:2]]
    assert len(book.unique(dim=0)) == 7 and sum(in_book) == 1


def test_a_careful_listener_undoes_a_known_distortion_that_a_vote_cannot():
    look = ALL_LOOKS[:50]
    values = torch.zeros(50, N_SLOT, dtype=torch.long)
    values[::2, 0] = 3
    expected = torch.zeros(256, N_SLOT, dtype=torch.long)
    careful = review.careful_listener(Bending(), expected, (look, values), 8)
    heard = careful.retell(look[:, None], careful.speak(look, values)[:, None], generator(1))
    assert torch.equal(careful.hear(look, heard), values)
    assert not torch.equal(LiteralTelling(Bending(), expected).hear(look, heard), values)


def test_review_codecs_share_the_mind_the_assumptions_and_the_code_table_with_the_mechanism():
    own = arms.codec_for(arms.Setup(size=24), 0, "smoke")
    mind, expected = arms.shared_minds(0, "smoke", arms.BITS)[0], arms.assumed(0, "smoke", arms.BITS, 0)
    for kind in ("ordinary", "separable:ordinary"):
        other = review.review_codec(kind, World(0), mind, expected, 24)
        assert other.channel is own.channel and torch.equal(other.expected, own.expected)
        assert len(other.book) == 24 and not torch.equal(other.book, own.book)
