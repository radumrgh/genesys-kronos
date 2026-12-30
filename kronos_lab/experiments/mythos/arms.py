"""The arms: who carries facts how, and the three measurements each arm goes through.

1. Telling: 6 (or 1) independent lines of descent, up to 50 retellings, then one listener.
2. Canon: the shared memory keeps learning, so its book and its assumptions change while
   the stories are alive. How much of the canon is lost per generation?
3. Village: a closed society that starts knowing nothing. How long do people live?
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import torch

from .controls import ExactTelling, LiteralTelling, lived_book, random_book
from .mechanism import (
    Codec,
    Memory,
    accuracy_of,
    build_codec,
    dream,
    expectation,
    train_memory,
    translate,
)
from .village import SICKENING, Rules, Village
from .world import World, generator, make_facts

GENERATIONS = 4  # updates of the shared memory while stories are alive
HOPS_PER_GENERATION = 12
LINEAGES = 6
BITS = 10  # total capacity of the shared memory


@dataclass(frozen=True)
class Scale:
    train_steps: int
    update_steps: int
    facts: int
    marks: tuple[int, ...]
    lived: int
    candidates: int  # scenes a book is chosen from, the same for every kind of book
    drifts: int  # end states that vote on what the mind assumes
    repeats: int  # simulated retellings per story
    rules: Rules


SCALES = {
    "full": Scale(3000, 600, 1000, (1, 3, 6, 12, 25, 50), 20_000, 4096, 15, 64, Rules()),
    "smoke": Scale(
        40, 10, 100, (1, 12), 2_000, 512, 3, 8, Rules(agents=8, species=12, nights=12, generation=4)
    ),
}


@dataclass(frozen=True)
class Setup:
    """One arm. Fields other than the defaults are what the arm changes."""

    telling: str = "stories"  # stories, literal or exact
    book: str = "dream"  # dream, alien, lived, random or random_stable
    size: int = 96
    life_bits: int = BITS  # capacity of the memory used for ordinary life
    store_bits: int = 0  # capacity of a separate memory for tradition; 0 = one memory for all
    store_training: str = "canon"  # what the separate memory learns: its own book, or noise
    rehearse: float = 0.0  # share of the shared memory's training spent on the book
    expect: bool = True  # False: code the effects themselves, not the surprise
    simulate: bool = True  # False: listen by nearest story
    alike: float | None = None
    # village
    source: str | None = None  # None: the arm does not enter the village
    refresh: int = 0
    translated: bool = True
    dread: int = SICKENING


@lru_cache(maxsize=None)
def shared_minds(seed: int, scale: str, bits: int = BITS) -> tuple[Memory, ...]:
    """The village's memory at each generation: it keeps learning from new experience."""
    size, world = SCALES[scale], World(seed)
    minds = [train_memory(world, size.train_steps, seed * 100, bits)]
    if bits == BITS:
        for g in range(1, GENERATIONS + 1):
            minds.append(
                train_memory(world, size.update_steps, seed * 100 + g, bits, start=minds[-1])
            )
    return tuple(minds)


@lru_cache(maxsize=None)
def assumed(seed: int, scale: str, bits: int, generation: int) -> torch.Tensor:
    return expectation(shared_minds(seed, scale, bits)[generation], SCALES[scale].drifts)


@lru_cache(maxsize=None)
def separate_store(
    seed: int, scale: str, bits: int, training: str, book: str, size: int
) -> tuple[Memory, torch.Tensor | None]:
    """A memory for tradition only, trained on nothing but its own random book, or on noise."""
    steps = SCALES[scale].train_steps
    if training == "noise":
        return train_memory(None, steps, seed * 100 + 50, bits), None
    canon = random_book(None, size, generator(seed, 32), stable=False)
    store = train_memory(None, steps, seed * 100 + 50, bits, rehearse=canon, rehearse_share=1.0)
    return store, canon


@lru_cache(maxsize=None)
def rehearsed_mind(seed: int, scale: str, setup: Setup) -> tuple[Memory, torch.Tensor]:
    """The shared memory trained from the start with a share of its nights spent on the book."""
    first = shared_minds(seed, scale)[0]
    book = make_book(setup, seed, scale, first, 0)
    steps = SCALES[scale].train_steps
    mind = train_memory(
        World(seed), steps, seed * 100 + 60, rehearse=book, rehearse_share=setup.rehearse
    )
    return mind, book


def make_book(setup: Setup, seed: int, scale: str, mind: Memory, generation: int) -> torch.Tensor:
    gen, candidates = generator(seed, 30, generation), SCALES[scale].candidates
    if setup.book == "dream":
        return dream(mind, setup.size, gen, candidates)
    if setup.book == "alien":  # what a mind raised in another world finds ordinary
        return dream(shared_minds(seed ^ 1, scale)[generation], setup.size, gen, candidates)
    if setup.book == "lived":
        return lived_book(World(seed), mind, setup.size, gen, candidates)
    return random_book(mind, setup.size, gen, setup.book == "random_stable", candidates)


@lru_cache(maxsize=None)
def codec_for(setup: Setup, seed: int, scale: str, generation: int = 0):
    """Everything an arm needs to speak and listen in one generation."""
    expected = assumed(seed, scale, setup.life_bits, generation)
    mind = shared_minds(seed, scale, setup.life_bits)[generation]
    if setup.telling != "stories":
        return {"literal": LiteralTelling, "exact": ExactTelling}[setup.telling](
            mind, expected, setup.alike
        )
    book = None
    if setup.store_bits:
        mind, book = separate_store(
            seed, scale, setup.store_bits, setup.store_training, setup.book, setup.size
        )
    elif setup.rehearse:
        mind, book = rehearsed_mind(seed, scale, setup)
        expected = expectation(mind, SCALES[scale].drifts)
    if book is None:
        book = make_book(setup, seed, scale, mind, generation)
    if not setup.expect:
        expected = torch.zeros_like(expected)
    lived = World(seed).sample(SCALES[scale].lived, generator(seed, 31))
    return build_codec(
        mind,
        expected,
        book,
        lived,
        generator(seed, 33, generation),
        setup.alike,
        setup.simulate,
        SCALES[scale].repeats,
    )


def told_by_witnesses(codec: Codec, facts) -> torch.Tensor:
    return codec.speak(facts.look, facts.values)[:, None].repeat(1, LINEAGES, 1)


def telling(codec, seed: int, scale: str) -> dict[str, float]:
    """Measurement 1. Facts are the same objects and values for every arm of a seed."""
    size = SCALES[scale]
    facts = make_facts(World(seed), size.facts)
    look = facts.look[:, None].expand(-1, LINEAGES, -1)
    heard, noise, out = told_by_witnesses(codec, facts), generator(seed, 40), {}
    for hop in range(1, max(size.marks) + 1):
        heard = codec.retell(look, heard, noise)
        if hop in size.marks:
            for lines in (1, LINEAGES):
                understood = codec.hear(facts.look, heard[:, :lines])
                scores = accuracy_of(understood, facts.values, facts.expected_by_rule)
                out[f"exceptions_h{hop}_k{lines}"], out[f"accuracy_h{hop}_k{lines}"] = scores
    return out


def canon(setup: Setup, seed: int, scale: str) -> dict[str, float]:
    """Measurement 2. The canon is every exception the first generation still understands."""
    codecs = [codec_for(setup, seed, scale, g) for g in range(GENERATIONS + 1)]
    facts = make_facts(World(seed), SCALES[scale].facts)
    look = facts.look[:, None].expand(-1, LINEAGES, -1)
    strange = facts.values != facts.expected_by_rule
    heard, noise = told_by_witnesses(codecs[0], facts), generator(seed, 41)
    kept = []
    for g, codec in enumerate(codecs):
        for _ in range(HOPS_PER_GENERATION):
            heard = codec.retell(look, heard, noise)
        right = strange & (codec.hear(facts.look, heard) == facts.values)
        if g == 0:
            first = right
        kept.append((right & first).sum().item() / max(first.sum().item(), 1))
        if g < GENERATIONS and setup.translated:
            heard = translate(codec, codecs[g + 1], facts.look, heard)
    return {
        "canon_loss": 1 - kept[-1] ** (1 / GENERATIONS),
        "canon_first_loss": 1 - kept[1],
        "canon_kept": kept[-1],
    }


def village(setup: Setup, seed: int, scale: str) -> dict[str, float]:
    """Measurement 3."""
    rules = SCALES[scale].rules
    generations = math.ceil(rules.nights / rules.generation)
    codecs = [codec_for(setup, seed, scale, g) for g in range(generations)]
    out = Village(
        World(seed), codecs, rules, setup.source, setup.refresh, setup.translated, setup.dread
    ).run()
    return out | {"log_life": math.log(out["life"])}


ARMS: dict[str, Setup] = {
    "mythos": Setup(source="stories"),
    # ablations
    "lived_book": Setup(book="lived"),
    "alien_book": Setup(book="alien"),
    "no_expectation": Setup(expect=False),
    "nearest_story": Setup(simulate=False),
    "no_translation": Setup(source="stories", translated=False),
    # controls
    "random_code": Setup(book="random_stable"),
    "split_memory": Setup(book="random", life_bits=5, store_bits=5),
    "extra_memory": Setup(book="random", store_bits=BITS),
    "literal": Setup(telling="literal", source="stories"),
    "plain": Setup(telling="literal", source="nothing"),
    "taboo": Setup(telling="literal", source="taboo"),
    "exact": Setup(telling="exact", source="stories"),
}
HAS_CANON = ("mythos", "no_translation")


def run_setup(
    setup: Setup, seed: int, scale: str, with_canon: bool, tell: bool = True
) -> dict[str, float]:
    torch.set_num_threads(1)
    out = {}
    if tell and setup.source in (None, "stories"):
        out |= telling(codec_for(static_part(setup), seed, scale), seed, scale)
    if with_canon:
        out |= canon(setup, seed, scale)
    if setup.source:
        out |= village(setup, seed, scale)
    return out


def static_part(setup: Setup) -> Setup:
    """The same arm without its village settings, so that shared codecs are built once."""
    return replace(setup, source=None, refresh=0, translated=True, dread=SICKENING)


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    return run_setup(ARMS[arm], seed, scale, arm in HAS_CANON)

