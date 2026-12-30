"""Independent review: controls the author did not build, and a world he did not try.

Nothing here enters ``ARMS`` or the frozen claims. The numbers are in docs/lab/mythos.md.

- ``ordinary_book``: no dreaming and no looking around. Story k is "a thing that looks like
  this and is exactly as everyone would assume". It needs only the shared expectation.
- ``separable_book``: plain channel coding. Simulate the memory on candidate stories and
  greedily keep those that a listener confuses least after twelve retellings.
- ``CarefulListener``: literal gossip whose listener simulates its own retelling, as the
  listener of the mechanism does. The original literal arm only counts votes.
- ``FamilyWorld``: only 16 kinds of appearance exist, so ordinary life has few stories.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field, replace

import torch

from . import arms
from .controls import LiteralTelling, random_book
from .mechanism import _POWERS, PATTERNS, _pattern, build_codec, dream, most_stable, spread_out
from .village import Rules, Village
from .world import (
    ALL_LOOKS,
    LOOK_WIDTH,
    N_LOOK,
    N_VAL,
    WIDTH,
    World,
    encode,
    generator,
    look_index,
)


class FamilyWorld(World):
    """Things come in 16 families: the last four appearance tokens repeat the first four."""

    def sample(self, n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        look, values = super().sample(n, gen)
        shift = (values - self.rule(look)) % N_VAL
        look = look.clone()
        look[:, N_LOOK // 2 :] = look[:, : N_LOOK // 2]
        return look, (self.rule(look) + shift) % N_VAL


def ordinary_scenes(expected: torch.Tensor) -> torch.Tensor:
    return encode(ALL_LOOKS, expected)


def ordinary_book(mind, expected: torch.Tensor, size: int, gen: torch.Generator) -> torch.Tensor:
    return spread_out(most_stable(mind, ordinary_scenes(expected), size, gen), size, gen)


@torch.no_grad()
def separable_book(
    mind, pool: torch.Tensor, size: int, gen: torch.Generator, hops: int = 12, repeats: int = 64
) -> torch.Tensor:
    """Greedy code design against the simulated channel, whatever the stories look like."""
    pool = torch.unique(pool, dim=0)
    x = pool.repeat_interleave(repeats, 0)
    for _ in range(hops):
        x = mind.hop(x, gen)
    after = x.view(len(pool), repeats, WIDTH).mean(1)
    log = (after * 0.98 + 0.005).log()
    cross = after @ log.T  # row i heard, column j guessed
    margin = cross.diagonal()[:, None] - cross
    margin = torch.minimum(margin, margin.T)
    chosen = [int(cross.diagonal().argmax())]
    nearest = margin[chosen[0]].clone()
    while len(chosen) < min(size, len(pool)):
        nearest[chosen] = -torch.inf
        chosen.append(int(nearest.argmax()))
        nearest = torch.minimum(nearest, margin[chosen[-1]])
    return pool[chosen]


def candidate_pool(
    kind: str, world: World, mind, expected: torch.Tensor, gen: torch.Generator, keep: int = 1500
) -> torch.Tensor:
    if kind == "ordinary":
        return ordinary_scenes(expected)
    if kind == "dream":
        return dream(mind, keep, gen)
    if kind == "random":
        return random_book(mind, keep, gen, stable=True)
    scenes = torch.unique(encode(*world.sample(4096, gen)), dim=0)
    return scenes[torch.randperm(len(scenes), generator=gen)[:keep]]


@dataclass(frozen=True)
class CarefulListener(LiteralTelling):
    """Say what happened, and listen knowing how one's own memory distorts such reports."""

    patterns: torch.Tensor = None
    prior: torch.Tensor = None
    hops: tuple[int, ...] = (1, 3, 6, 12)
    repeats: int = 32
    tables: dict = field(default_factory=dict, compare=False)

    @torch.no_grad()
    def table(self, index: int) -> torch.Tensor:
        """Log-likelihood of each token for each candidate truth about one appearance."""
        if index not in self.tables:
            gen = generator(7, 50, index)
            surprise = (self.patterns[:, None] // _POWERS) % N_VAL
            look = ALL_LOOKS[index].expand(len(surprise), -1)
            values = (self.expected[index] + surprise) % N_VAL
            x = encode(look, values).repeat_interleave(self.repeats, 0)
            looks = look.repeat_interleave(self.repeats, 0)
            seen = torch.zeros(len(surprise), WIDTH)
            for hop in range(1, max(self.hops) + 1):
                x = self.retell(looks, x, gen)
                if hop in self.hops:
                    seen += x.view(len(surprise), self.repeats, WIDTH).mean(1)
            log = (seen / len(self.hops) * 0.98 + 0.005).log()
            log[:, :LOOK_WIDTH] = 0.0
            self.tables[index] = log
        return self.tables[index]

    def hear(
        self, look: torch.Tensor, heard: torch.Tensor, present: torch.Tensor | None = None
    ) -> torch.Tensor:
        if present is None:
            present = torch.ones(heard.shape[:-1], dtype=torch.bool)
        evidence = (heard * present[..., None]).sum(-2)
        best = torch.empty(len(look), dtype=torch.long)
        kinds = look_index(look)
        for index in kinds.unique().tolist():
            rows = kinds == index
            best[rows] = (self.prior + evidence[rows] @ self.table(index).T).argmax(-1)
        surprise = (self.patterns[best][:, None] // _POWERS) % N_VAL
        return (self.assume(look) + surprise) % N_VAL


def careful_listener(mind, expected, lived, size: int, hops=(1, 3, 6, 12)) -> CarefulListener:
    look, values = lived
    counts = torch.bincount(_pattern(values, expected[look_index(look)]), minlength=PATTERNS)
    patterns = counts.argsort(descending=True, stable=True)[:size]
    patterns = patterns[counts[patterns] > 0]
    seen = counts[patterns].float()
    return CarefulListener(mind, expected, None, patterns, (seen / seen.sum()).log(), hops)


def review_codec(kind: str, world: World, mind, expected, size: int, generation: int = 0, hops=None):
    """``ordinary``, ``careful``, or ``separable:POOL``, for the same mind and experience."""
    gen, lived = generator(world.seed, 60, generation), world.sample(20_000, generator(world.seed, 31))
    if kind == "careful":
        return careful_listener(mind, expected, lived, size, hops or (1, 3, 6, 12))
    if kind == "ordinary":
        book = ordinary_book(mind, expected, size, gen)
    else:
        pool = candidate_pool(kind.split(":")[1], world, mind, expected, gen)
        book = separable_book(mind, pool, size, gen)
    return build_codec(mind, expected, book, lived, generator(world.seed, 33, generation))


# (arm or review codec, book size when telling, book size in the village), tuned below 1000
MAIN_WORLD = {
    "mythos": (200, 200),
    "ordinary": (256, 200),
    "separable:random": (450, 96),
    "separable:lived": (450, None),
    "separable:dream": (450, None),
    "random_code": (450, 32),
    "lived_book": (300, 200),
    "careful": (64, 64),
}
FAMILY_WORLD = {
    "mythos": (150, 64),
    "ordinary": (150, 32),
    "separable:random": (200, None),
    "separable:lived": (200, None),
    "separable:dream": (200, None),
    "random_code": (150, 32),
    "lived_book": (150, 64),
    "careful": (64, None),
}


def codec_of(kind: str, seed: int, size: int, generation: int = 0, hops=None):
    if kind in arms.ARMS:
        setup = replace(arms.static_part(arms.ARMS[kind]), size=size)
        return arms.codec_for(setup, seed, "full", generation)
    mind = arms.shared_minds(seed, "full", arms.BITS)[generation]
    expected = arms.assumed(seed, "full", arms.BITS, generation)
    return review_codec(kind, arms.World(seed), mind, expected, size, generation, hops)


def village_of(codecs, seed: int, **options) -> float:
    return math.log(Village(arms.World(seed), codecs, Rules(), **options).run()["life"])


def main(world: str, seeds: list[int]) -> None:
    """python -m kronos_lab.experiments.mythos.review main|family SEED..."""
    torch.set_num_threads(1)
    if world == "family":
        arms.World = FamilyWorld  # this process only: every arm lives in the other world
    for seed in seeds:
        for kind, (told, lived) in (FAMILY_WORLD if world == "family" else MAIN_WORLD).items():
            scores = arms.telling(codec_of(kind, seed, told), seed, "full")
            row = [f"{k}={scores[k]:.3f}" for k in ("exceptions_h12_k6", "exceptions_h12_k1")]
            if lived:
                hops = (1,) if kind == "careful" else None  # the better of two in tuning
                codecs = [codec_of(kind, seed, lived, g, hops) for g in range(arms.GENERATIONS)]
                row.append(f"log_life={village_of(codecs, seed, refresh=1):.3f}")
            print(world, seed, f"{kind:<17}", *row, flush=True)
        literal = [arms.codec_for(arms.static_part(arms.ARMS["taboo"]), seed, "full", g) for g in range(4)]
        for dread in (0, 2):
            life = village_of(literal, seed, source="taboo", dread=dread)
            print(world, seed, f"taboo, dread {dread}   log_life={life:.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(seed) for seed in sys.argv[2:]])
