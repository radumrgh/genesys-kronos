"""The mechanism: one shared, lossy memory that is also the village's code book.

``Memory`` is both the store and the channel: every night of recall and every retelling
is one pass through it. Its errors are pulled toward ordinary scenes, so a strange fact
told literally is normalised away. Here a strange fact is told as a different, ordinary
story, one of the memory's own stable points, which the memory keeps restoring.

Everything below is a function of the shared weights and fixed seeds. That is why a
speaker and a listener who never negotiated a convention hold the same book.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .world import (
    ALL_LOOKS,
    LOOK_WIDTH,
    N_LOOK,
    N_SLOT,
    N_VAL,
    TOKENS,
    WIDTH,
    World,
    encode,
    generator,
    look_index,
)

TRACE_NOISE = 0.35  # noise on the stored trace, one draw per night or retelling
SHARPNESS = 2.0  # inverse temperature of recall
BATCH = 256
POOL = 60_000  # scenes the villagers saw, pooled for one training
SHARED_SEED = 7  # the same constant in every head
IMAGINED_HOPS = (1, 3, 6, 12)  # how far a listener simulates its own retelling
PATTERNS = N_VAL**N_SLOT

_POWERS = N_VAL ** torch.arange(N_SLOT)


def _net(inp: int, hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inp, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, out)
    )


class Memory(nn.Module):
    """A scene squeezed through ``bits`` bounded, noisy numbers. Capacity = ``bits``."""

    def __init__(self, bits: int = 10, hidden: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(_net(WIDTH, hidden, bits), nn.Tanh())
        self.decoder = _net(bits, hidden, WIDTH)

    def forward(self, x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        trace = self.encoder(x)
        return self.decoder(trace + TRACE_NOISE * torch.randn(trace.shape, generator=gen))

    @torch.no_grad()
    def hop(self, x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """One night of memory, or one retelling: a sampled scene, not a blurred one."""
        return sample_scene(self(x, gen) * SHARPNESS, gen)


def sample_scene(logits: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    draws = torch.rand((*logits.shape[:-1], TOKENS), generator=gen)
    look = logits[..., :LOOK_WIDTH].unflatten(-1, (N_LOOK, 2))
    look = (draws[..., :N_LOOK] < (look[..., 1] - look[..., 0]).sigmoid()).long()
    share = logits[..., LOOK_WIDTH:].unflatten(-1, (N_SLOT, N_VAL)).softmax(-1).cumsum(-1)
    values = (draws[..., N_LOOK:, None] > share[..., :-1]).sum(-1)
    return encode(look, values)


def reconstruction_loss(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    look = logits[:, :LOOK_WIDTH].unflatten(-1, (N_LOOK, 2)).log_softmax(-1).flatten(-2)
    values = logits[:, LOOK_WIDTH:].unflatten(-1, (N_SLOT, N_VAL)).log_softmax(-1).flatten(-2)
    return -(torch.cat([look, values], -1) * x).sum(-1).mean()


def train_memory(
    world: World | None,
    steps: int,
    seed: int,
    bits: int = 10,
    start: Memory | None = None,
    rehearse: torch.Tensor | None = None,
    rehearse_share: float = 0.25,
    lr: float = 3e-3,
) -> Memory:
    """Fit a memory to pooled first-hand scenes, with no labels and no reward.

    ``world=None`` means structureless scenes. ``start`` continues from an older mind.
    ``rehearse`` mixes a fixed set of stories into the experience.
    """
    gen = generator(seed, 20)
    if world is None:
        look = torch.randint(0, 2, (POOL, N_LOOK), generator=gen)
        pool = encode(look, torch.randint(0, N_VAL, (POOL, N_SLOT), generator=gen))
    else:
        pool = encode(*world.sample(POOL, gen))
    if rehearse is not None:
        n = int(POOL * rehearse_share)
        pool[:n] = rehearse[torch.randint(0, len(rehearse), (n,), generator=gen)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        mind = Memory(bits)
    if start is not None:
        mind.load_state_dict(start.state_dict())
    optimiser = torch.optim.Adam(mind.parameters(), lr, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, max(steps, 1))
    for _ in range(steps):
        x = pool[torch.randint(0, POOL, (BATCH,), generator=gen)]
        loss = reconstruction_loss(mind(x, gen), x)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    return mind.requires_grad_(False)


# EXPECT ---------------------------------------------------------------------------------


def expectation(mind, runs: int = 15, hops: int = 15) -> torch.Tensor:
    """What this mind assumes about each of the 256 possible appearances.

    The appearance is held fixed while the effects drift through the memory; the most
    frequent end state wins. A fixed seed makes it one function of the weights, so a
    speaker and a listener with the same weights cannot disagree about it.
    """
    gen = generator(SHARED_SEED, 1)
    look = ALL_LOOKS.repeat(runs, 1)
    x = encode(look, torch.randint(0, N_VAL, (len(look), N_SLOT), generator=gen))
    fixed = x[:, :LOOK_WIDTH].clone()
    for _ in range(hops):
        x = mind.hop(x, gen)
        x[:, :LOOK_WIDTH] = fixed
    counts = x[:, LOOK_WIDTH:].view(runs, len(ALL_LOOKS), N_SLOT, N_VAL).sum(0)
    return counts.argmax(-1)


# DREAM ----------------------------------------------------------------------------------


def spread_out(scenes: torch.Tensor, size: int, gen: torch.Generator) -> torch.Tensor:
    """Greedily pick scenes that differ from each other in as many tokens as possible."""
    scenes = torch.unique(scenes, dim=0)
    scenes = scenes[torch.randperm(len(scenes), generator=gen)]
    chosen = [0]
    distance = TOKENS - scenes @ scenes[0]
    while len(chosen) < min(size, len(scenes)):
        chosen.append(int(distance.argmax()))
        distance = torch.minimum(distance, TOKENS - scenes @ scenes[chosen[-1]])
    return scenes[chosen]


def most_stable(
    mind, scenes: torch.Tensor, size: int, gen: torch.Generator, trials: int = 12
) -> torch.Tensor:
    """Keep the scenes that this mind's own retelling changes least."""
    scenes = torch.unique(scenes, dim=0)
    kept = sum((mind.hop(scenes, gen) * scenes).sum(-1) for _ in range(trials))
    return scenes[kept.argsort(descending=True, stable=True)[: max(3 * size, len(scenes) // 3)]]


def dream(
    mind, size: int, gen: torch.Generator, scenes: int = 4096, hops: int = 25
) -> torch.Tensor:
    """The story book: random scenes left to drift until only stable points remain."""
    look = torch.randint(0, 2, (scenes, N_LOOK), generator=gen)
    x = encode(look, torch.randint(0, N_VAL, (scenes, N_SLOT), generator=gen))
    for _ in range(hops):
        x = mind.hop(x, gen)
    return spread_out(most_stable(mind, x, size, gen), size, gen)


# SPEAK AND LISTEN -----------------------------------------------------------------------


def imagined_likelihood(
    mind, book: torch.Tensor, gen: torch.Generator, repeats: int = 64
) -> torch.Tensor:
    """How each story of the book looks after some of one's own retellings (log, per token)."""
    x = book.repeat_interleave(repeats, 0)
    seen = torch.zeros_like(book)
    for hop in range(1, max(IMAGINED_HOPS) + 1):
        x = mind.hop(x, gen)
        if hop in IMAGINED_HOPS:
            seen += x.view(len(book), repeats, WIDTH).mean(1)
    return (seen / len(IMAGINED_HOPS) * 0.98 + 0.005).log()


def lineage_weights(heard: torch.Tensor, present: torch.Tensor, alike: float) -> torch.Tensor:
    """1 / (number of near-identical witnesses), so copies of one source count once."""
    same = (heard @ heard.transpose(-1, -2)) / TOKENS >= alike
    same = same & present[..., None] & present[..., None, :]
    return present / same.sum(-1).clamp(min=1)


@dataclass(frozen=True)
class Codec:
    """Surprises against a shared expectation, spelled as stories from a shared book."""

    channel: object  # the memory every story passes through
    expected: torch.Tensor  # 256 x 6: what the shared mind assumes about each appearance
    book: torch.Tensor
    patterns: torch.Tensor  # pattern k is told as book[k], most frequent first
    prior: torch.Tensor
    likelihood: torch.Tensor
    story_of: torch.Tensor  # pattern -> k; patterns without a story fall back to story 0
    alike: float | None = None  # similarity above which witnesses count as copies

    def assume(self, look: torch.Tensor) -> torch.Tensor:
        return self.expected[look_index(look)]

    def speak(self, look: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        return self.book[self.story_of[_pattern(values, self.assume(look))]]

    def retell(self, look: torch.Tensor, stories: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        return self.channel.hop(stories, gen)

    def hear(
        self, look: torch.Tensor, heard: torch.Tensor, present: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Most likely surprise given all witnesses (things x witnesses x 40)."""
        if present is None:
            present = torch.ones(heard.shape[:-1], dtype=torch.bool)
        weights = present.float()
        if self.alike is not None:
            weights = lineage_weights(heard, present, self.alike)
        evidence = (heard * weights[..., None]).sum(-2)
        best = (self.prior + evidence @ self.likelihood.T).argmax(-1)
        surprise = (self.patterns[best][:, None] // _POWERS) % N_VAL
        return (self.assume(look) + surprise) % N_VAL


def _pattern(values: torch.Tensor, assumed: torch.Tensor) -> torch.Tensor:
    return (((values - assumed) % N_VAL) * _POWERS).sum(-1)


def build_codec(
    channel,
    expected: torch.Tensor,
    book: torch.Tensor,
    lived: tuple[torch.Tensor, torch.Tensor],
    gen: torch.Generator,
    alike: float | None = None,
    simulate: bool = True,
    repeats: int = 64,
) -> Codec:
    """Give the most frequent surprises of lived experience the stories of the book.

    ``simulate=False`` removes the listener's model of its own retelling: it then picks
    the story of the book with the most tokens in common with what it heard.
    """
    look, values = lived
    counts = torch.bincount(_pattern(values, expected[look_index(look)]), minlength=PATTERNS)
    patterns = counts.argsort(descending=True, stable=True)[: len(book)]
    patterns = patterns[counts[patterns] > 0]
    book = book[: len(patterns)]
    seen = counts[patterns].float()
    story_of = torch.zeros(PATTERNS, dtype=torch.long)
    story_of[patterns] = torch.arange(len(patterns))
    return Codec(
        channel=channel,
        expected=expected,
        book=book,
        patterns=patterns,
        prior=(seen / seen.sum()).log() if simulate else torch.zeros(len(patterns)),
        likelihood=imagined_likelihood(channel, book, gen, repeats) if simulate else book,
        story_of=story_of,
        alike=alike,
    )


def translate(
    old: Codec, new: Codec, look: torch.Tensor, heard: torch.Tensor, present: torch.Tensor | None = None
) -> torch.Tensor:
    """Re-encode a living canon when the shared mind changes, since meanings live in weights.

    The listener reads its witnesses with the old book and tells what it understood with
    the new one, once per witness slot.
    """
    told = new.speak(look, old.hear(look, heard, present))
    return told[:, None].expand(-1, heard.shape[1], -1).clone()


def accuracy_of(
    values: torch.Tensor, facts_values: torch.Tensor, by_rule: torch.Tensor
) -> tuple[float, float]:
    """Share of rule-breaking effects recovered, and share of all effects recovered."""
    right = values == facts_values
    return right[facts_values != by_rule].float().mean().item(), right.float().mean().item()

