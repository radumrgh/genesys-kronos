"""Controls: simpler ways to carry the same facts, and the books the mechanism must beat."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .mechanism import lineage_weights, most_stable, spread_out
from .world import (
    LOOK_WIDTH,
    N_LOOK,
    N_SLOT,
    N_VAL,
    World,
    encode,
    look_index,
    values_of,
)


@dataclass(frozen=True)
class LiteralTelling:
    """Say what happened. The thing's appearance is refreshed at every retelling, which helps."""

    channel: object
    expected: torch.Tensor
    alike: float | None = None  # as in the mechanism: witnesses this similar share one vote

    def assume(self, look: torch.Tensor) -> torch.Tensor:
        return self.expected[look_index(look)]

    def speak(self, look: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        return encode(look, values)

    def retell(self, look: torch.Tensor, stories: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        told = self.channel.hop(stories, gen)
        told[..., :LOOK_WIDTH] = encode(look, values_of(told))[..., :LOOK_WIDTH]
        return told

    def hear(
        self, look: torch.Tensor, heard: torch.Tensor, present: torch.Tensor | None = None
    ) -> torch.Tensor:
        """One witness, one vote; the shared expectation breaks ties."""
        if present is None:
            present = torch.ones(heard.shape[:-1], dtype=torch.bool)
        weights = present.float()
        if self.alike is not None:
            weights = lineage_weights(heard, present, self.alike)
        heard = heard * weights[..., None]
        return values_of(heard.sum(-2) + 0.5 * encode(look, self.assume(look)))


class ExactTelling(LiteralTelling):
    """Upper bound for any code: writing. Nothing is lost between two heads."""

    def retell(self, look: torch.Tensor, stories: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        return stories


def random_book(
    mind, size: int, gen: torch.Generator, stable: bool, candidates: int = 4096
) -> torch.Tensor:
    """Random strings, far apart; ``stable`` also keeps those the memory changes least."""
    look = torch.randint(0, 2, (candidates, N_LOOK), generator=gen)
    scenes = encode(look, torch.randint(0, N_VAL, (candidates, N_SLOT), generator=gen))
    if stable:
        scenes = most_stable(mind, scenes, size, gen)
    return spread_out(scenes, size, gen)


def lived_book(
    world: World, mind, size: int, gen: torch.Generator, candidates: int = 4096
) -> torch.Tensor:
    """No dreaming: scenes somebody saw, filtered and spread exactly as dreams are."""
    return spread_out(most_stable(mind, encode(*world.sample(candidates, gen)), size, gen), size, gen)
