"""The number of selves as a state variable: plans bud, and plans that starve fuse.

One empty strand slot per world holds a ghost, an imagined half of the largest strand.
The ghost is paid only where it would be viable alone and nobody has promised to be. If
that imagined life is worth enough at the parent's own bodies, half of them take the
ghost's label. A strand whose plan stays worthless joins the plan that is worth most
where its bodies stand.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .mechanism import Law, Tissue


@dataclass(frozen=True)
class Budding:
    bud: float = 0.25  # value of the imagined half that triggers fission
    fuse: float = 0.08  # value below which a strand counts as starving
    patience: int = 12  # ticks between changes, and ticks of starvation before fusion


class BuddingTissue(Tissue):
    def __init__(self, law: Law, worlds: int, strands: int, size: int, seed: int,
                 labels: Tensor, rule: Budding):
        super().__init__(law, worlds, strands, size, seed)
        self.labels, self.rule = labels.clone(), rule
        self.time = 0
        self.last_change = torch.zeros(worlds, dtype=torch.long)
        self.starving = torch.zeros(worlds, strands, dtype=torch.long)

    def counts(self) -> Tensor:
        counts = torch.zeros(self.worlds, self.strands)
        return counts.scatter_add_(1, self.labels, torch.ones(self.labels.shape))

    def imagine(self, bodies: Tensor, belief: Tensor) -> None:
        """Think with a ghost of the largest strand in an empty slot."""
        counts = self.counts()
        self.parent, self.ghost = counts.argmax(1), counts.argmin(1)
        self.haunted = (counts.gather(1, self.ghost[:, None])[:, 0] == 0).nonzero()[:, 0]
        self.alive = (counts > 0).float()[:, :, None, None, None]
        w, own, bodies = self.haunted, counts.clone(), bodies.clone()
        bodies[w, self.ghost[w]] = 0.5 * bodies[w, self.parent[w]]
        own[w, self.ghost[w]] = 0.5 * own[w, self.parent[w]]
        self.think(bodies, belief, own=own)

    def others(self, future: Tensor, present: Tensor) -> Tensor:
        real = future * self.alive
        rest = real.sum(1, keepdim=True) - real
        w = self.haunted
        rest[w, self.ghost[w]] -= 0.5 * real[w, self.parent[w]]
        return rest

    def income(self, others: Tensor, own: Tensor) -> Tensor:
        paid = super().income(others, own)
        w = self.haunted
        alone = self.viable(own)[w, self.ghost[w]]
        promised = self.viable(others)[w, self.ghost[w]]
        paid[w, self.ghost[w]] = alone * (1 - promised)
        return paid

    def revise(self, pos: Tensor) -> None:
        """Fission or fusion, at most one change per world and patience period."""
        self.time += 1
        if self.time <= self.law.horizon // self.law.sweeps + 2:
            return  # value has not yet come down from the top
        e, n = pos.shape
        ground = self.by_strand(self.value[:, 0]).flatten(2)
        worth = ground.gather(2, pos[:, None].expand(-1, self.strands, -1))  # [E, C, N]
        for world in range(e):
            self._revise_world(world, worth[world], world in self.haunted)

    def _revise_world(self, w: int, worth: Tensor, haunted: bool) -> None:
        labels = self.labels[w]
        rested = self.time - self.last_change[w] > self.rule.patience
        parent, ghost = self.parent[w], self.ghost[w]
        mine = labels == parent
        if haunted and rested and worth[ghost, mine].mean() > self.rule.bud:
            members = mine.nonzero()[:, 0]
            order = torch.randperm(len(members), generator=self.rng)
            labels[members[order[: len(members) // 2]]] = ghost
            self.starving[w, ghost] = 0
            self.last_change[w] = self.time
            return
        living = labels.unique().tolist()
        for strand in living:
            mine = labels == strand
            poor = worth[strand, mine].mean() < self.rule.fuse
            self.starving[w, strand] = self.starving[w, strand] + 1 if poor else 0
        for strand in living:
            if len(living) > 1 and rested and self.starving[w, strand] > self.rule.patience:
                mine = labels == strand
                offer = {s: worth[s, mine].mean().item() for s in living if s != strand}
                labels[mine] = max(offer, key=offer.get)
                self.starving[w, strand] = 0
                self.last_change[w] = self.time
                return
