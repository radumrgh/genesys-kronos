from __future__ import annotations

import math
from typing import Any


class CognitiveBid:
    """A bid published by a cognitive module to the Global Workspace."""

    def __init__(
        self,
        module_name: str,
        proposed_action: str,
        confidence: float,
        utility_estimate: float,
        urgency: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.module_name = module_name
        self.proposed_action = proposed_action
        self.confidence = max(0.0, min(1.0, confidence))
        self.utility_estimate = utility_estimate
        self.urgency = max(0.0, min(1.0, urgency))
        self.metadata = metadata or {}

    @property
    def score(self) -> float:
        """Combined bidding score."""
        return self.utility_estimate * 0.4 + self.confidence * 0.3 + self.urgency * 0.3


class CoalitionSelector:
    """Selects the winning coalition of bids."""

    def __init__(self) -> None:
        self.last_coalition: list[CognitiveBid] = []

    def select(self, bids: list[CognitiveBid]) -> list[CognitiveBid]:
        """Select a winning coalition.

        Current heuristic: pick top-3 complementary bids (different
        modules) with maximal combined score.
        """
        if not bids:
            return []

        # Group by module
        by_module: dict[str, list[CognitiveBid]] = {}
        for b in bids:
            by_module.setdefault(b.module_name, []).append(b)

        # Pick best bid per module
        best_per_module = {
            m: max(bs, key=lambda x: x.score) for m, bs in by_module.items()
        }

        # Sort by score
        sorted_bids = sorted(
            best_per_module.values(), key=lambda x: x.score, reverse=True
        )

        # Take top-3 as coalition
        coalition = sorted_bids[:3]
        self.last_coalition = coalition
        return coalition

    def is_ignition(self, coalition: list[CognitiveBid]) -> bool:
        """An ignition happens when one bid dominates strongly."""
        if len(coalition) < 2:
            return False
        best = coalition[0]
        second = coalition[1]
        margin = best.score - second.score
        return margin > 0.3 and best.confidence > 0.7


class GlobalWorkspace:
    """Phase 40: Global Workspace with bid competition and broadcast.

    Cognitive modules submit bids; the workspace selects a winning
    coalition, broadcasts it to all modules, and resolves conflicts.
    """

    def __init__(self) -> None:
        self.blackboard: list[CognitiveBid] = []
        self.selector = CoalitionSelector()
        self.tick_count = 0

    def submit_bid(self, bid: CognitiveBid) -> None:
        self.blackboard.append(bid)

    def clear(self) -> None:
        self.blackboard.clear()

    def run_cycle(self) -> dict[str, Any]:
        """Run one workspace cycle: select coalition, broadcast, resolve."""
        self.tick_count += 1
        if not self.blackboard:
            return {"action": None, "coalition": [], "ignition": False}

        coalition = self.selector.select(self.blackboard)
        ignition = self.selector.is_ignition(coalition)

        # Winning action is the highest-scoring bid's proposed action
        winner = coalition[0] if coalition else None
        action = winner.proposed_action if winner else None

        # Build broadcast message
        broadcast = {
            "winning_action": action,
            "winner_module": winner.module_name if winner else None,
            "coalition_modules": [b.module_name for b in coalition],
            "coalition_scores": [round(b.score, 3) for b in coalition],
            "ignition": ignition,
            "tick": self.tick_count,
        }

        self.clear()
        return broadcast

    def get_active_modules(self) -> list[str]:
        """Return modules that submitted bids in the last cycle."""
        return list({b.module_name for b in self.selector.last_coalition})
