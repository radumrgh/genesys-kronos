from __future__ import annotations
from typing import TYPE_CHECKING, Any
from collections import defaultdict

if TYPE_CHECKING:
    from village_sim.agents import AgentState


class CausalLink:
    """Represents a causal relationship."""

    def __init__(self, cause: str, effect: str, strength: float = 0.5):
        self.cause = cause
        self.effect = effect
        self.strength = strength
        self.evidence_count = 0

    def strengthen(self) -> None:
        self.evidence_count += 1
        self.strength = min(1.0, 0.3 + (self.evidence_count * 0.1))

    def weaken(self) -> None:
        self.strength = max(0.0, self.strength - 0.05)


class CausalEngine:
    """Causal reasoning - learns 'why' relationships from experience."""

    def __init__(self):
        self.causal_links: dict[str, dict[str, CausalLink]] = defaultdict(dict)
        self.max_links_per_cause = 10

    def observe(self, cause: str, effect: str) -> None:
        """Record an observed cause-effect relationship."""
        if cause not in self.causal_links:
            self.causal_links[cause] = {}

        if effect in self.causal_links[cause]:
            self.causal_links[cause][effect].strengthen()
        else:
            if len(self.causal_links[cause]) < self.max_links_per_cause:
                self.causal_links[cause][effect] = CausalLink(cause, effect)
            else:
                weakest = min(
                    self.causal_links[cause].values(), key=lambda x: x.strength
                )
                self.causal_links[cause][weakest.effect] = CausalLink(cause, effect)

    def record_outcome(self, action: str, outcome_score: float) -> None:
        """Helper to record success or failure of an action."""
        if outcome_score > 0.1:
            self.observe(action, "success")
            self.observe(action, f"success_{action}")
        elif outcome_score < -0.1:
            self.observe(action, "failure")
            self.observe(action, f"failure_{action}")

    def infer_probable_cause(self, effect: str) -> list[tuple[str, float]]:
        """Given an effect, find likely causes."""
        candidates = []
        for cause, links in self.causal_links.items():
            if effect in links:
                candidates.append((cause, links[effect].strength))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:3]

    def infer_probable_effect(self, cause: str) -> list[tuple[str, float]]:
        """Given a cause, predict likely effects."""
        if cause not in self.causal_links:
            return []

        effects = []
        for effect, link in self.causal_links[cause].items():
            effects.append((effect, link.strength))

        effects.sort(key=lambda x: x[1], reverse=True)
        return effects[:3]

    def explain_event(self, event: str) -> str:
        """Generate a causal explanation for an event."""
        causes = self.infer_probable_cause(event)
        if not causes:
            return f"Unknown why {event} happens."

        cause_str, confidence = causes[0]
        if confidence > 0.7:
            return f"{event} likely because {cause_str} (confidence: {confidence:.0%})"
        elif confidence > 0.4:
            return f"{event} possibly because {cause_str}"
        else:
            return f"{event} might be related to {cause_str}"

    def merge_links(self, cause1: str, cause2: str) -> None:
        """Merge two causes into a more general cause."""
        if cause1 not in self.causal_links or cause2 not in self.causal_links:
            return

        combined = self.causal_links[cause1]
        for effect, link in self.causal_links[cause2].items():
            if effect in combined:
                combined[effect].strength = max(
                    combined[effect].strength, link.strength
                )
                combined[effect].evidence_count += link.evidence_count
            else:
                combined[effect] = link

        del self.causal_links[cause2]
