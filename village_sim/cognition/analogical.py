from __future__ import annotations
from typing import TYPE_CHECKING, Any
from collections import defaultdict
import random

if TYPE_CHECKING:
    from village_sim.agents import AgentState


class Analogy:
    """Represents a learned analogy between domains."""

    def __init__(self, source: str, target: str, similarity: float):
        self.source = source
        self.target = target
        self.similarity = similarity
        self.usage_count = 0
        self.success_count = 0

    def record_usage(self, success: bool) -> None:
        self.usage_count += 1
        if success:
            self.success_count += 1

    def get_effectiveness(self) -> float:
        if self.usage_count == 0:
            return 0.5
        return self.success_count / self.usage_count


class AnalogyEngine:
    """Analogical reasoning - transfer lessons between domains."""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random(0)
        self.analogies: dict[str, dict[str, Analogy]] = defaultdict(dict)
        self.domain_experience: dict[str, list[dict]] = defaultdict(list)
        self.max_experience_per_domain = 30

    def record_experience(
        self, domain: str, situation: str, outcome: str, success: bool
    ) -> None:
        """Record experience in a domain for future analogies."""
        entry = {
            "situation": situation,
            "outcome": outcome,
            "success": success,
        }

        if len(self.domain_experience[domain]) >= self.max_experience_per_domain:
            self.domain_experience[domain].pop(0)
        self.domain_experience[domain].append(entry)

    def find_analogy(self, source_domain: str, target_domain: str) -> Analogy | None:
        """Find existing analogy between domains."""
        if source_domain in self.analogies:
            return self.analogies[source_domain].get(target_domain)
        return None

    def create_analogy(
        self, source_domain: str, target_domain: str, similarity: float
    ) -> Analogy:
        """Create a new analogy between domains."""
        analogy = Analogy(source_domain, target_domain, similarity)

        if source_domain not in self.analogies:
            self.analogies[source_domain] = {}
        self.analogies[source_domain][target_domain] = analogy

        return analogy

    def transfer_lesson(
        self, agent: "AgentState", current_domain: str, current_situation: str
    ) -> str | None:
        """Try to apply a lesson from another domain."""
        if current_domain not in self.analogies:
            return None

        best_analogy = None
        best_effectiveness = 0.0

        for target, analogy in self.analogies[current_domain].items():
            effectiveness = analogy.get_effectiveness()
            if effectiveness > best_effectiveness:
                best_effectiveness = effectiveness
                best_analogy = analogy

        if not best_analogy or best_effectiveness < 0.3:
            return None

        relevant_exp = self._find_relevant_experience(
            best_analogy.source, current_situation
        )

        if relevant_exp:
            agent.inner_monologue.append(
                f"This is like when I {relevant_exp['situation']} in {best_analogy.source}. "
                f"That worked - should try similar approach."
            )
            best_analogy.record_usage(success=True)
            return relevant_exp["situation"]

        return None

    def _find_relevant_experience(self, domain: str, situation: str) -> dict | None:
        """Find relevant past experience in a domain."""
        if domain not in self.domain_experience:
            return None

        experiences = self.domain_experience[domain]
        successful = [e for e in experiences if e.get("success")]

        if successful:
            return self.rng.choice(successful)
        return None

    def generalize_analogy(self, analogy: Analogy) -> None:
        """Make analogy more general."""
        analogy.similarity = min(1.0, analogy.similarity + 0.1)

    def get_domain_similarity(self, domain1: str, domain2: str) -> float:
        """Calculate similarity between two domains."""
        if domain1 == domain2:
            return 1.0

        exp1 = self.domain_experience.get(domain1, [])
        exp2 = self.domain_experience.get(domain2, [])

        if not exp1 or not exp2:
            return 0.3

        outcomes1 = set(e.get("outcome") for e in exp1)
        outcomes2 = set(e.get("outcome") for e in exp2)

        if not outcomes1 or not outcomes2:
            return 0.3

        overlap = len(outcomes1 & outcomes2)
        total = len(outcomes1 | outcomes2)

        return overlap / total if total > 0 else 0.3

    def structural_transfer(
        self,
        structural_engine,
        source_domain: str,
        target_domain: str,
        min_score: float = 0.4,
    ) -> list[dict[str, Any]]:
        """Phase 41: Fallback to StructuralAnalogyEngine for cross-domain transfer."""
        if structural_engine is None:
            return []
        return structural_engine.cross_domain_transfer(
            source_domain, target_domain, min_score=min_score
        )
