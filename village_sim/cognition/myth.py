from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any
import random


@dataclass
class Myth:
    myth_id: str
    name: str
    narrative: str
    emotional_resonance: float  # Intensity of impact on agent emotions
    associated_rituals: List[str] = field(default_factory=list)
    generation_born: int = 0
    prevalence: float = 0.0  # How much of the population "believes" it
    mutation_count: int = 0
    parent_myth_id: str | None = None
    conflicting_myths: List[str] = field(default_factory=list)


class MythEngine:
    """Phase 46: Collective Ritual & Myth-making.

    Manages the creation and evolution of collective myths from shared experiences.
    Supports myth mutation, death (forgetting), and inter-myth conflict.
    """

    FORGET_THRESHOLD = 0.05
    MUTATION_RATE = 0.08
    CONFLICT_THRESHOLD = 0.3

    def __init__(self, rng: random.Random | None = None):
        self.myths: Dict[str, Myth] = {}
        self.active_collective_goal: str | None = None
        self.rng = rng or random.Random()

    def create_myth_from_event(
        self,
        event_name: str,
        resonance: float,
        generation: int,
        parent_id: str | None = None,
    ) -> Myth:
        mid = f"myth_{len(self.myths)}_{event_name.lower().replace(' ', '_')}"
        myth = Myth(
            myth_id=mid,
            name=f"The Legend of {event_name}",
            narrative=f"A grand story about {event_name} that echoes through time.",
            emotional_resonance=resonance,
            generation_born=generation,
            parent_myth_id=parent_id,
        )
        self.myths[mid] = myth
        return myth

    def update_myth_prevalence(self, myth_id: str, delta: float):
        if myth_id in self.myths:
            myth = self.myths[myth_id]
            myth.prevalence = max(0.0, min(1.0, myth.prevalence + delta))

    def evolve_myths(self, generation: int) -> List[str]:
        """Mutate and spawn child myths; forget dead ones."""
        logs: List[str] = []

        # Mutation: successful myths spawn variants
        for myth in list(self.myths.values()):
            if myth.prevalence > 0.5 and self.rng.random() < self.MUTATION_RATE:
                child = self._spawn_mutation(myth, generation)
                logs.append(f"myth_mutate -> {myth.name} spawned {child.name}")

        # Death: low-prevalence myths are forgotten
        dead = [
            mid for mid, m in self.myths.items() if m.prevalence < self.FORGET_THRESHOLD
        ]
        for mid in dead:
            name = self.myths[mid].name
            del self.myths[mid]
            logs.append(f"myth_death  -> {name} forgotten")

        # Inter-myth conflict: competing myths reduce each other's prevalence
        self._resolve_conflicts()

        return logs

    def _spawn_mutation(self, parent: Myth, generation: int) -> Myth:
        """Create a child myth with a mutated narrative."""
        mid = f"myth_{len(self.myths)}_{parent.myth_id}_mut"
        narrative_variants = [
            f"A darker telling of {parent.narrative}",
            f"The hidden truth behind {parent.narrative}",
            f"Those who survived {parent.narrative} speak of miracles.",
        ]
        child = Myth(
            myth_id=mid,
            name=f"The Variant of {parent.name}",
            narrative=self.rng.choice(narrative_variants),
            emotional_resonance=min(
                1.0, parent.emotional_resonance * (0.9 + self.rng.random() * 0.3)
            ),
            generation_born=generation,
            parent_myth_id=parent.myth_id,
            prevalence=parent.prevalence * 0.3,
        )
        child.mutation_count = parent.mutation_count + 1
        self.myths[mid] = child
        return child

    def _resolve_conflicts(self) -> None:
        """Myths with opposing themes compete for prevalence."""
        # Simple heuristic: pair myths and reduce both if themes clash
        myth_list = list(self.myths.values())
        for i in range(len(myth_list)):
            for j in range(i + 1, len(myth_list)):
                m1, m2 = myth_list[i], myth_list[j]
                if self._themes_clash(m1, m2):
                    # Both lose a bit; stronger one loses less
                    total = m1.prevalence + m2.prevalence
                    if total > 0:
                        m1.prevalence = max(
                            0.0, m1.prevalence - 0.02 * (m2.prevalence / total)
                        )
                        m2.prevalence = max(
                            0.0, m2.prevalence - 0.02 * (m1.prevalence / total)
                        )
                        if m2.myth_id not in m1.conflicting_myths:
                            m1.conflicting_myths.append(m2.myth_id)
                            m2.conflicting_myths.append(m1.myth_id)

    @staticmethod
    def _themes_clash(m1: Myth, m2: Myth) -> bool:
        """Detect opposing themes via keyword heuristics."""
        danger_keywords = {"dangerous", "danger", "scarcity", "death", "conflict"}
        safety_keywords = {"safe", "abundance", "benign", "survive", "miracle"}

        t1 = set(m1.narrative.lower().split()) | set(m1.name.lower().split())
        t2 = set(m2.narrative.lower().split()) | set(m2.name.lower().split())

        m1_danger = bool(t1 & danger_keywords)
        m1_safety = bool(t1 & safety_keywords)
        m2_danger = bool(t2 & danger_keywords)
        m2_safety = bool(t2 & safety_keywords)

        return (m1_danger and m2_safety) or (m1_safety and m2_danger)

    def get_resonant_myths(self) -> List[Myth]:
        return [m for m in self.myths.values() if m.prevalence > 0.4]

    def state_dict(self) -> dict:
        return {
            "myths": [
                {
                    "id": m.myth_id,
                    "name": m.name,
                    "narrative": m.narrative,
                    "resonance": m.emotional_resonance,
                    "rituals": m.associated_rituals,
                    "prevalence": m.prevalence,
                    "mutation_count": m.mutation_count,
                    "parent_myth_id": m.parent_myth_id,
                    "conflicting_myths": m.conflicting_myths,
                }
                for m in self.myths.values()
            ]
        }

    def load_state_dict(self, state: dict):
        for m_data in state.get("myths", []):
            myth = Myth(
                myth_id=m_data["id"],
                name=m_data["name"],
                narrative=m_data["narrative"],
                emotional_resonance=m_data["resonance"],
                associated_rituals=m_data["rituals"],
                prevalence=m_data["prevalence"],
                mutation_count=m_data.get("mutation_count", 0),
                parent_myth_id=m_data.get("parent_myth_id"),
                conflicting_myths=m_data.get("conflicting_myths", []),
            )
            self.myths[myth.myth_id] = myth
