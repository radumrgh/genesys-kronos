from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class Myth:
    myth_id: str
    name: str
    narrative: str
    emotional_resonance: float  # Intensity of impact on agent emotions
    associated_rituals: List[str] = field(default_factory=list)
    generation_born: int = 0
    prevalence: float = 0.0      # How much of the population "believes" it

class MythEngine:
    """Phase 46: Collective Ritual & Myth-making.
    
    Manages the creation and evolution of collective myths from shared experiences.
    """
    
    def __init__(self):
        self.myths: Dict[str, Myth] = {}
        self.active_collective_goal: str | None = None

    def create_myth_from_event(self, event_name: str, resonance: float, generation: int) -> Myth:
        mid = f"myth_{len(self.myths)}_{event_name.lower().replace(' ', '_')}"
        myth = Myth(
            myth_id=mid,
            name=f"The Legend of {event_name}",
            narrative=f"A grand story about {event_name} that echoes through time.",
            emotional_resonance=resonance,
            generation_born=generation
        )
        self.myths[mid] = myth
        return myth

    def update_myth_prevalence(self, myth_id: str, delta: float):
        if myth_id in self.myths:
            myth = self.myths[myth_id]
            myth.prevalence = max(0.0, min(1.0, myth.prevalence + delta))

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
                    "prevalence": m.prevalence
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
                prevalence=m_data["prevalence"]
            )
            self.myths[myth.myth_id] = myth
