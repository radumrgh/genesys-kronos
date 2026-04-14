from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.world import World


class AttentionEngine:
    """Selective attention - determines what an agent should focus on."""

    def __init__(self):
        self.salience_weights = {
            "hunger": 0.3,
            "fatigue": 0.25,
            "fear": 0.2,
            "social": 0.15,
            "opportunity": 0.1,
        }

    def compute_salience(self, agent: AgentState, world: "World") -> dict[str, float]:
        """Compute salience scores for different stimuli."""
        salience = {}

        if agent.hunger > 0.5:
            salience["food"] = agent.hunger * self.salience_weights["hunger"]
        else:
            salience["food"] = 0.0

        if agent.fatigue > 0.5:
            salience["rest"] = agent.fatigue * self.salience_weights["fatigue"]
        else:
            salience["rest"] = 0.0

        if agent.fear > 0.4:
            salience["safety"] = agent.fear * self.salience_weights["fear"]
        else:
            salience["safety"] = 0.0

        salience["social"] = self._assess_social_salience(agent)

        salience["opportunity"] = self._assess_opportunity_salience(agent, world)

        return salience

    def _assess_social_salience(self, agent: AgentState) -> float:
        """Assess social stimuli importance."""
        if not agent.attachment:
            return 0.0
        max_attachment = max(agent.attachment.values()) if agent.attachment else 0.0
        return max_attachment * self.salience_weights["social"]

    def _assess_opportunity_salience(
        self, agent: "AgentState", world: "World"
    ) -> float:
        """Assess resource opportunity salience."""
        current_loc = world.location_key_at(agent.position)
        if not current_loc:
            return 0.0

        available = world.available_resource(current_loc)
        if available > 0:
            return min(1.0, available) * self.salience_weights["opportunity"]
        return 0.0

    def update_attention_focus(
        self, agent: AgentState, salience: dict[str, float]
    ) -> None:
        """Update agent's attention focus based on salience."""
        sorted_items = sorted(salience.items(), key=lambda x: x[1], reverse=True)

        focus = [item for item, score in sorted_items if score > 0.1]

        agent.attention_focus = focus[:3]

    def should_ignore(self, stimulus: str, agent: AgentState) -> bool:
        """Determine if a stimulus should be ignored."""
        if stimulus in agent.attention_focus:
            return False

        if stimulus in ["weather", "distant_sounds"] and agent.energy < 0.3:
            return True

        return False
