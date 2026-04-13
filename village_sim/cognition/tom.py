from __future__ import annotations
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState
    from village_sim.memory.models import MemoryEvent

class TheoryOfMind:
    """Theory of Mind cognitive module.
    
    Handles inferences about other agents' mental states.
    """
    
    @staticmethod
    def update_mental_model(observer: AgentState, target_id: str, events: list[MemoryEvent]):
        """Updates the observer's mental model of the target based on observed events."""
        model = observer.mental_models.setdefault(target_id, {
            "apparent_goal": "unknown",
            "perceived_reliability": 0.5,
            "last_interaction_tick": -1
        })
        
        if not events:
            return
            
        # Infer goal from recent actions
        last_event = events[-1]
        if last_event.event_type == "action_move":
            target_loc = last_event.metadata.get("location_after_move")
            model["apparent_goal"] = f"moving_to_{target_loc}"
        elif last_event.event_type == "action_gather":
            model["apparent_goal"] = "gathering_resources"
        elif last_event.event_type == "action_eat":
            model["apparent_goal"] = "eating"
            
        model["last_interaction_tick"] = last_event.tick

    @staticmethod
    def should_deceive(agent: AgentState, target_id: str) -> bool:
        """Determines if the agent should strategically deceive the target."""
        # Simple heuristic: deceive if trust is very low and resentment/fear is high
        trust = agent.trust_of(target_id)
        resentment = agent.resentment_of(target_id)
        
        # Level 3 strategic thinking: only deceive if it might benefit us or hurt a competitor
        return trust < 0.3 and resentment > 0.6
