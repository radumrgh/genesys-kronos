from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.constants import _clamp

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_enforce(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    """A Guard enforces order, reducing local chaos/anger (Level 8)."""
    if agent.role != "guard":
        return f"{agent.name:<5} enforce     -> failure        | not a Guard"

    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    
    # Identify nearby agents to "pacify"
    nearby_agents = [
        other for other in handler.agent_grid.query_radius(agent.position, radius=3)
        if other.agent_id != agent.agent_id and other.is_alive
    ]
    
    if not nearby_agents:
        return f"{agent.name:<5} enforce     -> failure        | no citizens to enforce order on"
    
    for citizen in nearby_agents:
        # Enforce logic: reduce anger, but increase fear/resentment
        citizen.update_emotions(anger_delta=-0.20, fear_delta=0.10)
        citizen.update_resentment(agent.agent_id, 0.04)
        
        # If the citizen was experiencing dissonance, enforce order helps "stabilize" them (coercive stability)
        if citizen.cognitive_dissonance > 0.2:
            citizen.cognitive_dissonance = _clamp(citizen.cognitive_dissonance - 0.15)

    agent.goal = "enforce"
    agent.last_action = "enforce"
    agent.update_needs(fatigue_delta=0.10, energy_delta=-0.05)
    
    summary = f"politics    -> {agent.name:<8} | enforced order upon {len(nearby_agents)} citizens at {current_location}."
    
    handler._record_agent_event(
        agent=agent,
        event_type="action_enforce",
        location=current_location,
        emotional_intensity=0.8,
        summary=summary,
        decision=decision,
        metadata_extra={
            "citizens_pacified": len(nearby_agents),
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary
