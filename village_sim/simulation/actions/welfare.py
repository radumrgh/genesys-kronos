from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.constants import _clamp

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_welfare(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    """The Elder distributes public funds to those in need (Level 9)."""
    if agent.role != "elder":
        return f"{agent.name:<5} welfare     -> failure        | not the Elder"

    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    
    # Identify needy subjects
    needy_agents = [
        other for other in handler.agent_grid.query_radius(agent.position, radius=5)
        if other.agent_id != agent.agent_id and other.is_alive and (other.health < 0.6 or other.hunger > 0.5)
    ]
    
    if not needy_agents:
        return f"{agent.name:<5} welfare     -> failure        | no needy citizens nearby"
    
    if handler.world.public_funds.get("food", 0) < len(needy_agents):
        return f"{agent.name:<5} welfare     -> failure        | insufficient public funds"
    
    total_distributed_food = 0
    
    for citizen in needy_agents:
        dist_amount = 2
        if handler.world.public_funds["food"] >= dist_amount:
            handler.world.public_funds["food"] -= dist_amount
            citizen.inventory["food"] += dist_amount
            total_distributed_food += dist_amount
            
            # Social impact: Welfare builds extreme trust and reduces resentment
            citizen.update_trust(agent.agent_id, 0.15)
            citizen.update_resentment(agent.agent_id, -0.10)
            citizen.update_emotions(joy_delta=0.20, despair_delta=-0.15)

    agent.goal = "welfare"
    agent.last_action = "welfare"
    
    summary = f"politics    -> {agent.name:<8} | distributed {total_distributed_food} food to {len(needy_agents)} needy citizens."
    
    handler._record_agent_event(
        agent=agent,
        event_type="action_welfare",
        location=current_location,
        emotional_intensity=0.8,
        summary=summary,
        decision=decision,
        metadata_extra={
            "distributed_food": total_distributed_food,
            "needy_count": len(needy_agents),
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary
