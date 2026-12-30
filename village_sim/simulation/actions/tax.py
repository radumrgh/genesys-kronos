from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_tax(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    """The Elder collects taxes from nearby agents (Level 8)."""
    if agent.role != "elder":
        return Failed(f"{agent.name:<5} tax         -> failure        | not the Elder")

    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    
    # Identify nearby subjects (citizens)
    nearby_agents = [
        other for other in handler.agent_grid.query_radius(agent.position, radius=4)
        if other.agent_id != agent.agent_id and other.is_alive
    ]
    
    if not nearby_agents:
        return Failed(f"{agent.name:<5} tax         -> failure        | no citizens nearby")
    
    total_collected_food = 0
    total_collected_wood = 0
    citizens_taxed = 0
    
    for citizen in nearby_agents:
        # Level 9 Progressive Tax: Only tax if they have surplus (>5)
        food_stock = citizen.inventory.get("food", 0)
        wood_stock = citizen.inventory.get("wood", 0)
        
        food_tax = 0
        wood_tax = 0
        
        if food_stock > 5:
            food_tax = max(1, (food_stock - 5) // 4) # Tax 25% of surplus
        
        if wood_stock > 5:
            wood_tax = max(1, (wood_stock - 5) // 4)

        # Can they pay?
        if food_tax > 0 and citizen.inventory.get("food", 0) >= food_tax:
            citizen.inventory["food"] -= food_tax
            handler.world.public_funds["food"] += food_tax
            total_collected_food += food_tax
            citizens_taxed += 1
            
        if wood_tax > 0 and citizen.inventory.get("wood", 0) >= wood_tax:
            citizen.inventory["wood"] -= wood_tax
            handler.world.public_funds["wood"] += wood_tax
            total_collected_wood += wood_tax

        # Social impact: Taxes breed resentment unless trust is very high
        if food_tax > 0 or wood_tax > 0:
            resentment_delta = 0.05 if agent.trust_of(citizen.agent_id) < 0.8 else 0.01
            citizen.update_resentment(agent.agent_id, resentment_delta)
            citizen.update_emotions(anger_delta=0.03)

    agent.goal = "tax"
    agent.last_action = "tax"
    
    summary = f"politics    -> {agent.name:<8} | collected {total_collected_food} food and {total_collected_wood} wood from {citizens_taxed} citizens."
    
    handler._record_agent_event(
        agent=agent,
        event_type="action_tax",
        location=current_location,
        emotional_intensity=0.7,
        summary=summary,
        decision=decision,
        metadata_extra={
            "collected_food": total_collected_food,
            "collected_wood": total_collected_wood,
            "citizens_count": citizens_taxed,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary
