from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed
from village_sim.simulation.constants import _clamp

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_eat(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position)

    # Check inventory
    has_food = agent.inventory.get("food", 0) > 0
    consumed_world = 0.0
    
    if has_food:
        agent.inventory["food"] -= 1
        efficiency = 1.0
    elif current_location is not None:
        # Try to scavenge from world (only if at a valid location)
        consumed_world = 0.14 if current_location == "field" else 0.18
        handler.world.consume_resource(current_location, consumed_world)
        efficiency = 0.35 # Scavenging is less effective than having prepared food
    else:
        # No food and no location to scavenge
        return Failed(f"{agent.name:<5} eat         -> failure        | no food and no source")

    agent.goal = "eat"
    agent.last_action = "eat"
    agent.update_needs(hunger_delta=-0.60 * efficiency, energy_delta=0.10 * efficiency)
    agent.health = _clamp(agent.health + 0.05 * efficiency)
    agent.update_emotions(calm_delta=0.06 * efficiency, fear_delta=-0.02)

    summary = f"{agent.name} eats at {current_location} because {decision.reason}. {'(Consumes inventory food)' if has_food else '(Scavenged)'}"
    handler._record_agent_event(
        agent=agent,
        event_type="action_eat",
        location=current_location or "wilderness",
        emotional_intensity=agent.hunger,
        summary=summary,
        decision=decision,
        metadata_extra={
            "resource_consumed": consumed_world,
            "inventory_used": has_food,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    handler._update_applied_rules(
        agent=agent,
        decision=decision,
        success=has_food or consumed_world > 0.0,
        failure_context={"location": current_location, "is_night": handler.world.is_night},
    )
    return (
        f"{agent.name:<5} eat         -> {str(current_location or 'wilderness'):<8} | "
        f"score={decision.score:.2f} | hunger={agent.hunger:.2f} energy={agent.energy:.2f}"
    )
