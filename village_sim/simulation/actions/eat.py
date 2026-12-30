from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed
from village_sim.simulation.constants import _clamp

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

SCAVENGE_HELPING = {"field": 0.14, "tavern": 0.18}


def handle_eat(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position)

    # Check inventory
    has_food = agent.inventory.get("food", 0) > 0
    consumed_world = 0.0
    
    if has_food:
        agent.inventory["food"] -= 1
        efficiency = 1.0
    else:
        # Scavenging feeds less than prepared food, and only as far as food is there
        helping = SCAVENGE_HELPING.get(current_location)
        if helping:
            consumed_world = handler.world.consume_resource(current_location, helping)
            efficiency = 0.35 * consumed_world / helping
    if not has_food and consumed_world <= 0:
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
        success=True,
        failure_context={"location": current_location, "is_night": handler.world.is_night},
    )
    return (
        f"{agent.name:<5} eat         -> {str(current_location or 'wilderness'):<8} | "
        f"score={decision.score:.2f} | hunger={agent.hunger:.2f} energy={agent.energy:.2f}"
    )
