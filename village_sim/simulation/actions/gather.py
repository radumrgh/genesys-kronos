from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed
from village_sim.world.models import LocationType

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def handle_gather(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    state_before = handler._state_snapshot(agent)

    current_location = handler.world.location_key_at(agent.position)
    if not current_location:
        return Failed(
            f"{agent.name:<5} gather      -> failure        | not at a valid location"
        )

    loc_kind = handler.world.locations[current_location].kind
    resource_type = (
        "food"
        if loc_kind == LocationType.FIELD
        else "wood"
        if loc_kind == LocationType.FOREST
        else "stone"
        if loc_kind == LocationType.QUARRY
        else "herb"
        if loc_kind == LocationType.MEADOW
        else None
    )

    if not resource_type:
        return Failed(f"{agent.name:<5} gather      -> failure        | nothing to gather here")

    # Check world resources
    available = handler.world.available_resource(current_location)
    if available < 0.1:
        return Failed(f"{agent.name:<5} gather      -> scarcity       | {current_location} is depleted")

    # Role bonus (Level 5 Efficiency)
    from village_sim.agents.roles import get_role_profile

    role = get_role_profile(agent.role)
    multiplier = role.productivity_multipliers.get(resource_type, 1.0)

    # Level 5: Surplus Economy
    base_yield = 3.0

    # Level 10: Tool Bonus
    tool_bonus = 1.0
    for artifact in agent.artifacts:
        if (
            artifact.get("type") == "tool"
            and artifact.get("bonus_type") == resource_type
        ):
            tool_bonus = max(tool_bonus, artifact.get("bonus_value", 1.0))

    amount = round(base_yield * multiplier * tool_bonus)
    if amount < 1:
        amount = 1

    agent.inventory[resource_type] = agent.inventory.get(resource_type, 0) + amount
    handler.world.consume_resource(current_location, 0.15)  # World resource depletion

    agent.goal = "gather"
    agent.last_action = "gather"
    agent.update_needs(fatigue_delta=0.12, energy_delta=-0.08)

    if (
        resource_type in {"food", "wood"}
        and current_location not in handler.world.resource_shortages
        and available >= 0.55
    ):
        handler.belief_engine.observe(
            agent=agent,
            subject=current_location,
            predicate="has",
            object_value="abundance",
            confidence=min(0.92, 0.24 + (available * 0.42) + (0.04 * amount)),
            current_tick=handler.world.tick,
        )

    summary = f"{agent.name} gathers {amount} {resource_type} at {current_location}."
    handler._record_agent_event(
        agent=agent,
        event_type="action_gather",
        location=current_location,
        emotional_intensity=0.4,
        summary=summary,
        decision=decision,
        metadata_extra={
            "resource_type": resource_type,
            "amount": amount,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    handler._update_applied_rules(
        agent=agent,
        decision=decision,
        success=amount > 0,
        failure_context={
            "location": current_location,
            "resource_type": resource_type,
            "is_night": handler.world.is_night,
        },
    )
    return (
        f"{agent.name:<5} gather      -> {resource_type:<14} | "
        f"score={decision.score:.2f} | inv={agent.inventory[resource_type]} fatigue={agent.fatigue:.2f}"
    )
