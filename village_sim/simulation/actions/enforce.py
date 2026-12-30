from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed
from village_sim.simulation.constants import _clamp
from village_sim.cognition.corruption import CorruptionEngine

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def handle_enforce(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """A Guard enforces order, reducing local chaos/anger (Level 8).

    Phase 29: Norm-aware enforcement. Targets citizens violating emergent norms
    with graduated sanctions proportional to norm strength.

    Corruption: Guards with high corruption_tendency may extort citizens.
    """
    if agent.role != "guard":
        return Failed(f"{agent.name:<5} enforce     -> failure        | not a Guard")

    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key

    # Identify nearby agents to "pacify"
    nearby_agents = [
        other
        for other in handler.agent_grid.query_radius(agent.position, radius=3)
        if other.agent_id != agent.agent_id and other.is_alive
    ]

    if not nearby_agents:
        return Failed(f"{agent.name:<5} enforce     -> failure        | no citizens to enforce order on")

    # Phase 29: Check for emergent norm violations
    active_norms = []
    if hasattr(handler, "emergent_norms_engine") and handler.emergent_norms_engine:
        active_norms = handler.emergent_norms_engine.get_active_norms()

    enforced_count = 0
    extortion_count = 0
    for citizen in nearby_agents:
        # Corruption: extortion attempt before normal enforcement
        if CorruptionEngine.attempt_extortion(agent, citizen, tick=handler.world.tick):
            extortion_count += 1
            citizen.update_trust(agent.agent_id, -0.15)
            citizen.update_resentment(agent.agent_id, 0.20)
            continue

        # Base enforce logic
        citizen.update_emotions(anger_delta=-0.20, fear_delta=0.10)
        citizen.update_resentment(agent.agent_id, 0.04)

        # Phase 29: Norm-specific enforcement
        violation_found = False
        for norm in active_norms:
            # Check if citizen has violated this norm
            if citizen.last_action and citizen.last_action in norm.rule:
                violation_found = True
                # Graduated sanction proportional to norm strength
                sanction = 0.10 * norm.strength
                citizen.update_emotions(fear_delta=sanction)
                citizen.calm = _clamp(citizen.calm - sanction * 0.5)
                citizen.norm_violations.append(norm.rule)
                norm.enforcement_count += 1
                enforced_count += 1

        # If the citizen was experiencing dissonance, enforce order helps "stabilize" them (coercive stability)
        if citizen.cognitive_dissonance > 0.2:
            citizen.cognitive_dissonance = _clamp(citizen.cognitive_dissonance - 0.15)

        # Phase 29: Internalization — citizens with high trust adopt the enforcer's norms
        if (
            not violation_found
            and citizen.trust_of(agent.agent_id) > 0.6
            and active_norms
        ):
            for norm in active_norms:
                if norm.rule not in citizen.internalized_norms:
                    citizen.internalized_norms.add(norm.rule)

    agent.goal = "enforce"
    agent.last_action = "enforce"
    agent.update_needs(fatigue_delta=0.10, energy_delta=-0.05)

    summary = f"politics    -> {agent.name:<8} | enforced order upon {len(nearby_agents)} citizens at {current_location}."
    if enforced_count > 0:
        summary += f" ({enforced_count} norm violations sanctioned)"
    if extortion_count > 0:
        summary += f" ({extortion_count} extortions attempted)"

    handler._record_agent_event(
        agent=agent,
        event_type="action_enforce",
        location=current_location,
        emotional_intensity=0.8,
        summary=summary,
        decision=decision,
        metadata_extra={
            "citizens_pacified": len(nearby_agents),
            "norm_violations_sanctioned": enforced_count,
            "extortions": extortion_count,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary
