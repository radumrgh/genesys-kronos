from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed
from village_sim.cognition.corruption import CorruptionEngine

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def handle_welfare(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """The Elder distributes public funds to those in need (Level 9)."""
    if agent.role != "elder":
        return Failed(f"{agent.name:<5} welfare     -> failure        | not the Elder")

    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key

    # Identify needy subjects
    needy_agents = [
        other
        for other in handler.agent_grid.query_radius(agent.position, radius=5)
        if other.agent_id != agent.agent_id
        and other.is_alive
        and (other.health < 0.6 or other.hunger > 0.5)
    ]

    if not needy_agents:
        return Failed(
            f"{agent.name:<5} welfare     -> failure        | no needy citizens nearby"
        )

    if handler.world.public_funds.get("food", 0) < len(needy_agents):
        return Failed(
            f"{agent.name:<5} welfare     -> failure        | insufficient public funds"
        )

    # Corruption: favoritism weights
    favoritism_weights = CorruptionEngine.apply_favoritism(agent, needy_agents)
    total_distributed_food = 0
    distribution_log: dict[str, int] = {}

    for citizen in needy_agents:
        base_amount = 2
        weight = favoritism_weights.get(citizen.agent_id, 1.0)
        dist_amount = int(base_amount * weight)
        if handler.world.public_funds["food"] >= dist_amount:
            handler.world.public_funds["food"] -= dist_amount
            citizen.inventory["food"] += dist_amount
            total_distributed_food += dist_amount
            distribution_log[citizen.agent_id] = dist_amount

            # Social impact: Welfare builds extreme trust and reduces resentment
            citizen.update_trust(agent.agent_id, 0.15)
            citizen.update_resentment(agent.agent_id, -0.10)
            citizen.update_emotions(joy_delta=0.20, despair_delta=-0.15)

    # Audit for favoritism
    suspicious = CorruptionEngine.audit_welfare_distribution(
        agent, distribution_log, needy_agents
    )
    if suspicious:
        for cid in suspicious:
            citizen = next((c for c in needy_agents if c.agent_id == cid), None)
            if citizen:
                citizen.update_trust(agent.agent_id, -0.20)
        agent.detected_corruptions.append(
            f"welfare_favoritism_tick_{handler.world.tick}"
        )
        CorruptionEngine.apply_reputation_penalty(agent, handler.agents)

    agent.goal = "welfare"
    agent.last_action = "welfare"

    summary = f"politics    -> {agent.name:<8} | distributed {total_distributed_food} food to {len(needy_agents)} needy citizens."
    if suspicious:
        summary += f" (favoritism detected for {len(suspicious)} citizens)"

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
            "favoritism_weights": favoritism_weights,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary
