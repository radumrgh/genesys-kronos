from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed
from village_sim.simulation.constants import _clamp

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def handle_attack(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """Execute a physical attack on a target agent.

    Damage scales with the attacker's anger, combat skill, and violence tendency.
    Costs energy and calm. Victim loses health and gains fear/anger.
    Social consequences: trust drops, resentment rises, reputation suffers.
    """
    target_id = decision.target_agent_id
    if not target_id:
        agent.update_emotions(despair_delta=0.02)
        return Failed(f"{agent.name:<5} attack     -> failed (no target)")

    target = None
    for other in handler.agents:
        if other.agent_id == target_id and other.is_alive:
            target = other
            break

    if target is None:
        agent.update_emotions(despair_delta=0.02)
        return Failed(f"{agent.name:<5} attack     -> failed (target dead or missing)")

    # Ensure target is nearby
    if (
        abs(agent.position.x - target.position.x) > 1
        or abs(agent.position.y - target.position.y) > 1
    ):
        return Failed(f"{agent.name:<5} attack     -> failed (target too far)")

    # Compute damage
    base_damage = 0.05
    anger_mult = 1.0 + agent.anger
    skill_mult = 1.0 + agent.combat_skill
    tendency_mult = 1.0 + agent.violence_tendency
    damage = base_damage * anger_mult * skill_mult * tendency_mult
    damage = min(damage, 0.4)  # Cap max damage per attack

    # Apply damage to victim
    target.health = _clamp(target.health - damage)
    target.update_emotions(
        fear_delta=0.3,
        calm_delta=-0.2,
        anger_delta=0.2,
    )
    target.resentment[agent.agent_id] = _clamp(
        target.resentment.get(agent.agent_id, 0.0) + 0.30
    )
    target.trust[agent.agent_id] = _clamp(target.trust.get(agent.agent_id, 0.5) - 0.25)
    target.attachment[agent.agent_id] = _clamp(
        target.attachment.get(agent.agent_id, 0.0) - 0.15
    )

    # Costs to attacker
    agent.energy = _clamp(agent.energy - 0.10)
    agent.calm = _clamp(agent.calm - 0.15)
    agent.anger = _clamp(agent.anger - 0.05)  # Venting anger reduces it slightly
    agent.violence_tendency = _clamp(agent.violence_tendency + 0.01)  # Habituation

    # Social ripple: witnesses lose trust in attacker
    nearby = handler.agent_grid.query_radius(agent.position, radius=3)
    witness_ids = []
    for witness in nearby:
        if (
            witness.agent_id != agent.agent_id
            and witness.agent_id != target.agent_id
            and witness.is_alive
        ):
            witness.trust[agent.agent_id] = _clamp(
                witness.trust.get(agent.agent_id, 0.5) - 0.10
            )
            witness.fear = _clamp(witness.fear + 0.05)
            witness_ids.append(witness.agent_id)

    # Norm violation
    if handler.emergent_norms_engine is not None:
        handler.emergent_norms_engine.observe_interaction(
            "attack", "conflict", [agent.agent_id, target.agent_id]
        )

    # Reputation penalty: PageRank will reflect this via trust edges
    agent.last_action = "attack"

    # Check for death
    if target.health <= 0:
        target.is_alive = False
        target.goal = "dead"
        agent.combat_skill = _clamp(agent.combat_skill + 0.02)  # Learn from kill
        agent.combat_wins += 1
        target.combat_losses += 1
        return (
            f"{agent.name:<5} attack     -> killed {target.name} "
            f"(dmg={damage:.2f}, witnesses={len(witness_ids)})"
        )

    summary = (
        f"{agent.name:<5} attack     -> {target.name} "
        f"(dmg={damage:.2f}, health={target.health:.2f}, witnesses={len(witness_ids)})"
    )

    handler._record_agent_event(
        agent=agent,
        event_type="agent_attack",
        location=handler.world.location_key_at(agent.position) or agent.home_key,
        emotional_intensity=0.8,
        summary=summary,
        decision=decision,
        extra_agents=[target.agent_id] + witness_ids,
        metadata_extra={
            "target": target.agent_id,
            "damage": damage,
            "witnesses": witness_ids,
        },
    )
    handler._update_applied_rules(agent, decision, success=True)
    return summary
