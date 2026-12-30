from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.constants import _clamp

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def handle_reproduce(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    from village_sim.agents.factory import create_child_agent
    from village_sim.cognition.gender_dimorphism import (
        get_gender_complementarity,
        compute_partner_attractiveness,
        get_reproduction_health_cost,
        get_reproduction_energy_cost,
    )

    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    agent.goal = "reproduce"
    agent.last_action = "reproduce"

    nearby = handler.agent_grid.query_radius(agent.position, radius=3)
    partner = None
    best_score = -1.0
    for other in nearby:
        if (
            other.agent_id != agent.agent_id
            and other.is_alive
            and other.can_reproduce(handler.world.tick)
            and get_gender_complementarity(agent, other)
        ):
            # Level 9 Genetic Diversity: Kinship penalty
            base_name_agent = agent.name.split()[0]
            base_name_other = other.name.split()[0]
            kinship_penalty = 0.0
            if base_name_agent == base_name_other:
                kinship_penalty = 0.5  # 50% penalty for same family

            # Sexual selection: combine attachment with attractiveness score
            attractiveness = compute_partner_attractiveness(agent, other)
            att = agent.attachment_of(other.agent_id) - kinship_penalty
            score = att * 0.5 + attractiveness * 0.5
            if score > best_score:
                partner = other
                best_score = score

    if not partner:
        agent.update_emotions(despair_delta=0.08, fear_delta=0.02)
        handler._update_applied_rules(agent, decision, success=False)
        return f"{agent.name:<5} reproduce   -> failed (no partner found)"

    child = create_child_agent(
        agent, partner, handler.world, handler.rng, handler.world.tick, handler.agents
    )
    child.controller_type = agent.controller_type
    if handler.on_agent_joined is not None:
        handler.on_agent_joined(child)
    handler.agents.append(child)

    # Self Sacrifice: Agent gives food from inventory to child
    if agent.inventory.get("food", 0) > 0:
        given = agent.inventory["food"] // 2
        agent.inventory["food"] -= given
        child.inventory["food"] = given

    agent.last_reproduction_tick = handler.world.tick
    partner.last_reproduction_tick = handler.world.tick

    # Record mating for social network and genealogy
    if handler.gender_engine is not None:
        handler.gender_engine.record_mating(
            agent.agent_id, partner.agent_id, handler.world.tick
        )

    # Gender-asymmetric reproduction costs
    agent.health = _clamp(agent.health - get_reproduction_health_cost(agent.gender))
    agent.energy = _clamp(agent.energy - get_reproduction_energy_cost(agent.gender))
    partner.health = _clamp(
        partner.health - get_reproduction_health_cost(partner.gender)
    )
    partner.energy = _clamp(
        partner.energy - get_reproduction_energy_cost(partner.gender)
    )

    agent.update_emotions(joy_delta=0.40, calm_delta=0.20)
    partner.update_emotions(joy_delta=0.30, calm_delta=0.15)

    summary = f"birth       -> {child.name:<8} | parents: {agent.name}, {partner.name} (Conscious Decision)"

    handler._record_agent_event(
        agent=agent,
        event_type="agent_birth",
        location=current_location,
        emotional_intensity=0.9,
        summary=summary,
        decision=decision,
        extra_agents=[partner.agent_id, child.agent_id],
        metadata_extra={
            "parents": [agent.agent_id, partner.agent_id],
            "child": child.agent_id,
        },
    )
    handler._update_applied_rules(agent, decision, success=True)
    return summary
