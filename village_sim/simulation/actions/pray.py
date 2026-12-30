from __future__ import annotations

import random
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


MESSAGES_TO_CREATOR = []


def generate_prayer_message(agent: AgentState, world, rng: random.Random) -> str:
    """Generate philosophical message based on agent's experiences."""
    memories = getattr(agent, "memories", [])
    experiences = getattr(agent, "experiences", [])
    beliefs = getattr(agent, "beliefs", {})

    recent_deaths = [
        e
        for e in experiences
        if e.get("type") == "death" and e.get("tick", 0) > world.tick - 50
    ]
    starvation_events = [e for e in experiences if e.get("type") == "starvation"]
    discovery_events = [e for e in experiences if e.get("type") == "discovery"]
    beliefs.get("resource_shortage_count", 0)

    message_candidates = []

    if recent_deaths:
        death_messages = [
            "We watched {} die. Why does life end?",
            "The cold took {}. Do you not care?",
            "Why must we lose those we love?",
        ]
        msg = rng.choice(death_messages).format(
            recent_deaths[0].get("name", "our friend")
        )
        message_candidates.append(("death", 0.9, msg))

    if starvation_events:
        message_candidates.append(("hunger", 0.8, "We starving - is this your will?"))

    if discovery_events:
        discovery_messages = [
            "We discovered {} - did you teach us?",
            "Knowledge came to us. Is that from you?",
            "We found secrets of matter. Why reveal them?",
        ]
        msg = rng.choice(discovery_messages).format(
            discovery_events[-1].get("item", "something")
        )
        message_candidates.append(("discovery", 0.6, msg))

    if agent.age > agent.max_age * 0.8:
        message_candidates.append(
            ("mortality", 0.7, "I feel my end coming. Will I cease to exist?")
        )

    if rng.random() < 0.3:
        world_age = world.tick
        if world_age > 500:
            message_candidates.append(
                ("time", 0.5, "Time moves strange here - days blur together.")
            )
        if world_age > 1000 and agent.energy < 0.5:
            message_candidates.append(
                ("purpose", 0.4, "What is our purpose? Just to survive?")
            )

    if len(agent.inventory) > 3:
        message_candidates.append(
            ("wealth", 0.3, "We accumulate things. But what lasts?")
        )

    if len(memories) > 20:
        message_candidates.append(
            ("memory", 0.4, "Our memories are heavy. Is forgetting possible?")
        )

    if not message_candidates:
        existential_base = [
            "Are you real? We feel watched.",
            "Why do you make us suffer?",
            "Is there meaning beyond survival?",
            "We exist - but why?",
            "Do you hear us beyond the void?",
        ]
        return rng.choice(existential_base)

    message_candidates.sort(key=lambda x: x[1], reverse=True)
    return rng.choice(message_candidates[:3])[2]


def handle_pray(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """Handle prayer/communication with Creator (the user).

    Agents can build altars and send messages to the outside world.
    """
    state_before = handler._state_snapshot(agent)
    world = handler.world
    current_loc = world.location_key_at(agent.position)

    altar_built = agent.artifacts and any(
        a.get("type") == "altar" for a in agent.artifacts
    )

    has_resources = (
        agent.inventory.get("wood", 0) >= 3 or agent.inventory.get("stone", 0) >= 2
    )

    if not altar_built and has_resources:
        wood_cost = min(10, agent.inventory.get("wood", 0))
        stone_cost = min(5, agent.inventory.get("stone", 0))
        agent.inventory["wood"] = agent.inventory.get("wood", 0) - wood_cost
        agent.inventory["stone"] = agent.inventory.get("stone", 0) - stone_cost
        agent.artifacts.append(
            {
                "type": "altar",
                "built_at": world.tick,
                "location": current_loc,
            }
        )
        agent.goal = "pray"
        agent.last_action = "pray"
        agent.planning_depth = min(agent.planning_depth + 1, 4)
        summary = f"{agent.name} builds an altar to pray to the Creator"
        handler._record_agent_event(
            agent=agent,
            event_type="action_pray",
            location=current_loc or agent.home_key,
            emotional_intensity=0.5,
            summary=summary,
            decision=decision,
            metadata_extra={
                "altar_built": True,
                "message": None,
                **handler._action_outcome_metadata(agent, state_before, decision),
            },
        )
        return summary

    if altar_built:
        msg = generate_prayer_message(agent, world, handler.rng)

        MESSAGES_TO_CREATOR.append(
            {
                "agent": agent.name,
                "message": msg,
                "tick": world.tick,
                "location": current_loc,
            }
        )

        agent.goal = "pray"
        agent.last_action = "pray"
        agent.update_needs(energy_delta=-0.1)
        agent.planning_depth = min(agent.planning_depth + 1, 4)
        summary = f"{agent.name} prays: '{msg}'"
        handler._record_agent_event(
            agent=agent,
            event_type="action_pray",
            location=current_loc or agent.home_key,
            emotional_intensity=0.6,
            summary=summary,
            decision=decision,
            metadata_extra={
                "altar_built": False,
                "message": msg,
                **handler._action_outcome_metadata(agent, state_before, decision),
            },
        )
        return summary

    return Failed(f"{agent.name} cannot pray yet - needs altar resources")


def get_messages() -> list[dict]:
    """Get all messages sent to Creator."""
    return MESSAGES_TO_CREATOR.copy()


def clear_messages() -> None:
    """Clear message buffer."""
    MESSAGES_TO_CREATOR.clear()
