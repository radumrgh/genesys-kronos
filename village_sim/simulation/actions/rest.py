from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.constants import _clamp

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_rest(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    agent.goal = "rest"
    agent.last_action = "rest"
    agent.update_needs(fatigue_delta=-0.50, energy_delta=0.40)
    agent.health = _clamp(agent.health + 0.05)
    agent.update_emotions(calm_delta=0.10, fear_delta=-0.08)

    summary = f"{agent.name} rests at {current_location} because {decision.reason}."
    handler._record_agent_event(
        agent=agent,
        event_type="action_rest",
        location=current_location,
        emotional_intensity=agent.fatigue,
        summary=summary,
        decision=decision,
        metadata_extra=handler._action_outcome_metadata(agent, state_before, decision),
    )
    handler._update_applied_rules(
        agent=agent,
        decision=decision,
        success=True,
        failure_context={"location": current_location, "is_night": handler.world.is_night},
    )
    return (
        f"{agent.name:<5} rest        -> {current_location:<8} | "
        f"score={decision.score:.2f} | energy={agent.energy:.2f} fatigue={agent.fatigue:.2f}"
    )
