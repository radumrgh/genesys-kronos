from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_investigate(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    stimuli = [stimulus for stimulus in handler.world.nearby_stimuli(agent.position, radius=1) if stimulus.location_key == current_location]
    stimulus = max(stimuli, key=lambda item: item.intensity) if stimuli else None

    if stimulus is None:
        summary = f"{agent.name} investigates but finds no clear cause at {current_location}."
        handler.belief_engine.observe(
            agent=agent,
            subject=current_location,
            predicate="is",
            object_value="safe",
            confidence=0.24,
            current_tick=handler.world.tick,
        )
        handler._record_agent_event(
            agent=agent,
            event_type="action_investigate",
            location=current_location,
            emotional_intensity=max(agent.curiosity, agent.fear),
            summary=summary,
            decision=decision,
            metadata_extra={
                "stimulus_type": None,
                "observation_beliefs": [f"{current_location} is safe"],
                **handler._action_outcome_metadata(agent, state_before, decision),
            },
        )
        handler._update_applied_rules(
            agent=agent,
            decision=decision,
            success=False,
            failure_context={"location": current_location, "reason": "no_stimulus_found", "is_night": handler.world.is_night},
        )
        return (
            f"{agent.name:<5} investigate -> {'false_alarm':<14} | "
            f"score={decision.score:.2f} | location={current_location:<8} fear={agent.fear:.2f}"
        )

    agent.goal = "investigate"
    agent.last_action = "investigate"
    agent.update_emotions(
        fear_delta=0.08 if stimulus.event_type in {"noise_in_forest", "agent_conflict"} else 0.0,
        curiosity_delta=0.05,
        calm_delta=-0.03,
    )

    perception = handler._perceive_stimulus(agent, stimulus)
    observations: list[str] = []
    if perception.missed:
        observations.append(f"missed clear evidence at {current_location}")
    else:
        for subject, predicate, object_value, confidence in handler._beliefs_from_perception(
            location_key=current_location,
            perceived_type=perception.perceived_type,
            confidence=perception.confidence,
        ):
            handler.belief_engine.observe(
                agent=agent,
                subject=subject,
                predicate=predicate,
                object_value=object_value,
                confidence=confidence,
                current_tick=handler.world.tick,
            )
            observations.append(f"{subject} {predicate} {object_value}")

    handler._record_agent_event(
        agent=agent,
        event_type="action_investigate",
        location=current_location,
        emotional_intensity=stimulus.intensity,
        summary=f"{agent.name} investigates {stimulus.event_type} because {decision.reason}.",
        decision=decision,
        extra_agents=stimulus.involved_agents,
        metadata_extra={
            "stimulus_type": stimulus.event_type,
            "perceived_type": perception.perceived_type,
            "partial": perception.partial,
            "missed": perception.missed,
            "observation_beliefs": observations,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    handler._update_applied_rules(
        agent=agent,
        decision=decision,
        success=bool(observations) and not perception.missed,
        failure_context={
            "location": current_location,
            "stimulus_type": stimulus.event_type,
            "perceived_type": perception.perceived_type,
            "is_night": handler.world.is_night,
        },
    )
    perceived_label = perception.perceived_type or "unclear_signal"
    return (
        f"{agent.name:<5} investigate -> {perceived_label:<14} | "
        f"score={decision.score:.2f} | location={current_location:<8} fear={agent.fear:.2f}"
    )
