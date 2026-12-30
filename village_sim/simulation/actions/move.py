from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed
from village_sim.simulation.coefficients import COEFFICIENTS

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def handle_move(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    state_before = handler._state_snapshot(agent)
    target_location = decision.target_location
    target_agent_id = decision.target_agent_id
    target_cell = None

    if target_location:
        target_cell = handler.world.target_cell(target_location, agent.position)
    elif target_agent_id:
        target_agent = next(
            (a for a in handler.agents if a.agent_id == target_agent_id), None
        )
        if target_agent:
            target_cell = target_agent.position
            target_location = f"agent:{target_agent.name}"

    if target_cell is None:
        from village_sim.cognition import ActionProposal as AP

        return Failed(
            handler._do_rest(
                agent,
                AP(
                    action_type="rest",
                    reason="pauses because no movement target was set",
                    predicted_outcome="should stabilize in place",
                ),
            )
        )
    old_position = agent.position

    # Phase 2: A* Pathfinding with danger beliefs
    if handler.pathfinder is not None:
        danger_beliefs: dict[tuple[int, int, int], float] = {}
        try:
            for belief in handler.memory_store.list_beliefs(agent.agent_id):
                if belief.object in {"dangerous", "scarcity"}:
                    for loc in handler.world.locations.values():
                        if loc.key == belief.subject:
                            for cell in loc.cells:
                                danger_beliefs[(cell.x, cell.y, cell.z)] = max(
                                    danger_beliefs.get((cell.x, cell.y, cell.z), 0.0),
                                    belief.confidence,
                                )
        except Exception:
            pass  # Navigate without danger cost if beliefs unavailable

        next_pos = handler.pathfinder.next_step(
            old_position, target_cell, danger_beliefs=danger_beliefs
        )
        agent.position = next_pos
    else:
        # Take two steps for double speed
        pos = old_position.step_toward(
            target_cell, handler.world.width, handler.world.height
        )
        agent.position = pos.step_toward(
            target_cell, handler.world.width, handler.world.height
        )

    agent.goal = f"move_to:{target_location}"
    agent.last_action = "move"
    agent.update_needs(
        fatigue_delta=COEFFICIENTS["agent"].MOVE_FATIGUE, energy_delta=-0.02
    )
    agent.update_emotions(calm_delta=-0.01)

    location_after_move = (
        handler.world.location_key_at(agent.position) or target_location
    )
    summary = f"{agent.name} moves from ({old_position.x},{old_position.y}) toward {target_location} because {decision.reason}."
    handler._record_agent_event(
        agent=agent,
        event_type="action_move",
        location=location_after_move,
        emotional_intensity=max(agent.hunger, agent.fatigue, agent.fear),
        summary=summary,
        decision=decision,
        metadata_extra=handler._action_outcome_metadata(agent, state_before, decision),
    )
    handler._update_applied_rules(
        agent=agent,
        decision=decision,
        success=agent.position != old_position,
        failure_context={
            "location_after_move": location_after_move,
            "is_night": handler.world.is_night,
        },
    )
    line = (
        f"{agent.name:<5} move        -> {target_location:<8} | "
        f"score={decision.score:.2f} | hunger={agent.hunger:.2f} fatigue={agent.fatigue:.2f}"
    )
    blocked = agent.position == old_position != target_cell
    return Failed(line) if blocked else line
