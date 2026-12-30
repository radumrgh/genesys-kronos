from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.simulation.action_handler import ActionHandler


def observe_for_norms(
    handler: ActionHandler, action: str, went_well: bool, *participants: AgentState
) -> None:
    """Let the village draw its lesson from how an act between people ended."""
    if handler.emergent_norms_engine is None:
        return
    news = handler.emergent_norms_engine.observe_interaction(
        action,
        "success" if went_well else "conflict",
        [agent.agent_id for agent in participants],
    )
    if news:
        handler.memory_store.record_history_event(
            handler.world.tick, "emergent_norm", news, 0.3
        )
