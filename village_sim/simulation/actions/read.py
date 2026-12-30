from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.cognition.manuscripts import unread
from village_sim.simulation.actions.result import Failed

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_read(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    """Agent reads a manuscript from their artifacts or the central Archive (Level 10)."""
    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    
    # At the archive prefer public books, otherwise read what is in hand
    known = handler.memory_store.load_beliefs(agent.agent_id)
    books = unread(agent.artifacts, known)
    if current_location == "archive":
        books = unread(handler.world.shared_manuscripts, known) or books
    if not books:
        return Failed(
            f"{agent.name:<5} read        -> failure        | nothing new to read"
        )
    book = handler.rng.choice(books)
    beliefs_in_book = book["beliefs"]

    # Process knowledge
    insights_gained = 0
    for b in beliefs_in_book:
        # Boost confidence based on author reliability or curiosity
        # (Simplified: just take belief with current tick as timestamp)
        handler.belief_engine.observe(
            agent=agent,
            subject=b["s"],
            predicate=b["p"],
            object_value=b["o"],
            confidence=b["c"] * 0.9, # Slight decay from transfer
            current_tick=handler.world.tick
        )
        insights_gained += 1
    
    agent.update_needs(fatigue_delta=0.08, energy_delta=-0.05)
    agent.update_emotions(calm_delta=0.15, curiosity_delta=-0.10) # Reading is calming
    
    agent.goal = "read"
    agent.last_action = "read"
    
    summary = f"culture     -> {agent.name:<8} | read '{book['title']}' by {book['author_name']} gaining {insights_gained} insights."
    
    handler._record_agent_event(
        agent=agent,
        event_type="action_read",
        location=current_location,
        emotional_intensity=0.5,
        summary=summary,
        decision=decision,
        metadata_extra={
            "book_id": book["id"],
            "insights_gained": insights_gained,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary
