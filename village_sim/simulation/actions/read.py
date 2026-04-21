from __future__ import annotations
import random
from typing import TYPE_CHECKING
from village_sim.simulation.constants import _clamp

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_read(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    """Agent reads a manuscript from their artifacts or the central Archive (Level 10)."""
    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    
    # Selection logic: If at Archive, prefer public books. Otherwise, read own.
    book = None
    source = "personal collection"
    
    if current_location == "archive" and handler.world.shared_manuscripts:
        book = handler.rng.choice(handler.world.shared_manuscripts)
        source = "The Great Archive"
    elif agent.artifacts:
        book = agent.artifacts[0]
        source = "personal collection"
    
    if not book:
        return f"{agent.name:<5} read        -> failure        | no manuscripts available to read"
    
    beliefs_in_book = book.get("beliefs", [])
    
    if not beliefs_in_book:
        return f"{agent.name:<5} read        -> failure        | manuscript is empty"
    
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
