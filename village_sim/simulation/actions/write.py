from __future__ import annotations
import random
from typing import TYPE_CHECKING
from village_sim.simulation.constants import _clamp
from village_sim.simulation.coefficients import COEFFICIENTS

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler

def handle_write(handler: ActionHandler, agent: AgentState, decision: ActionProposal) -> str:
    """Agent writes a manuscript containing their top beliefs (Level 7)."""
    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key
    
    # Costs
    wood_cost = 3
    coin_cost = COEFFICIENTS["social"].WRITE_COIN_COST
    if agent.inventory.get("wood", 0) < wood_cost:
        return f"{agent.name:<5} write       -> failure        | not enough wood"
    if agent.inventory.get("coins", 0) < coin_cost:
        return f"{agent.name:<5} write       -> failure        | not enough coins (needs {coin_cost})"
    
    # Extract top 3 beliefs with high confidence
    beliefs = handler.memory_store.list_beliefs(agent.agent_id)
    # Filter for significant beliefs
    significant_beliefs = [b for b in beliefs if b.confidence > 0.6]
    top_beliefs = significant_beliefs[:3]
    
    if not top_beliefs:
        return f"{agent.name:<5} write       -> failure        | nothing significant to write about"
    
    # Create Manuscript
    book_id = f"book_{handler.world.tick}_{agent.agent_id[:4]}"
    manuscript = {
        "id": book_id,
        "type": "manuscript",
        "title": f"The Insights of {agent.name}",
        "author_id": agent.agent_id,
        "author_name": agent.name,
        "beliefs": [
            {"s": b.subject, "p": b.predicate, "o": b.object, "c": b.confidence}
            for b in top_beliefs
        ],
        "created_tick": handler.world.tick
    }
    
    # Execution
    agent.inventory["wood"] -= wood_cost
    agent.inventory["coins"] = agent.inventory.get("coins", 0) - coin_cost

    # If at Archive, add to global collection, otherwise keep in inventory
    if current_location == "archive":
        handler.world.shared_manuscripts.append(manuscript)
        summary = f"culture     -> {agent.name:<8} | donated '{manuscript['title']}' to The Great Archive."
    else:
        agent.artifacts.append(manuscript)
        summary = f"culture     -> {agent.name:<8} | wrote '{manuscript['title']}' containing {len(top_beliefs)} insights."

    agent.update_needs(fatigue_delta=0.15, energy_delta=-0.10)
    agent.update_emotions(joy_delta=0.20, calm_delta=0.10) # Author's pride
    handler._record_agent_event(
        agent=agent,
        event_type="action_write",
        location=current_location,
        emotional_intensity=0.6,
        summary=summary,
        decision=decision,
        metadata_extra={
            "book_id": book_id,
            "beliefs_count": len(top_beliefs),
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary
