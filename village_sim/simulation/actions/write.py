from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed
from village_sim.cognition.manuscripts import (
    COIN_COST,
    WOOD_COST,
    news_for,
    unpublished,
)
from village_sim.cognition.corruption import CorruptionEngine

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def _hand_in(
    handler: ActionHandler,
    agent: AgentState,
    decision: ActionProposal,
    state_before: dict[str, float],
) -> str:
    """Leave manuscripts written elsewhere at the archive, for others to read."""
    books = unpublished(agent)
    agent.artifacts = [a for a in agent.artifacts if not any(a is b for b in books)]
    handler.world.shared_manuscripts.extend(books)
    agent.goal = "write"
    summary = (
        f"culture     -> {agent.name:<8} | handed {len(books)} manuscripts "
        "to The Great Archive."
    )
    handler._record_agent_event(
        agent=agent,
        event_type="action_write",
        location="archive",
        emotional_intensity=0.6,
        summary=summary,
        decision=decision,
        metadata_extra={
            "book_ids": [book["id"] for book in books],
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary


def handle_write(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """Agent writes a manuscript containing their top beliefs (Level 7)."""
    state_before = handler._state_snapshot(agent)
    current_location = handler.world.location_key_at(agent.position) or agent.home_key

    at_archive = current_location == "archive"
    if at_archive and unpublished(agent):
        return _hand_in(handler, agent, decision, state_before)

    wood_cost, coin_cost = WOOD_COST, COIN_COST
    if agent.inventory.get("wood", 0) < wood_cost:
        return Failed(f"{agent.name:<5} write       -> failure        | not enough wood")
    if agent.inventory.get("coins", 0) < coin_cost:
        return Failed(f"{agent.name:<5} write       -> failure        | not enough coins (needs {coin_cost})")

    # Extract top 3 beliefs with high confidence
    beliefs = handler.memory_store.list_beliefs(agent.agent_id)
    archive = handler.world.shared_manuscripts if at_archive else []
    top_beliefs = news_for(archive, beliefs)[:3]

    if not top_beliefs:
        return Failed(f"{agent.name:<5} write       -> failure        | nothing significant to write about")

    # Corruption: fraudulently inflate confidence
    is_fraud = CorruptionEngine.should_act_corruptly(agent)
    belief_records = [
        {
            "s": b.subject,
            "p": b.predicate,
            "o": b.object,
            "c": min(1.0, b.confidence + 0.3) if is_fraud else b.confidence,
        }
        for b in top_beliefs
    ]

    # Create Manuscript
    book_id = f"book_{handler.world.tick}_{agent.agent_id[:4]}"
    manuscript = {
        "id": book_id,
        "type": "manuscript",
        "title": f"The Insights of {agent.name}",
        "author_id": agent.agent_id,
        "author_name": agent.name,
        "beliefs": belief_records,
        "created_tick": handler.world.tick,
        "is_fraud": is_fraud,
    }

    # Fraud detection
    detected = False
    if is_fraud:
        detected = CorruptionEngine.detect_fraud_in_manuscript(manuscript, agent)
        if detected:
            agent.detected_corruptions.append(
                f"manuscript_fraud_tick_{handler.world.tick}"
            )
            CorruptionEngine.apply_reputation_penalty(agent, handler.agents)

    # Execution
    agent.inventory["wood"] -= wood_cost
    agent.inventory["coins"] = agent.inventory.get("coins", 0) - coin_cost

    # If at Archive, add to global collection, otherwise keep in inventory
    if at_archive:
        handler.world.shared_manuscripts.append(manuscript)
        summary = f"culture     -> {agent.name:<8} | donated '{manuscript['title']}' to The Great Archive."
    else:
        agent.artifacts.append(manuscript)
        summary = f"culture     -> {agent.name:<8} | wrote '{manuscript['title']}' containing {len(top_beliefs)} insights."

    if is_fraud:
        summary += " (fraudulent)"
    if detected:
        summary += " [DETECTED]"

    agent.update_needs(fatigue_delta=0.15, energy_delta=-0.10)
    agent.update_emotions(joy_delta=0.20, calm_delta=0.10)  # Author's pride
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
            "is_fraud": is_fraud,
            **handler._action_outcome_metadata(agent, state_before, decision),
        },
    )
    return summary
