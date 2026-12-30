"""What is worth reading, writing and handing in at the archive."""

from __future__ import annotations

from typing import Any, Collection, Iterable

from village_sim.simulation.coefficients import COEFFICIENTS

WOOD_COST = 3
COIN_COST = COEFFICIENTS["social"].WRITE_COIN_COST
SURE_ENOUGH = 0.6

Claim = tuple[str, str, str]


def _claims(book: dict[str, Any]) -> set[Claim]:
    return {(b["s"], b["p"], b["o"]) for b in book.get("beliefs", [])}


def unread(
    books: Iterable[dict[str, Any]], known: Collection[Claim]
) -> list[dict[str, Any]]:
    """The manuscripts that say something the reader does not already believe."""
    return [
        book
        for book in books
        if book.get("type") == "manuscript"
        and any(claim not in known for claim in _claims(book))
    ]


def unpublished(agent) -> list[dict[str, Any]]:
    """The agent's own manuscripts it still carries."""
    return [
        book
        for book in agent.artifacts
        if book.get("type") == "manuscript" and book["author_id"] == agent.agent_id
    ]


def news_for(archive: Iterable[dict[str, Any]], beliefs: Iterable) -> list:
    """The firm beliefs that no manuscript in the archive records yet."""
    recorded = set().union(*map(_claims, archive))
    return [
        b
        for b in beliefs
        if b.confidence > SURE_ENOUGH
        and (b.subject, b.predicate, b.object) not in recorded
    ]


def can_afford_writing(agent) -> bool:
    return (
        agent.inventory.get("wood", 0) >= WOOD_COST
        and agent.inventory.get("coins", 0) >= COIN_COST
    )


def can_study(agent, archive: list[dict[str, Any]], beliefs: dict[Claim, Any]) -> bool:
    """True if a visit to the archive, or a book in hand, would achieve anything."""
    return bool(
        unread(agent.artifacts, beliefs)
        or unread(archive, beliefs)
        or unpublished(agent)
        or (can_afford_writing(agent) and news_for(archive, beliefs.values()))
    )
