from __future__ import annotations
from typing import TYPE_CHECKING
from village_sim.simulation.actions.result import Failed
from village_sim.world.models import LocationArea, LocationType, GridPosition

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def handle_build(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """The Elder triggers building a new house using public funds (Level 10)."""
    if agent.role != "elder":
        return Failed(f"{agent.name:<5} build       -> failure        | not the Elder")

    # Costs for a new house
    wood_cost = 20
    if handler.world.public_funds.get("wood", 0) < wood_cost:
        return Failed(f"{agent.name:<5} build       -> failure        | insufficient public wood ({handler.world.public_funds.get('wood', 0)}/{wood_cost})")

    # Find a clear spot for a house
    # Simplified search: look for an empty spot near existing houses
    current_houses = [
        loc
        for loc in handler.world.locations.values()
        if loc.kind == LocationType.HOUSE
    ]
    if not current_houses:
        return Failed(f"{agent.name:<5} build       -> failure        | no base for expansion")

    # Try to find a clear 2x2 area
    new_house_key = f"house_{len(current_houses)}"

    # Procedural placement logic simplified:
    # Just find a random spot and hope it's clear (for the prototype)
    # Ideally, we'd use WorldGenerator's logic but we'll do a quick check here.

    max_x, max_y = handler.world.width - 4, handler.world.height - 4
    for _ in range(20):
        hx, hy = handler.rng.randint(2, max_x), handler.rng.randint(2, max_y)
        # Check if occupied
        is_clear = True
        for loc in handler.world.locations.values():
            for cell in loc.cells:
                if abs(cell.x - hx) < 3 and abs(cell.y - hy) < 3:
                    is_clear = False
                    break
            if not is_clear:
                break

        if is_clear:
            # Construct house
            cells = [
                GridPosition(hx, hy),
                GridPosition(hx + 1, hy),
                GridPosition(hx, hy + 1),
                GridPosition(hx + 1, hy + 1),
            ]
            handler.world.add_location(
                LocationArea(
                    new_house_key,
                    LocationType.HOUSE,
                    f"New House {len(current_houses)}",
                    cells,
                )
            )
            # Update public funds
            handler.world.public_funds["wood"] -= wood_cost

            summary = f"industry    -> {agent.name:<8} | ordered construction of {new_house_key} using public funds."

            handler._record_agent_event(
                agent=agent,
                event_type="action_build",
                location=handler.world.location_key_at(agent.position)
                or agent.home_key,
                emotional_intensity=0.9,
                summary=summary,
                decision=decision,
                metadata_extra={"house_key": new_house_key},
            )
            return summary

    return Failed(f"{agent.name:<5} build       -> failure        | no suitable land found")
