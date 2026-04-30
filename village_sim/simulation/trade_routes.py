from __future__ import annotations
from typing import TYPE_CHECKING, Dict

if TYPE_CHECKING:
    from village_sim.simulation.engine import SimulationEngine


class TradeRouteManager:
    """Phase 53: Manages economic incentives between federation villages."""

    @staticmethod
    def calculate_scarcity(engine: SimulationEngine) -> Dict[str, float]:
        """Calculate resource scarcity scores (0.0 to 1.0) for a village."""
        total_agents = max(1, len([a for a in engine.agents if a.is_alive]))
        scarcity = {}

        # Aggregate inventory
        inventory_pool = {}
        for agent in engine.agents:
            if not agent.is_alive:
                continue
            for item, qty in agent.inventory.items():
                inventory_pool[item] = inventory_pool.get(item, 0) + qty

        # Heuristic: scarcity = 1 / (1 + total_qty / total_agents)
        for item in ["food", "wood", "stone", "coins", "herb"]:
            qty = inventory_pool.get(item, 0)
            avg = qty / total_agents
            scarcity[item] = 1.0 / (1.0 + avg)

        return scarcity

    @staticmethod
    def get_trade_incentive(
        source_scarcity: Dict[str, float], target_scarcity: Dict[str, float]
    ) -> Dict[str, float]:
        """Determine which items are profitable to move from source to target.
        Positive value means target needs it more than source.
        """
        incentives = {}
        for item in source_scarcity:
            # Profit = difference in scarcity
            diff = target_scarcity.get(item, 0.5) - source_scarcity[item]
            if diff > 0.1:
                incentives[item] = diff
        return incentives
