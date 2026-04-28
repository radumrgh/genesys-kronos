from __future__ import annotations
from typing import TYPE_CHECKING
import random

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState


class StrategyManager:
    """Manages agent behavioral strategies and pivots. (Level 4)"""

    @staticmethod
    def evaluate_strategy(agent: AgentState, rng: random.Random):
        """Evaluates if the current strategy is effective or needs adjustment."""
        # Threshold for failure
        FAILURE_THRESHOLD = 0.45

        if agent.plan_success_rate < FAILURE_THRESHOLD:
            # Pivot strategy
            old_strategy = agent.strategy
            available_strategies = ["balanced", "independent", "explorer"]
            if old_strategy in available_strategies:
                available_strategies.remove(old_strategy)

            agent.strategy = rng.choice(available_strategies)
            # Reset success rate to average of existing strategies
            if (
                hasattr(agent, "metacognitive_monitor")
                and agent.metacognitive_monitor
                and agent.metacognitive_monitor.strategies
            ):
                success_rates = [
                    s.success_rate
                    for s in agent.metacognitive_monitor.strategies.values()
                    if hasattr(s, "success_rate")
                ]
                agent.plan_success_rate = (
                    sum(success_rates) / len(success_rates) if success_rates else 0.5
                )
            else:
                agent.plan_success_rate = 0.5

            return f"{agent.name} pivoted from {old_strategy} to {agent.strategy} due to low success rate."

        return None

    @staticmethod
    def apply_strategy_modifiers(agent: AgentState, goal_weights: dict[str, float]):
        """Adjusts goal priorities based on the active strategy."""
        if agent.strategy == "independent":
            goal_weights["socialize"] *= 0.2
            goal_weights["get_food"] *= 1.2
        elif agent.strategy == "explorer":
            goal_weights["explore"] *= 2.0
            goal_weights["socialize"] *= 0.8
        elif agent.strategy == "trader":
            goal_weights["socialize"] *= 1.5

        return goal_weights
