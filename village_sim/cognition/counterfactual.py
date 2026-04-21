from __future__ import annotations
from typing import TYPE_CHECKING, Any, Optional
from collections import defaultdict
import random

if TYPE_CHECKING:
    from village_sim.agents import AgentState


class CounterfactualEngine:
    """Counterfactual thinking - simulate 'what if' scenarios to learn from regret."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.scenarios: list[dict[str, Any]] = []
        self.max_scenarios = 50

    def analyze_failure(
        self, 
        agent: "AgentState", 
        actual_action: str, 
        actual_score: float, 
        state_before: dict[str, float],
        alternatives: list[dict[str, Any]]
    ) -> Optional[str]:
        """Analyze a failure and suggest what might have been better."""
        if actual_score >= 0.05:
            return None # Not a failure

        # Find if any alternative would have had a better predicted outcome
        # (This is a simplification: we use the utility score as a proxy for outcome)
        best_alt = None
        best_alt_score = -999.0

        for alt in alternatives:
            if alt["action_type"] == actual_action:
                continue
            
            score = alt.get("score", 0.0)
            if score > best_alt_score:
                best_alt_score = score
                best_alt = alt

        if best_alt and best_alt_score > actual_score + 0.15:
            regret = best_alt_score - actual_score
            alt_action = best_alt["action_type"]
            
            # Record the regret
            scenario = {
                "tick": agent.world.tick if hasattr(agent, "world") else 0,
                "actual": actual_action,
                "better_alt": alt_action,
                "regret": regret,
                "dominant_need": agent.dominant_need()
            }
            self.scenarios.append(scenario)
            if len(self.scenarios) > self.max_scenarios:
                self.scenarios.pop(0)

            thought = f"If I had chosen {alt_action} instead of {actual_action}, my situation might be better. (Regret: {regret:.2f})"
            return thought

        return None

    def get_bias_for_action(self, agent: "AgentState", action_type: str) -> float:
        """Returns a bias based on learned counterfactuals."""
        # Level 10: Learn from past regret
        recent = [s for s in self.scenarios if s.get("dominant_need") == agent.dominant_need()]
        if not recent:
            return 0.0

        bias = 0.0
        for s in recent[-10:]:
            if s["better_alt"] == action_type:
                bias += 0.05 * s["regret"]
            if s["actual"] == action_type:
                bias -= 0.03 * s["regret"]
        
        return round(bias, 4)
