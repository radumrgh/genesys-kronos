from __future__ import annotations

from enum import Enum
from typing import Any


class ProblemType(str, Enum):
    EXPLOITATION = "exploitation"
    EXPLORATION = "exploration"
    SOCIAL_DILEMMA = "social_dilemma"
    RESOURCE_ALLOCATION = "resource_allocation"
    CAUSAL_DISCOVERY = "causal_discovery"
    UNKNOWN = "unknown"


class MetaReasoner:
    """Phase 42c: Meta-Reasoning.

    Recognises problem types and selects reasoning strategies.
    Proposes reasoning architecture as a bid to the Global Workspace.
    """

    STRATEGIES = ["htn", "mbrl", "tom", "causal_experiment", "random"]
    DEFAULT_SUCCESS_RATES: dict[str, float] = {
        "htn": 0.65,
        "mbrl": 0.60,
        "tom": 0.55,
        "causal_experiment": 0.50,
        "random": 0.30,
    }

    def __init__(self) -> None:
        self.problem_history: list[tuple[ProblemType, str, bool]] = []
        self.strategy_success: dict[str, list[bool]] = {s: [] for s in self.STRATEGIES}

    def classify(
        self,
        agent_state: dict[str, float],
        context: dict[str, Any],
    ) -> ProblemType:
        """Classify the current situation into a problem type."""
        hunger = agent_state.get("hunger", 0.0)
        fatigue = agent_state.get("fatigue", 0.0)
        fear = agent_state.get("fear", 0.0)
        curiosity = agent_state.get("curiosity", 0.0)
        nearby_agents = context.get("nearby_agent_count", 0)
        has_hypothesis = context.get("active_hypothesis", False)

        # Survival-critical → exploitation
        if hunger > 0.8 or fatigue > 0.8 or fear > 0.7:
            return ProblemType.EXPLOITATION

        # Social context with multiple agents → social dilemma
        if nearby_agents >= 2 and fear < 0.5:
            return ProblemType.SOCIAL_DILEMMA

        # Active hypothesis and curiosity → causal discovery
        if has_hypothesis and curiosity > 0.5:
            return ProblemType.CAUSAL_DISCOVERY

        # High curiosity, low immediate danger → exploration
        if curiosity > 0.6 and hunger < 0.6 and fatigue < 0.6:
            return ProblemType.EXPLORATION

        # Medium resource pressure → resource allocation
        if hunger > 0.5 or fatigue > 0.5:
            return ProblemType.RESOURCE_ALLOCATION

        return ProblemType.UNKNOWN

    def select_strategy(self, problem_type: ProblemType) -> str:
        """Select the best strategy for a problem type based on history."""
        # Compute empirical success rates
        empirical: dict[str, float] = {}
        for strategy, outcomes in self.strategy_success.items():
            if outcomes:
                empirical[strategy] = sum(outcomes) / len(outcomes)
            else:
                empirical[strategy] = self.DEFAULT_SUCCESS_RATES[strategy]

        # Map problem types to preferred strategies
        preferences: dict[ProblemType, list[str]] = {
            ProblemType.EXPLOITATION: ["htn", "mbrl", "random"],
            ProblemType.EXPLORATION: ["mbrl", "htn", "causal_experiment"],
            ProblemType.SOCIAL_DILEMMA: ["tom", "htn", "random"],
            ProblemType.RESOURCE_ALLOCATION: ["htn", "mbrl", "random"],
            ProblemType.CAUSAL_DISCOVERY: ["causal_experiment", "mbrl", "htn"],
            ProblemType.UNKNOWN: ["htn", "mbrl", "random"],
        }

        ranked = preferences.get(problem_type, ["htn"])
        best = max(ranked, key=lambda s: empirical.get(s, 0.0))
        return best

    def record_outcome(self, strategy: str, success: bool) -> None:
        self.strategy_success.setdefault(strategy, [])
        self.strategy_success[strategy].append(success)
        if len(self.strategy_success[strategy]) > 100:
            self.strategy_success[strategy].pop(0)

    def assess_confidence(self, strategy: str) -> float:
        """Self-assessment: 'For this strategy, my success rate is X'."""
        outcomes = self.strategy_success.get(strategy, [])
        if not outcomes:
            return self.DEFAULT_SUCCESS_RATES[strategy]
        return sum(outcomes) / len(outcomes)

    def make_bid(
        self,
        agent_state: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Produce a bid dict for the Global Workspace."""
        problem = self.classify(agent_state, context)
        strategy = self.select_strategy(problem)
        confidence = self.assess_confidence(strategy)
        return {
            "module_name": "meta_reasoner",
            "proposed_action": f"use_{strategy}",
            "confidence": confidence,
            "utility_estimate": confidence,
            "urgency": 0.4,
            "metadata": {
                "problem_type": problem.value,
                "recommended_strategy": strategy,
            },
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "problem_history": [(p.value, s, o) for p, s, o in self.problem_history],
            "strategy_success": {k: list(v) for k, v in self.strategy_success.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.problem_history = [
            (ProblemType(p), s, o) for p, s, o in state.get("problem_history", [])
        ]
        self.strategy_success = {
            k: list(v) for k, v in state.get("strategy_success", {}).items()
        }
