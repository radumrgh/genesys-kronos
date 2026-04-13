from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.simulation.action_handler import ActionHandler


@dataclass
class ContextOutcome:
    """What was the outcome context when a decision was made."""

    tick: int
    action_type: str
    success_score: float
    primary_need_before: float
    energy_before: float
    location: str


@dataclass
class StrategyEffectiveness:
    """Tracks effectiveness of strategies in different contexts."""

    strategy_name: str
    total_attempts: int = 0
    successful_attempts: int = 0
    context_scores: dict[str, float] = field(default_factory=dict)


class MetaLearningEngine:
    """Level 5.5: Meta-Learning engine for Proto-AGI.

    Implements inverse learning: "what would have helped?"
    Tracks strategy effectiveness by context.
    """

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def compute_inverse_weight_adjustment(
        self, agent: "AgentState", outcome: "ContextOutcome"
    ) -> dict[str, float]:
        """Compute what weight adjustment would have improved the outcome.

        This is the key Proto-AGI capability: learning from failures
        in a targeted way, not random mutation.
        """
        adjustments = {}

        if outcome.success_score < 0.3:
            if outcome.action_type == "move":
                if "fatigue" in agent.genetic_weights:
                    adjustments["fatigue"] = 0.15
                if "fear" in agent.genetic_weights:
                    adjustments["fear"] = 0.10

            elif outcome.action_type == "gather":
                if outcome.primary_need_before > 0.6:
                    adjustments["hunger"] = 0.20

            elif outcome.action_type == "talk":
                if outcome.success_score < 0.1:
                    adjustments["social"] = -0.10
                    adjustments["curiosity"] = 0.05

        elif outcome.success_score > 0.7:
            if outcome.action_type == "eat":
                if outcome.primary_need_before < 0.4:
                    adjustments["hunger"] = -0.08

            elif outcome.action_type == "rest":
                if outcome.energy_before > 0.7:
                    adjustments["fatigue"] = -0.08

        else:
            known_actions = {
                "move",
                "gather",
                "talk",
                "eat",
                "rest",
                "trade",
                "write",
                "read",
                "reproduce",
            }
            if outcome.action_type not in known_actions:
                if outcome.success_score < 0.5:
                    adjustments["curiosity"] = 0.05
                    adjustments["calm"] = -0.02

        return adjustments

    def apply_weight_gradients(
        self,
        agent: "AgentState",
        gradients: dict[str, float],
        learning_rate: float = 0.3,
    ) -> str | None:
        """Apply learned gradients to genetic weights."""
        if not gradients:
            return None

        changes = []
        for trait, gradient in gradients.items():
            if trait in agent.genetic_weights:
                old_val = agent.genetic_weights[trait]
                delta = gradient * learning_rate
                new_val = max(0.1, min(3.0, old_val + delta))
                agent.genetic_weights[trait] = new_val

                if abs(delta) > 0.01:
                    changes.append(f"{trait}: {old_val:.2f}->{new_val:.2f}")

        if changes:
            return f"meta_learned: {', '.join(changes)}"
        return None

    def analyze_outcome_contexts(
        self, agent: "AgentState", outcomes: list[ContextOutcome]
    ) -> dict[str, float]:
        """Analyze what contexts lead to poor outcomes."""
        if len(outcomes) < 3:
            return {}

        context_failures = {}

        for outcome in outcomes:
            if outcome.success_score < 0.3:
                key = f"{outcome.action_type}_{agent.dominant_need()}"
                context_failures[key] = context_failures.get(key, 0) + 1

        return context_failures

    def suggest_context_avoidance(
        self, agent: "AgentState", failure_contexts: dict[str, float]
    ) -> list[str]:
        """Suggest contexts to avoid based on failure patterns."""
        threshold = 2
        return [ctx for ctx, count in failure_contexts.items() if count >= threshold]

    def compute_strategy_effectiveness(
        self, agent: "AgentState", context_key: str
    ) -> float:
        """Compute effectiveness of strategy in a given context."""
        if agent.strategy == "balanced":
            return 0.5

        if not agent.efficiency_history:
            return 0.5

        recent = agent.efficiency_history[-10:]
        return sum(recent) / len(recent) if recent else 0.5

    def should_pivot_strategy(self, agent: "AgentState", current_context: str) -> bool:
        """Determine if strategy should pivot based on effectiveness."""
        effectiveness = self.compute_strategy_effectiveness(agent, current_context)

        if effectiveness < 0.3:
            return True

        if effectiveness > 0.7:
            return False

        return self.rng.random() < 0.15

    def infer_weight_from_success_type(
        self,
        agent: "AgentState",
        action_type: str,
        need_before: float,
        outcome_score: float,
    ) -> Optional[dict[str, float]]:
        """Infer which weight should have been higher based on action success.

        This is the core meta-learning capability.
        """
        if outcome_score > 0.6:
            return None

        inferred = {}

        if action_type == "eat":
            if need_before > 0.5:
                inferred["hunger"] = 0.15
        elif action_type == "gather":
            if need_before > 0.4:
                inferred["hunger"] = 0.10
                inferred["fatigue"] = 0.05
        elif action_type == "rest":
            if need_before > 0.5:
                inferred["fatigue"] = 0.15
        elif action_type == "talk":
            inferred["social"] = 0.10
            inferred["calm"] = 0.05
        elif action_type == "move":
            inferred["fear"] = -0.05
            inferred["curiosity"] = 0.05

        return inferred if inferred else None


class OutcomeTracker:
    """Tracks agent outcomes for meta-learning."""

    def __init__(self) -> None:
        self.outcomes: dict[str, list[ContextOutcome]] = {}

    def record(
        self,
        agent_id: str,
        tick: int,
        action_type: str,
        success_score: float,
        primary_need_before: float,
        energy_before: float,
        location: str,
    ) -> None:
        if agent_id not in self.outcomes:
            self.outcomes[agent_id] = []

        self.outcomes[agent_id].append(
            ContextOutcome(
                tick=tick,
                action_type=action_type,
                success_score=success_score,
                primary_need_before=primary_need_before,
                energy_before=energy_before,
                location=location,
            )
        )

        if len(self.outcomes[agent_id]) > 100:
            self.outcomes[agent_id] = self.outcomes[agent_id][-50:]

    def get_recent_outcomes(
        self, agent_id: str, lookback: int = 20
    ) -> list[ContextOutcome]:
        if agent_id not in self.outcomes:
            return []
        return self.outcomes[agent_id][-lookback:]
