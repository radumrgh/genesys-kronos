from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import LabelEncoder

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.simulation.action_handler import ActionHandler


ACTION_ENCODER = LabelEncoder().fit(
    [
        "move",
        "gather",
        "talk",
        "eat",
        "rest",
        "trade",
        "write",
        "read",
        "reproduce",
        "investigate",
    ]
)
TRAIT_NAMES = ["hunger", "fatigue", "fear", "curiosity", "social", "altruism", "calm"]

FEATURE_DIM = 10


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

    Uses real ML (SGDClassifier) for inverse learning.
    Predicts which traits should adjust based on context.
    """

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self._clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=0.01,
            learning_rate="constant",
            eta0=0.1,
            random_state=None,
            warm_start=True,
        )
        self._trained = False
        self._fit_buffer_x: list[np.ndarray] = []
        self._fit_buffer_y: list[int] = []

    def _context_to_features(
        self, agent: "AgentState", outcome: "ContextOutcome"
    ) -> np.ndarray:
        """Convert context to feature vector for ML."""
        action_enc = (
            ACTION_ENCODER.transform([outcome.action_type])[0]
            if outcome.action_type in ACTION_ENCODER.classes_
            else 0
        )

        weights = [agent.genetic_weights.get(t, 1.0) for t in TRAIT_NAMES]
        while len(weights) < len(TRAIT_NAMES):
            weights.append(1.0)

        features = np.array(
            [
                action_enc / 10.0,
                outcome.primary_need_before,
                outcome.energy_before,
                agent.hunger,
                agent.fatigue,
                agent.energy,
                agent.curiosity,
                agent.calm,
                weights[0],
                weights[1],
            ],
            dtype=np.float32,
        )

        return features

    def record_experience(self, agent: "AgentState", outcome: "ContextOutcome") -> None:
        """Record context for later batch training."""
        features = self._context_to_features(agent, outcome)
        self._fit_buffer_x.append(features)
        self._fit_buffer_y.append(1 if outcome.success_score > 0.5 else 0)

        if len(self._fit_buffer_x) >= 32 and not self._trained:
            self._retrain()

    def _retrain(self) -> None:
        """Retrain classifier on buffered experiences."""
        if len(self._fit_buffer_x) < 8:
            return

        X = np.array(self._fit_buffer_x[-200:])
        y = np.array(self._fit_buffer_y[-200:])

        if len(np.unique(y)) < 2:
            return

        try:
            self._clf.partial_fit(X, y, classes=[0, 1])
            self._trained = True
        except Exception:
            pass

        self._fit_buffer_x = self._fit_buffer_x[-100:]
        self._fit_buffer_y = self._fit_buffer_y[-100:]

    def compute_inverse_weight_adjustment(
        self, agent: "AgentState", outcome: "ContextOutcome"
    ) -> dict[str, float]:
        """ML-driven inverse learning: predict which traits need adjustment."""
        if not self._trained:
            return self._heuristic_fallback(outcome)

        features = self._context_to_features(agent, outcome).reshape(1, -1)

        try:
            pred = self._clf.predict(features)[0]
            probabilities = self._clf.predict_proba(features)[0]
            confidence = max(probabilities) if len(probabilities) > 1 else 0.5
        except Exception:
            return self._heuristic_fallback(outcome)

        adjustments = {}

        if pred == 0 and confidence > 0.6:
            if outcome.action_type == "move":
                adjustments["fatigue"] = 0.12 * confidence
                adjustments["fear"] = 0.08 * confidence
            elif outcome.action_type == "gather":
                adjustments["hunger"] = 0.15 * confidence
            elif outcome.action_type == "talk":
                adjustments["social"] = -0.08 * confidence
                adjustments["curiosity"] = 0.05 * confidence

        return adjustments

    def _heuristic_fallback(self, outcome: "ContextOutcome") -> dict[str, float]:
        """Fallback when ML not available."""
        adjustments = {}

        if outcome.success_score < 0.3:
            if outcome.action_type == "move":
                adjustments["fatigue"] = 0.15
                adjustments["fear"] = 0.10
            elif outcome.action_type == "gather":
                adjustments["hunger"] = 0.20
            elif outcome.action_type == "talk":
                adjustments["social"] = -0.10
                adjustments["curiosity"] = 0.05

        elif outcome.success_score > 0.7:
            if outcome.action_type == "eat":
                adjustments["hunger"] = -0.08
            elif outcome.action_type == "rest":
                adjustments["fatigue"] = -0.08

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
