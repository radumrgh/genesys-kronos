from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from village_sim.agents import AgentState


@dataclass
class Hypothesis:
    """An agent's hypothesis about the world."""

    id: str
    statement: str
    subject: str
    predicate: str
    object_value: str
    confidence: float = 0.5
    test_cost: float = 0.1
    evidence: list = field(default_factory=list)
    rejected: bool = False
    confirmed: bool = False


@dataclass
class CuriosityAction:
    """An action chosen to test a hypothesis."""

    hypothesis_id: str
    action_type: str
    target: str
    expected_outcome: str
    information_gain: float


class CuriosityEngine:
    """Level 5.5: Curiosity-Driven Hypothesis Testing for Proto-AGI.

    Agents don't just react - they form hypotheses and actively test them.
    """

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def form_hypothesis(
        self,
        agent: "AgentState",
        observation: str,
        subject: str,
        predicate: str,
        object_value: str,
    ) -> Hypothesis:
        """Form a new hypothesis from observation."""
        h_id = f"hyp_{subject[:3]}_{predicate[:2]}_{object_value[:3]}_{agent.world.tick if hasattr(agent, 'world') else 'x'}"

        confidence = agent.curiosity * 0.5
        test_cost = self._estimate_test_cost(predicate, object_value)

        return Hypothesis(
            id=h_id,
            statement=observation,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            confidence=confidence,
            test_cost=test_cost,
        )

    def _estimate_test_cost(self, predicate: str, object_value: str) -> float:
        """Estimate energy cost to test a hypothesis."""
        if predicate == "is":
            if object_value in {"dangerous", "safe"}:
                return 0.15
            return 0.08
        if predicate == "causes":
            return 0.20
        return 0.10

    def choose_test_action(
        self, agent: "AgentState", hypothesis: Hypothesis, possible_actions: list
    ) -> Optional[CuriosityAction]:
        """Choose action to test the hypothesis."""
        if agent.energy < hypothesis.test_cost:
            return None

        information_gain = self._calculate_information_gain(hypothesis, agent)

        if information_gain < 0.1:
            return None

        best_action = None
        best_gain = 0.0

        for action in possible_actions:
            if not action.get("viable", True):
                continue
            gain = self._expected_information_from_action(action, hypothesis, agent)
            gain += float(action.get("information_bonus", 0.0))
            if gain > best_gain:
                best_gain = gain
                best_action = action

        if best_action and best_gain > 0.1:
            return CuriosityAction(
                hypothesis_id=hypothesis.id,
                action_type=best_action.get("action_type", "investigate"),
                target=best_action.get("target", ""),
                expected_outcome=hypothesis.object_value,
                information_gain=best_gain,
            )

        return None

    def _calculate_information_gain(
        self, hypothesis: Hypothesis, agent: "AgentState"
    ) -> float:
        """Calculate potential information gain from testing hypothesis."""
        belief_key = (hypothesis.subject, hypothesis.predicate, hypothesis.object_value)

        current_confidence = hypothesis.confidence
        if hasattr(agent, "mental_models") and agent.mental_models:
            for mm_id, mm_data in agent.mental_models.items():
                if "beliefs" in mm_data:
                    belief = mm_data["beliefs"].get(belief_key)
                    if belief is not None:
                        current_confidence = belief
                        break
            if current_confidence == hypothesis.confidence and hasattr(
                agent, "lexicon"
            ):
                token = f"tok-{hypothesis.subject[:4]}-{hypothesis.predicate[:3]}"
                if token in agent.lexicon:
                    current_confidence = 0.6

        max_uncertainty = 0.8
        uncertainty = min(max_uncertainty, 1.0 - current_confidence)
        value = uncertainty * agent.curiosity

        return value

    def _expected_information_from_action(
        self, action: dict, hypothesis: Hypothesis, agent: "AgentState"
    ) -> float:
        """Estimate information gain from performing action."""
        action_type = action.get("action_type", "")

        if action_type == "investigate":
            return hypothesis.confidence * agent.curiosity * 0.8

        if action_type == "gather":
            if hypothesis.object_value in {"food", "wood", "water"}:
                return 0.15 * agent.curiosity

        if action_type == "talk":
            return 0.10 * agent.curiosity

        if action_type == "move":
            return 0.05 * agent.curiosity

        return 0.0

    def evaluate_test_outcome(
        self, agent: "AgentState", hypothesis: Hypothesis, observed_outcome: str
    ) -> float:
        """Evaluate if test confirmed or rejected hypothesis."""
        if observed_outcome == hypothesis.object_value:
            hypothesis.confirmed = True
            hypothesis.confidence = min(0.95, hypothesis.confidence + 0.2)
            return hypothesis.confidence
        else:
            hypothesis.rejected = True
            hypothesis.confidence = max(0.05, hypothesis.confidence - 0.25)
            return -hypothesis.confidence

    def should_continue_testing(
        self, agent: "AgentState", hypothesis: Hypothesis
    ) -> bool:
        """Determine if agent should continue testing this hypothesis."""
        if agent.energy < 0.15:
            return False

        if hypothesis.confirmed or hypothesis.rejected:
            return False

        if len(hypothesis.evidence) > 3:
            return False

        return agent.curiosity > 0.3

    def prioritize_hypotheses(
        self, agent: "AgentState", hypotheses: list[Hypothesis]
    ) -> list[Hypothesis]:
        """Prioritize hypotheses by expected information gain."""
        if not hypotheses:
            return []

        for h in hypotheses:
            h.confidence = self._calculate_information_gain(h, agent)

        return sorted(hypotheses, key=lambda h: h.confidence, reverse=True)


class InformationValueCalculator:
    """Calculates the value of information."""

    @staticmethod
    def value_of_information(
        current_confidence: float, potential_outcomes: dict[str, float]
    ) -> float:
        """Calculate expected value of gaining information."""
        if current_confidence > 0.8:
            return 0.1

        entropy = 0.0
        for outcome, prob in potential_outcomes.items():
            if prob > 0:
                entropy -= prob * (prob**0.5)

        return (1.0 - current_confidence) * (1.0 + entropy)

    @staticmethod
    def unknown_versus_known_wrong(has_belief: bool, belief_correct: bool) -> float:
        """Value comparison: unknown > known_wrong > known_right."""
        if not has_belief:
            return 1.0

        if not belief_correct:
            return 0.5

        return 0.2

    @staticmethod
    def novelty_bonus(existing_confidence: float, evidence_count: int) -> float:
        """Bonus for novel information."""
        if existing_confidence < 0.3 and evidence_count > 2:
            return 0.3

        if existing_confidence < 0.5 and evidence_count > 1:
            return 0.15

        return 0.0
