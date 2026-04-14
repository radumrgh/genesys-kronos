from __future__ import annotations
from typing import TYPE_CHECKING, Any
from collections import defaultdict
import random

if TYPE_CHECKING:
    from village_sim.agents import AgentState


class CounterfactualScenario:
    """Represents a 'what if' scenario."""

    def __init__(
        self, original_action: str, imagined_action: str, imagined_outcome: str
    ):
        self.original_action = original_action
        self.imagined_action = imagined_action
        self.imagined_outcome = imagined_outcome
        self.relevance_score = 0.5

    def evaluate_regret(self, actual_outcome: str, imagined_outcome: str) -> float:
        """Calculate regret - how much better the alternative would have been."""
        if imagined_outcome == "better":
            return 0.7
        elif imagined_outcome == "worse":
            return -0.3
        return 0.0


class CounterfactualEngine:
    """Counterfactual thinking - simulate 'what if' scenarios."""

    def __init__(self):
        self.scenarios: list[CounterfactualScenario] = []
        self.action_outcomes: dict[str, list[str]] = defaultdict(list)
        self.max_scenarios = 20

    def record_outcome(self, action: str, outcome: str) -> None:
        """Record action outcome for future counterfactual generation."""
        self.action_outcomes[action].append(outcome)
        if len(self.action_outcomes[action]) > 20:
            self.action_outcomes[action] = self.action_outcomes[action][-20:]

    def generate_counterfactual(
        self, agent: "AgentState", actual_action: str, actual_outcome: str
    ) -> str | None:
        """Generate a 'what if' thought."""
        alternatives = self._find_alternatives(actual_action)
        if not alternatives:
            return None

        imagined = random.choice(alternatives)
        scenario = CounterfactualScenario(
            original_action=actual_action,
            imagined_action=imagined,
            imagined_outcome=self._predict_outcome(imagined),
        )

        regret = scenario.evaluate_regret(actual_outcome, scenario.imagined_outcome)

        if regret > 0.3:
            agent.inner_monologue.append(
                f"What if I had {imagined} instead of {actual_action}?"
            )

        if len(self.scenarios) >= self.max_scenarios:
            self.scenarios.pop(0)
        self.scenarios.append(scenario)

        return scenario.imagined_action

    def _find_alternatives(self, action: str) -> list[str]:
        """Find alternative actions."""
        action_verb = action.split()[0] if action else ""

        alternatives_map = {
            "gather": ["hunt", "explore", "rest"],
            "rest": ["work", "socialize", "explore"],
            "trade": ["steal", "gather", "work"],
            "work": ["gather", "rest", "explore"],
            "explore": ["gather", "rest", "hunt"],
            "hunt": ["gather", "rest", "explore"],
            "build": ["gather", "trade", "rest"],
        }

        return alternatives_map.get(action_verb, ["rest", "gather", "explore"])

    def _predict_outcome(self, action: str) -> str:
        """Predict outcome for an action based on history."""
        if action in self.action_outcomes:
            outcomes = self.action_outcomes[action]
            if outcomes:
                return random.choice(outcomes)

        positive_actions = {"gather", "trade", "work", "build", "hunt"}
        return "better" if action in positive_actions else "worse"

    def learn_from_regret(self, agent: "AgentState") -> None:
        """Generate learnings from counterfactual scenarios."""
        if not self.scenarios:
            return

        recent = self.scenarios[-5:]
        avg_regret = sum(
            s.evaluate_regret(s.original_action, s.imagined_outcome) for s in recent
        ) / len(recent)

        if avg_regret > 0.4:
            agent.inner_monologue.append(
                "I should try different approaches more often."
            )
        elif avg_regret < -0.2:
            agent.inner_monologue.append(
                "My current strategy seems good - don't change."
            )
