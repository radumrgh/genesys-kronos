from __future__ import annotations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from village_sim.agents import AgentState


class SelfMonitoringEngine:
    """Self-monitoring - agent evaluates own performance."""

    def __init__(self):
        self.performance_history: list[dict[str, Any]] = []
        self.max_history = 50

    def record_action_result(
        self,
        agent: "AgentState",
        action: str,
        success: bool,
        expected_success: bool,
    ) -> None:
        """Record result of an action for self-evaluation."""
        entry = {
            "action": action,
            "success": success,
            "expected": expected_success,
            "tick": getattr(agent, "age", 0),
            "utility_delta": self._calculate_utility_delta(agent),
        }

        if len(self.performance_history) >= self.max_history:
            self.performance_history.pop(0)
        self.performance_history.append(entry)

    def _calculate_utility_delta(self, agent: "AgentState") -> float:
        """Calculate how agent's utility changed."""
        hunger_change = -0.1 if agent.hunger > 0.5 else 0.05
        energy_change = -0.05 if agent.energy < 0.3 else 0.1
        return hunger_change + energy_change

    def generate_self_commentary(self, agent: "AgentState") -> str | None:
        """Generate inner monologue about own performance."""
        if len(self.performance_history) < 3:
            return None

        recent = self.performance_history[-5:]
        failures = sum(1 for e in recent if not e["success"])
        unexpected = sum(1 for e in recent if e["success"] != e["expected"])

        if failures >= 3:
            return "I'm failing too much. Need to adapt."
        elif unexpected >= 2:
            "Things didn't go as expected. The world is unpredictable."

        successes = sum(1 for e in recent if e["success"])
        if successes >= 4:
            return "I'm doing well. Keep this up."

        return None

    def evaluate_plan_success(
        self, agent: "AgentState", plan_goal: str, achieved: bool
    ) -> float:
        """Evaluate how successful a plan was."""
        if not self.performance_history:
            return 0.5

        recent = self.performance_history[-10:]
        success_rate = sum(1 for e in recent if e["success"]) / len(recent)

        if achieved:
            return min(1.0, success_rate + 0.2)
        else:
            return max(0.0, success_rate - 0.2)

    def get_performance_trend(self) -> str:
        """Get overall performance trend."""
        if len(self.performance_history) < 10:
            return "insufficient_data"

        recent = self.performance_history[-10:]
        successes = sum(1 for e in recent if e["success"])

        if successes >= 7:
            return "improving"
        elif successes >= 4:
            return "stable"
        else:
            return "declining"
