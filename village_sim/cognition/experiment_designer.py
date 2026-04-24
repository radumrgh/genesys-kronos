from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExperimentalDesign:
    """A designed A/B experiment."""

    hypothesis: str
    variable: str
    condition_a: dict[str, Any]
    condition_b: dict[str, Any]
    control_variables: list[str] = field(default_factory=list)
    steps: int = 5
    status: str = "pending"  # pending, running, completed
    results: dict[str, Any] = field(default_factory=dict)


class ExperimentDesigner:
    """Phase 42b: Autonomous Experiment Design.

    When an agent has a hypothesis (from curiosity or analogy),
    the designer constructs an A/B experiment with controlled
    variables, executes it, and compares outcomes.
    """

    def __init__(self) -> None:
        self.designs: list[ExperimentalDesign] = []
        self.max_designs = 10

    def design_from_hypothesis(
        self, hypothesis: str, context: dict[str, Any]
    ) -> ExperimentalDesign | None:
        """Build an experimental design from a hypothesis string."""
        if not hypothesis:
            return None

        # Simple heuristic parsing: "X causes Y" → vary X, measure Y
        variable = self._extract_variable(hypothesis)
        if variable is None:
            return None

        condition_a = {variable: "present", **context}
        condition_b = {variable: "absent", **context}

        design = ExperimentalDesign(
            hypothesis=hypothesis,
            variable=variable,
            condition_a=condition_a,
            condition_b=condition_b,
            control_variables=list(context.keys()),
            steps=5,
        )
        if len(self.designs) >= self.max_designs:
            self.designs.pop(0)
        self.designs.append(design)
        return design

    @staticmethod
    def _extract_variable(hypothesis: str) -> str | None:
        """Naive extraction of the independent variable."""
        hypothesis = hypothesis.lower()
        for keyword in ("causes", "leads to", "increases", "decreases", "affects"):
            if keyword in hypothesis:
                parts = hypothesis.split(keyword)
                if parts:
                    return parts[0].strip().replace(" ", "_")[:30]
        # Fallback: first word
        words = hypothesis.split()
        return words[0] if words else None

    def start_experiment(self, design: ExperimentalDesign) -> None:
        design.status = "running"

    def record_outcome(
        self,
        design: ExperimentalDesign,
        condition: str,
        outcome: dict[str, float],
    ) -> None:
        """Record an outcome for condition A or B."""
        key = f"outcome_{condition}"
        if key not in design.results:
            design.results[key] = []
        design.results[key].append(outcome)

    def compare(self, design: ExperimentalDesign) -> dict[str, Any] | None:
        """Compare A vs B outcomes and return statistical summary."""
        outcomes_a = design.results.get("outcome_a", [])
        outcomes_b = design.results.get("outcome_b", [])
        if not outcomes_a or not outcomes_b:
            return None

        # Average over scalar keys
        def _average(outcomes: list[dict[str, float]]) -> dict[str, float]:
            if not outcomes:
                return {}
            keys = {k for o in outcomes for k in o.keys()}
            return {
                k: sum(o.get(k, 0.0) for o in outcomes) / len(outcomes) for k in keys
            }

        avg_a = _average(outcomes_a)
        avg_b = _average(outcomes_b)
        diffs = {
            k: avg_a.get(k, 0.0) - avg_b.get(k, 0.0) for k in set(avg_a) | set(avg_b)
        }
        return {
            "avg_a": avg_a,
            "avg_b": avg_b,
            "diffs": diffs,
            "n_a": len(outcomes_a),
            "n_b": len(outcomes_b),
            "conclusion": self._draft_conclusion(design.hypothesis, diffs),
        }

    @staticmethod
    def _draft_conclusion(hypothesis: str, diffs: dict[str, float]) -> str:
        max_key = max(diffs, key=lambda k: abs(diffs[k]), default="")
        if not max_key:
            return f"Experiment for '{hypothesis}' found no measurable difference."
        direction = "increases" if diffs[max_key] > 0 else "decreases"
        return (
            f"Experiment suggests {hypothesis.split()[0]} {direction} {max_key} "
            f"(delta={diffs[max_key]:.3f})."
        )

    def complete(self, design: ExperimentalDesign) -> dict[str, Any] | None:
        design.status = "completed"
        return self.compare(design)

    def get_active_designs(self) -> list[ExperimentalDesign]:
        return [d for d in self.designs if d.status in ("pending", "running")]

    def state_dict(self) -> dict[str, Any]:
        return {
            "designs": [
                {
                    "hypothesis": d.hypothesis,
                    "variable": d.variable,
                    "condition_a": d.condition_a,
                    "condition_b": d.condition_b,
                    "control_variables": d.control_variables,
                    "steps": d.steps,
                    "status": d.status,
                    "results": d.results,
                }
                for d in self.designs
            ]
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.designs = []
        for d in state.get("designs", []):
            design = ExperimentalDesign(
                hypothesis=d["hypothesis"],
                variable=d["variable"],
                condition_a=d["condition_a"],
                condition_b=d["condition_b"],
                control_variables=d.get("control_variables", []),
                steps=d.get("steps", 5),
                status=d.get("status", "pending"),
                results=d.get("results", {}),
            )
            self.designs.append(design)
