from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExperimentalDesign:
    """A designed A/B or factorial experiment."""

    hypothesis: str
    variables: list[str]  # Tier 2: multi-variable support
    condition_a: dict[str, Any]
    condition_b: dict[str, Any]
    control_variables: list[str] = field(default_factory=list)
    steps: int = 5
    status: str = "pending"  # pending, running, completed
    results: dict[str, Any] = field(default_factory=dict)
    effect_sizes: dict[str, float] = field(default_factory=dict)
    p_values: dict[str, float] = field(default_factory=dict)


class ExperimentDesigner:
    """Phase 42b: Autonomous Experiment Design.

    When an agent has a hypothesis (from curiosity or analogy),
    the designer constructs an A/B or factorial experiment with controlled
    variables, executes it, compares outcomes, and supports replication.
    """

    def __init__(self) -> None:
        self.designs: list[ExperimentalDesign] = []
        self.max_designs = 10
        # Tier 2: Memory of past experiments for replication
        self.completed_results: list[dict[str, Any]] = []
        self.max_memory = 20

    def design_from_hypothesis(
        self, hypothesis: str, context: dict[str, Any]
    ) -> ExperimentalDesign | None:
        """Build an experimental design from a hypothesis string."""
        if not hypothesis:
            return None

        variables = self._extract_variables(hypothesis)
        if not variables:
            return None

        primary = variables[0]
        condition_a = {primary: "present", **context}
        condition_b = {primary: "absent", **context}

        design = ExperimentalDesign(
            hypothesis=hypothesis,
            variables=variables,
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
    def _extract_variables(hypothesis: str) -> list[str]:
        """Extract independent variables from a hypothesis."""
        hypothesis = hypothesis.lower()
        keywords = ("causes", "leads to", "increases", "decreases", "affects", "and")
        variables = []
        for keyword in keywords:
            if keyword in hypothesis:
                parts = hypothesis.split(keyword)
                for part in parts[:-1] if keyword != "and" else parts:
                    var = part.strip().replace(" ", "_")[:30]
                    if var and var not in variables:
                        variables.append(var)
        if not variables:
            words = hypothesis.split()
            if words:
                variables = [words[0]]
        return variables[:3]  # Cap at 3 variables

    def attempt_replication(
        self, original_result: dict[str, Any], context: dict[str, Any]
    ) -> ExperimentalDesign | None:
        """Tier 2: Create a replication experiment from a past result."""
        hyp = original_result.get("hypothesis", "")
        if not hyp:
            return None
        design = self.design_from_hypothesis(hyp, context)
        if design:
            design.status = "pending_replication"
        return design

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
        """Compare A vs B with effect size and Welch t-test."""
        outcomes_a = design.results.get("outcome_a", [])
        outcomes_b = design.results.get("outcome_b", [])
        if not outcomes_a or not outcomes_b:
            return None

        def _average(outcomes: list[dict[str, float]]) -> dict[str, float]:
            if not outcomes:
                return {}
            keys = {k for o in outcomes for k in o.keys()}
            return {
                k: sum(o.get(k, 0.0) for o in outcomes) / len(outcomes) for k in sorted(keys)
            }

        def _std(outcomes: list[dict[str, float]], key: str) -> float:
            vals = [o.get(key, 0.0) for o in outcomes]
            if len(vals) < 2:
                return 0.0
            mean = sum(vals) / len(vals)
            variance = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
            return math.sqrt(variance)

        avg_a = _average(outcomes_a)
        avg_b = _average(outcomes_b)
        diffs = {
            k: avg_a.get(k, 0.0) - avg_b.get(k, 0.0) for k in sorted(set(avg_a) | set(avg_b))
        }

        # Tier 2: Effect size (Cohen's d approximation) and Welch t-test
        for k in diffs:
            std_a = _std(outcomes_a, k)
            std_b = _std(outcomes_b, k)
            n_a, n_b = len(outcomes_a), len(outcomes_b)
            pooled_std = (
                math.sqrt((std_a**2 + std_b**2) / 2) if (std_a + std_b) > 0 else 1e-6
            )
            design.effect_sizes[k] = diffs[k] / pooled_std
            # Welch t-statistic approximation
            se = math.sqrt(std_a**2 / max(1, n_a) + std_b**2 / max(1, n_b))
            design.p_values[k] = (
                0.5
                if se == 0
                else max(0.001, min(0.5, 1.0 - abs(diffs[k]) / (se * 2.0)))
            )

        result = {
            "avg_a": avg_a,
            "avg_b": avg_b,
            "diffs": diffs,
            "n_a": len(outcomes_a),
            "n_b": len(outcomes_b),
            "effect_sizes": dict(design.effect_sizes),
            "p_values": {k: round(v, 4) for k, v in design.p_values.items()},
            "conclusion": self._draft_conclusion(
                design.hypothesis, diffs, design.effect_sizes, design.p_values
            ),
        }
        # Store in memory
        self._remember(result)
        return result

    @staticmethod
    def _draft_conclusion(
        hypothesis: str,
        diffs: dict[str, float],
        effect_sizes: dict[str, float],
        p_values: dict[str, float],
    ) -> str:
        max_key = max(diffs, key=lambda k: abs(diffs[k]), default="")
        if not max_key:
            return f"Experiment for '{hypothesis}' found no measurable difference."
        direction = "increases" if diffs[max_key] > 0 else "decreases"
        es = effect_sizes.get(max_key, 0.0)
        p = p_values.get(max_key, 1.0)
        significance = (
            "significant" if p < 0.05 else "marginal" if p < 0.15 else "no significant"
        )
        return (
            f"{significance} effect: {hypothesis.split()[0]} {direction} {max_key} "
            f"(d={es:.2f}, p~{p:.3f})."
        )

    def complete(self, design: ExperimentalDesign) -> dict[str, Any] | None:
        design.status = "completed"
        return self.compare(design)

    def get_active_designs(self) -> list[ExperimentalDesign]:
        return [
            d
            for d in self.designs
            if d.status in ("pending", "running", "pending_replication")
        ]

    def _remember(self, result: dict[str, Any]) -> None:
        self.completed_results.append(result)
        if len(self.completed_results) > self.max_memory:
            self.completed_results.pop(0)

    def get_replicable_findings(self, p_threshold: float = 0.1) -> list[dict[str, Any]]:
        """Return past results worth replicating."""
        results = []
        for r in self.completed_results:
            p_vals = r.get("p_values", {"": 1.0})
            min_p = min(p_vals.values()) if p_vals else 1.0
            if min_p < p_threshold:
                results.append(r)
        return results

    def state_dict(self) -> dict[str, Any]:
        return {
            "designs": [
                {
                    "hypothesis": d.hypothesis,
                    "variables": d.variables,
                    "condition_a": d.condition_a,
                    "condition_b": d.condition_b,
                    "control_variables": d.control_variables,
                    "steps": d.steps,
                    "status": d.status,
                    "results": d.results,
                    "effect_sizes": d.effect_sizes,
                    "p_values": d.p_values,
                }
                for d in self.designs
            ],
            "completed_results": self.completed_results,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.designs = []
        for d in state.get("designs", []):
            design = ExperimentalDesign(
                hypothesis=d["hypothesis"],
                variables=d.get("variables", [d.get("variable", "")]),
                condition_a=d["condition_a"],
                condition_b=d["condition_b"],
                control_variables=d.get("control_variables", []),
                steps=d.get("steps", 5),
                status=d.get("status", "pending"),
                results=d.get("results", {}),
                effect_sizes=d.get("effect_sizes", {}),
                p_values=d.get("p_values", {}),
            )
            self.designs.append(design)
        self.completed_results = state.get("completed_results", [])
