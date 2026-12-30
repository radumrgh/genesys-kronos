from __future__ import annotations

from typing import Any


# Did a behaviour occur at least this much in a run? The thresholds are arbitrary
# and the checks are not a score of intelligence or of quality. Counts grow with
# the length of a run, so compare only runs of equal length. To find out whether a
# component helps, use village_sim.simulation.ablation.
BEHAVIOUR_CHECKS: dict[str, tuple[str, float]] = {
    "survival_rate": (">=", 0.90),
    "rule_influence_rate": (">=", 0.15),
    "active_rules": (">=", 12.0),
    "direct_experience_rules_created": (">=", 20.0),
    "context_sensitive_decision_rate": (">=", 0.25),
    "curiosity_precision": (">=", 0.25),
    "goal_churn_rate": ("<=", 0.20),
    "strategy_switches": (">=", 1.0),
    "norm_crystallization_count": (">=", 1.0),
}


def summarize_benchmark_payload(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for scenario_key, scenario_payload in payload.get("scenarios", {}).items():
        mean_metrics = scenario_payload.get("aggregate", {}).get("mean", {})
        checks = build_behaviour_checks(mean_metrics)
        summary[scenario_key] = {
            "stability_score": float(mean_metrics.get("stability_score", 0.0)),
            "survival_rate": float(mean_metrics.get("survival_rate", 0.0)),
            "conflict_rate": float(mean_metrics.get("conflict_rate", 0.0)),
            "false_alarms": float(mean_metrics.get("false_alarms", 0.0)),
            "direct_experience_rules_created": float(
                mean_metrics.get("direct_experience_rules_created", 0.0)
            ),
            "rule_specialization_count": float(
                mean_metrics.get("rule_specialization_count", 0.0)
            ),
            "context_sensitive_decision_rate": float(
                mean_metrics.get("context_sensitive_decision_rate", 0.0)
            ),
            "curiosity_precision": float(mean_metrics.get("curiosity_precision", 0.0)),
            "goal_churn_rate": float(mean_metrics.get("goal_churn_rate", 0.0)),
            "rule_influence_rate": float(mean_metrics.get("rule_influence_rate", 0.0)),
            "rule_reuse_rate": float(mean_metrics.get("rule_reuse_rate", 0.0)),
            "average_plan_success_rate": float(
                mean_metrics.get("average_plan_success_rate", 0.0)
            ),
            "wellbeing": float(mean_metrics.get("wellbeing", 0.0)),
            "births": float(mean_metrics.get("births", 0.0)),
            "behaviour_checks_passed": float(checks["passed"]),
            "strategy_switches": float(mean_metrics.get("strategy_switches", 0.0)),
            "strategy_switch_rate": float(
                mean_metrics.get("strategy_switch_rate", 0.0)
            ),
            "norm_crystallization_count": float(
                mean_metrics.get("norm_crystallization_count", 0.0)
            ),
            "language_drift_tokens": float(
                mean_metrics.get("language_drift_tokens", 0.0)
            ),
            "redstone_patterns_discovered": float(
                mean_metrics.get("redstone_patterns_discovered", 0.0)
            ),
            "metacognitive_calibration_score": float(
                mean_metrics.get("metacognitive_calibration_score", 0.0)
            ),
            "cultural_transmission_count": float(
                mean_metrics.get("cultural_transmission_count", 0.0)
            ),
        }
    return summary


def compare_benchmark_payloads(
    previous_payload: dict[str, Any], current_payload: dict[str, Any]
) -> dict[str, dict[str, float]]:
    previous_summary = summarize_benchmark_payload(previous_payload)
    current_summary = summarize_benchmark_payload(current_payload)
    comparison: dict[str, dict[str, float]] = {}
    for scenario_key, metrics in current_summary.items():
        previous_metrics = previous_summary.get(scenario_key, {})
        comparison[scenario_key] = {
            metric_name: round(
                metric_value - float(previous_metrics.get(metric_name, 0.0)), 4
            )
            for metric_name, metric_value in metrics.items()
        }
    return comparison


def build_behaviour_checks(metrics: dict[str, Any]) -> dict[str, Any]:
    """Compare metrics with BEHAVIOUR_CHECKS. A metric that is absent fails."""
    checks: dict[str, dict[str, Any]] = {}
    for name, (operator, target) in BEHAVIOUR_CHECKS.items():
        actual = metrics.get(name)
        if actual is None:
            passed = False
        else:
            passed = actual >= target if operator == ">=" else actual <= target
        checks[name] = {
            "actual": None if actual is None else round(float(actual), 4),
            "target": target,
            "operator": operator,
            "passed": passed,
        }
    failing = [name for name, check in checks.items() if not check["passed"]]
    return {
        "passed": len(checks) - len(failing),
        "total": len(checks),
        "checks": checks,
        "failing": failing,
    }
