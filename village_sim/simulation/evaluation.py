from __future__ import annotations

from typing import Any


PROTO_AGI_TARGETS: dict[str, dict[str, float | str]] = {
    "survival_rate": {"target": 0.90, "operator": ">="},
    "rule_influence_rate": {"target": 0.15, "operator": ">="},
    "active_rules": {"target": 12.0, "operator": ">="},
    "direct_experience_rules_created": {"target": 20.0, "operator": ">="},
    "context_sensitive_decision_rate": {"target": 0.25, "operator": ">="},
    "curiosity_precision": {"target": 0.25, "operator": ">="},
    "goal_churn_rate": {"target": 0.20, "operator": "<="},
    # Phase 20-22 targets
    "strategy_switch_rate": {"target": 0.05, "operator": ">="},
    "norm_crystallization_count": {"target": 1.0, "operator": ">="},
    "metacognitive_calibration_score": {"target": 0.50, "operator": ">="},
}


def summarize_benchmark_payload(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for scenario_key, scenario_payload in payload.get("scenarios", {}).items():
        mean_metrics = scenario_payload.get("aggregate", {}).get("mean", {})
        scorecard = build_proto_agi_scorecard(mean_metrics)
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
            "proto_agi_readiness": float(scorecard["readiness_score"]),
            "proto_agi_gates_passed": float(scorecard["gates_passed"]),
            # Phase 20-22 summary metrics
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


def build_proto_agi_scorecard(mean_metrics: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, dict[str, float | str | bool]] = {}
    gates_passed = 0

    for metric_name, target_data in PROTO_AGI_TARGETS.items():
        actual = float(mean_metrics.get(metric_name, 0.0))
        target = float(target_data["target"])
        operator = str(target_data["operator"])
        passed = actual >= target if operator == ">=" else actual <= target
        if passed:
            gates_passed += 1
        checks[metric_name] = {
            "actual": round(actual, 4),
            "target": target,
            "operator": operator,
            "passed": passed,
        }

    gates_total = len(PROTO_AGI_TARGETS)
    readiness_score = gates_passed / max(1, gates_total)
    failing_gates = [
        metric_name
        for metric_name, result in checks.items()
        if not bool(result["passed"])
    ]
    return {
        "gates_passed": gates_passed,
        "gates_total": gates_total,
        "readiness_score": round(readiness_score, 4),
        "checks": checks,
        "failing_gates": failing_gates,
    }
