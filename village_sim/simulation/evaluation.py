from __future__ import annotations

from typing import Any


def summarize_benchmark_payload(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for scenario_key, scenario_payload in payload.get("scenarios", {}).items():
        mean_metrics = scenario_payload.get("aggregate", {}).get("mean", {})
        summary[scenario_key] = {
            "stability_score": float(mean_metrics.get("stability_score", 0.0)),
            "survival_rate": float(mean_metrics.get("survival_rate", 0.0)),
            "conflict_rate": float(mean_metrics.get("conflict_rate", 0.0)),
            "false_alarms": float(mean_metrics.get("false_alarms", 0.0)),
            "direct_experience_rules_created": float(mean_metrics.get("direct_experience_rules_created", 0.0)),
            "rule_specialization_count": float(mean_metrics.get("rule_specialization_count", 0.0)),
            "context_sensitive_decision_rate": float(mean_metrics.get("context_sensitive_decision_rate", 0.0)),
        }
    return summary


def compare_benchmark_payloads(previous_payload: dict[str, Any], current_payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    previous_summary = summarize_benchmark_payload(previous_payload)
    current_summary = summarize_benchmark_payload(current_payload)
    comparison: dict[str, dict[str, float]] = {}
    for scenario_key, metrics in current_summary.items():
        previous_metrics = previous_summary.get(scenario_key, {})
        comparison[scenario_key] = {
            metric_name: round(metric_value - float(previous_metrics.get(metric_name, 0.0)), 4)
            for metric_name, metric_value in metrics.items()
        }
    return comparison
