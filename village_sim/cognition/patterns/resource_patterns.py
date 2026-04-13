from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

from village_sim.cognition.patterns.base import PatternFinding, ReflectionContext


class RepeatedSuccessAtLocationPattern:
    name = "repeated_success_at_location"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        action_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
        for event in context.recent_events:
            if event.event_type not in {"action_eat", "action_rest"}:
                continue
            outcome = float(event.metadata.get("outcome_score", 0.0))
            if outcome <= 0.10:
                continue
            action_groups[(event.location, event.event_type)].append(outcome)

        findings: list[PatternFinding] = []
        for (location, event_type), outcomes in action_groups.items():
            if len(outcomes) < 3:
                continue
            action_name = event_type.removeprefix("action_")
            confidence = min(0.92, 0.30 + (mean(outcomes) * 0.80))
            findings.append(
                PatternFinding(
                    pattern_name=self.name,
                    summary=f"{action_name} at {location} repeatedly improves needs",
                    rule_payload={
                        "rule_text": f"prefer {action_name} at {location} when relevant",
                        "condition_json": {"location": location},
                        "effect_json": {"prefer_action": action_name, "prefer_location": location},
                        "confidence": confidence,
                        "priority": 2,
                        "specificity_score": 0.70,
                        "origin_type": "reflection",
                    },
                    tags=["resource", "procedural"],
                )
            )
        return findings


class ScarcityPattern:
    name = "scarcity_pattern"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        shortages = Counter(event.location for event in context.recent_events if event.event_type == "resource_shortage")
        findings: list[PatternFinding] = []
        for location, count in shortages.items():
            if count < 2:
                continue
            confidence = min(0.90, 0.28 + (count * 0.14))
            findings.append(
                PatternFinding(
                    pattern_name=self.name,
                    summary=f"{location} repeatedly enters scarcity",
                    belief_payload={
                        "subject": location,
                        "predicate": "has",
                        "object_value": "scarcity",
                        "confidence": confidence,
                    },
                    rule_payload={
                        "rule_text": f"avoid relying on {location} during scarcity",
                        "condition_json": {"location": location, "scarcity_active": True},
                        "effect_json": {"avoid_location": location, "predicted_risk_bias": -0.12},
                        "confidence": confidence,
                        "priority": 2,
                        "specificity_score": 0.66,
                        "origin_type": "reflection",
                    },
                    tags=["resource"],
                )
            )
        return findings
