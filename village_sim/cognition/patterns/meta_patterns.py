from __future__ import annotations

from collections import Counter

from village_sim.cognition.patterns.base import PatternFinding, ReflectionContext


class RuleFailurePattern:
    name = "rule_failure"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        findings: list[PatternFinding] = []
        for rule in context.rules:
            if rule.failure_count < 2 or "avoid" not in rule.rule_text:
                continue
            night_failures = sum(
                1
                for item in rule.failure_contexts_json
                if bool(item.get("is_night")) or str(item.get("reason", "")).endswith("night")
            )
            if night_failures < 2:
                continue
            location = rule.condition_json.get("location") or rule.effect_json.get("avoid_location")
            if location is None:
                continue
            findings.append(
                PatternFinding(
                    pattern_name=self.name,
                    summary=f"{rule.rule_text} appears too general and should specialize for night",
                    rule_payload={
                        "rule_text": f"avoid {location} at night",
                        "condition_json": {"location": location, "is_night": True},
                        "effect_json": dict(rule.effect_json),
                        "confidence": max(0.30, rule.confidence - 0.05),
                        "priority": max(1, rule.priority + 1),
                        "specificity_score": max(rule.specificity_score, 0.85),
                        "origin_type": "reflection",
                        "parent_rule_id": rule.rule_id,
                    },
                    rule_update_payload={
                        "target_rule_text": rule.rule_text,
                        "status": "deprecated",
                        "confidence": max(0.12, rule.confidence - 0.10),
                        "last_failure_at": context.current_tick,
                    },
                    tags=["meta", "specialization"],
                )
            )
        return findings


class OvergeneralizationPattern:
    name = "overgeneralization"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        findings: list[PatternFinding] = []
        for rule in context.rules:
            if rule.failure_count < 3 or rule.success_count < 1:
                continue
            location_counts = Counter(item.get("location") for item in rule.failure_contexts_json if item.get("location"))
            if not location_counts:
                continue
            location, count = location_counts.most_common(1)[0]
            if count < 2 or location is None:
                continue
            findings.append(
                PatternFinding(
                    pattern_name=self.name,
                    summary=f"{rule.rule_text} fails mostly around {location} and should narrow scope",
                    rule_payload={
                        "rule_text": f"{rule.rule_text} specifically near {location}",
                        "condition_json": {**rule.condition_json, "location": location},
                        "effect_json": dict(rule.effect_json),
                        "confidence": max(0.28, rule.confidence - 0.02),
                        "priority": max(1, rule.priority + 1),
                        "specificity_score": max(rule.specificity_score, 0.82),
                        "origin_type": "reflection",
                        "parent_rule_id": rule.rule_id,
                    },
                    tags=["meta", "specialization"],
                )
            )
        return findings
