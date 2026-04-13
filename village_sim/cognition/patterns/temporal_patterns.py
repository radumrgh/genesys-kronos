from __future__ import annotations

from collections import defaultdict

from village_sim.cognition.patterns.base import PatternFinding, ReflectionContext


class TimeWindowPattern:
    name = "time_window"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        tension_by_location: dict[tuple[str, str], int] = defaultdict(int)
        for event in context.recent_events:
            if event.event_type not in {"agent_conflict", "resource_shortage"}:
                continue
            bucket = "night" if (event.tick % context.day_length < 6 or event.tick % context.day_length >= 18) else "day"
            tension_by_location[(event.location, bucket)] += 1

        findings: list[PatternFinding] = []
        for (location, bucket), count in tension_by_location.items():
            if count < 2:
                continue
            if bucket == "night":
                findings.append(
                    PatternFinding(
                        pattern_name=self.name,
                        summary=f"{location} gets riskier at night",
                        rule_payload={
                            "rule_text": f"avoid {location} when night tension rises",
                            "condition_json": {"location": location, "is_night": True},
                            "effect_json": {"avoid_location": location, "predicted_risk_bias": -0.18},
                            "confidence": min(0.84, 0.26 + (count * 0.10)),
                            "priority": 2,
                            "specificity_score": 0.78,
                            "origin_type": "reflection",
                        },
                        tags=["temporal"],
                    )
                )
        return findings


class FatigueFailurePattern:
    name = "fatigue_failure"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        failing_investigations = 0
        for event in context.recent_events:
            if event.event_type != "action_investigate":
                continue
            if float(event.metadata.get("state_before", {}).get("fatigue", 0.0)) < 0.60:
                continue
            if float(event.metadata.get("outcome_score", 0.0)) >= 0.0:
                continue
            failing_investigations += 1

        if failing_investigations < 2:
            return []

        confidence = min(0.88, 0.30 + (failing_investigations * 0.12))
        return [
            PatternFinding(
                pattern_name=self.name,
                summary="investigating while exhausted repeatedly fails",
                rule_payload={
                    "rule_text": "avoid investigate when fatigued",
                    "condition_json": {"fatigue_min": 0.60},
                    "effect_json": {"avoid_action": "investigate", "predicted_risk_bias": -0.16, "information_gain_bias": -0.08},
                    "confidence": confidence,
                    "priority": 3,
                    "specificity_score": 0.76,
                    "origin_type": "reflection",
                },
                tags=["temporal", "procedural"],
            )
        ]
