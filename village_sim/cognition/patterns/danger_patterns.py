from __future__ import annotations

from collections import Counter, defaultdict

from village_sim.cognition.patterns.base import PatternFinding, ReflectionContext


class RepeatedDangerPattern:
    name = "repeated_danger"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        danger_locations = Counter(
            event.location
            for event in context.recent_events
            if event.event_type in {"noise_in_forest", "agent_conflict"}
        )
        findings: list[PatternFinding] = []
        for location, count in danger_locations.items():
            if count < 2:
                continue
            confidence = min(0.96, 0.34 + (count * 0.14))
            findings.append(
                PatternFinding(
                    pattern_name=self.name,
                    summary=f"{location} repeatedly appears dangerous",
                    belief_payload={
                        "subject": location,
                        "predicate": "is",
                        "object_value": "dangerous",
                        "confidence": confidence,
                    },
                    rule_payload={
                        "rule_text": f"avoid {location} when fear is elevated",
                        "condition_json": {"location": location, "fear_min": 0.40},
                        "effect_json": {"avoid_location": location, "predicted_risk_bias": -0.25},
                        "confidence": confidence,
                        "priority": 2,
                        "specificity_score": 0.58,
                        "origin_type": "reflection",
                    },
                    tags=["danger"],
                )
            )
        return findings


class FalseAlarmPattern:
    name = "false_alarm"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        false_alarms = Counter()
        for event in context.recent_events:
            if event.event_type != "action_investigate":
                continue
            beliefs = event.metadata.get("observation_beliefs", [])
            if event.metadata.get("stimulus_type") is None or any(" is safe" in str(item) for item in beliefs):
                false_alarms[event.location] += 1

        findings: list[PatternFinding] = []
        for location, count in false_alarms.items():
            if count < 2:
                continue
            confidence = min(0.88, 0.28 + (count * 0.12))
            findings.append(
                PatternFinding(
                    pattern_name=self.name,
                    summary=f"{location} produced repeated false alarms",
                    belief_payload={
                        "subject": location,
                        "predicate": "is",
                        "object_value": "safe",
                        "confidence": confidence,
                    },
                    rule_payload={
                        "rule_text": f"deprioritize investigate at {location} after repeated false alarms",
                        "condition_json": {"location": location, "recent_false_alarms_min": 2},
                        "effect_json": {"avoid_action": "investigate", "information_gain_bias": -0.14},
                        "confidence": confidence,
                        "priority": 1,
                        "specificity_score": 0.64,
                        "origin_type": "reflection",
                    },
                    tags=["danger", "false_alarm"],
                )
            )
        return findings


class NightDangerPattern:
    name = "night_danger"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        by_location: dict[str, dict[str, int]] = defaultdict(lambda: {"night": 0, "day": 0})
        for event in context.recent_events:
            if event.event_type not in {"noise_in_forest", "agent_conflict"}:
                continue
            bucket = "night" if (event.tick % context.day_length < 6 or event.tick % context.day_length >= 18) else "day"
            by_location[event.location][bucket] += 1

        findings: list[PatternFinding] = []
        for location, counts in by_location.items():
            if counts["night"] < 2 or counts["night"] <= counts["day"]:
                continue
            confidence = min(0.90, 0.30 + (counts["night"] * 0.12))
            findings.append(
                PatternFinding(
                    pattern_name=self.name,
                    summary=f"{location} looks substantially more dangerous at night",
                    rule_payload={
                        "rule_text": f"avoid {location} at night",
                        "condition_json": {"location": location, "is_night": True},
                        "effect_json": {"avoid_location": location, "predicted_risk_bias": -0.30},
                        "confidence": confidence,
                        "priority": 3,
                        "specificity_score": 0.84,
                        "origin_type": "reflection",
                    },
                    tags=["danger", "temporal"],
                )
            )
        return findings
