from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

from village_sim.cognition.patterns.base import PatternFinding, ReflectionContext


class SocialGainPattern:
    name = "social_gain"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        gains: dict[str, list[float]] = defaultdict(list)
        for event in context.recent_events:
            if event.event_type != "action_talk":
                continue
            for participant in event.agents_involved:
                if participant != context.agent_id:
                    gains[participant].append(float(event.metadata.get("outcome_score", 0.0)))

        findings: list[PatternFinding] = []
        for target_agent_id, outcomes in gains.items():
            if len(outcomes) < 2 or mean(outcomes) <= 0.08:
                continue
            confidence = min(0.90, 0.28 + mean(outcomes) * 0.90)
            findings.append(
                PatternFinding(
                    pattern_name=self.name,
                    summary=f"talking with {target_agent_id} often produces good outcomes",
                    belief_payload={
                        "subject": target_agent_id,
                        "predicate": "is",
                        "object_value": "trustworthy",
                        "confidence": confidence,
                    },
                    rule_payload={
                        "rule_text": f"seek {target_agent_id} for stabilizing conversation",
                        "condition_json": {"target_agent_id": target_agent_id, "calm_below": 0.60},
                        "effect_json": {"prefer_talk_with": target_agent_id, "social_bias": 0.18},
                        "confidence": confidence,
                        "priority": 2,
                        "specificity_score": 0.74,
                        "origin_type": "reflection",
                    },
                    tags=["social"],
                )
            )
        return findings


class UnreliableSourcePattern:
    name = "unreliable_source"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        rumors_from: Counter[str] = Counter()
        negative_outcomes: Counter[str] = Counter()
        for event in context.recent_events:
            if event.event_type != "action_talk":
                continue
            rumors_shared = str(event.metadata.get("rumors_shared", ""))
            if "->" not in rumors_shared:
                continue
            for participant in event.agents_involved:
                if participant == context.agent_id:
                    continue
                rumors_from[participant] += 1
                if float(event.metadata.get("outcome_score", 0.0)) < -0.05:
                    negative_outcomes[participant] += 1

        findings: list[PatternFinding] = []
        for source_agent_id, shared_count in rumors_from.items():
            if shared_count < 2 or negative_outcomes[source_agent_id] < shared_count:
                continue
            confidence = min(0.82, 0.24 + (negative_outcomes[source_agent_id] * 0.12))
            findings.append(
                PatternFinding(
                    pattern_name=self.name,
                    summary=f"rumors from {source_agent_id} often correlate with poor outcomes",
                    belief_payload={
                        "subject": source_agent_id,
                        "predicate": "is",
                        "object_value": "untrustworthy",
                        "confidence": confidence,
                    },
                    rule_payload={
                        "rule_text": f"discount rumors from {source_agent_id}",
                        "condition_json": {"target_agent_id": source_agent_id},
                        "effect_json": {"trust_weight_modifier": -0.15},
                        "confidence": confidence,
                        "priority": 2,
                        "specificity_score": 0.72,
                        "origin_type": "social_inference",
                    },
                    tags=["social", "source"],
                )
            )
        return findings
