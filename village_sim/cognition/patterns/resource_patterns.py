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


class ResourceLoopPattern:
    name = "resource_loop_pattern"

    def match(self, context: ReflectionContext) -> list[PatternFinding]:
        events = sorted(context.recent_events, key=lambda event: event.tick)
        gather_events = [
            event
            for event in events
            if event.event_type == "action_gather"
            and str(event.metadata.get("resource_type")) == "food"
            and int(event.metadata.get("amount", 0)) >= 3
        ]
        if not gather_events:
            return []

        eat_events = [
            event
            for event in events
            if event.event_type == "action_eat"
            and float(event.metadata.get("outcome_score", 0.0)) > 0.20
        ]
        if not eat_events:
            return []

        abundance_by_location = {
            belief.subject: belief.confidence
            for belief in context.beliefs
            if belief.predicate == "has" and belief.object == "abundance"
        }
        scarcity_by_location = {
            belief.subject: belief.confidence
            for belief in context.beliefs
            if belief.predicate == "has" and belief.object == "scarcity"
        }

        loop_groups: dict[str, list[tuple[object, object]]] = defaultdict(list)
        used_eat_indices: set[int] = set()
        for gather_event in gather_events:
            eat_index = next(
                (
                    idx
                    for idx, eat_event in enumerate(eat_events)
                    if idx not in used_eat_indices
                    and eat_event.location == gather_event.location
                    and 0 <= eat_event.tick - gather_event.tick <= 2
                ),
                None,
            )
            if eat_index is None:
                continue
            used_eat_indices.add(eat_index)
            loop_groups[gather_event.location].append(
                (gather_event, eat_events[eat_index])
            )

        findings: list[PatternFinding] = []
        for location, loops in loop_groups.items():
            if not loops:
                continue

            abundance_signal = abundance_by_location.get(location, 0.0)
            scarcity_signal = scarcity_by_location.get(location, 0.0)
            avg_amount = mean(
                int(gather_event.metadata.get("amount", 0))
                for gather_event, _ in loops
            )
            avg_eat_outcome = mean(
                float(eat_event.metadata.get("outcome_score", 0.0))
                for _, eat_event in loops
            )
            derived_abundance = min(
                0.88,
                0.22 + (0.08 * len(loops)) + (0.04 * avg_amount) + (0.28 * avg_eat_outcome),
            )
            confidence = max(abundance_signal, derived_abundance)
            if confidence <= max(0.20, scarcity_signal + 0.05):
                continue

            findings.append(
                PatternFinding(
                    pattern_name=self.name,
                    summary=f"{location} repeatedly turns gathered food into successful recovery",
                    belief_payload={
                        "subject": location,
                        "predicate": "has",
                        "object_value": "abundance",
                        "confidence": confidence,
                    },
                    rule_payload={
                        "rule_text": f"prefer gather at {location} for food",
                        "condition_json": {"location": location},
                        "effect_json": {
                            "prefer_action": "gather",
                            "prefer_location": location,
                        },
                        "confidence": min(0.92, confidence + 0.04),
                        "priority": 3,
                        "specificity_score": 0.72,
                        "origin_type": "reflection",
                        "status": "active",
                    },
                    tags=["resource", "procedural"],
                )
            )
        return findings
