from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from village_sim.agents.models import AgentState
from village_sim.memory.models import (
    RuleCandidateRecord,
    RuleRecord,
    BELIEF_SOURCE_RUMOR,
)
from village_sim.memory.store import MemoryStore


@dataclass
class InductionResult:
    candidates: list[RuleCandidateRecord]
    promoted_rules: list[RuleRecord]


class DirectExperienceRuleInducer:
    def __init__(self, memory_store: MemoryStore, support_threshold: int = 2) -> None:
        self.memory_store = memory_store
        self.support_threshold = support_threshold  # Fix 4: Reduced from 3

    def process_agent(
        self, agent: AgentState, current_tick: int, lookback: int = 24
    ) -> InductionResult:
        # Step 1: Prune old or failing rules
        self.prune_rules(agent, current_tick, lookback)

        # Fix 4: Smaller event window for more responsive induction
        event_window = max(lookback * 2, self.support_threshold * 4, 12)
        recent_events = self.memory_store.recent_events_for_agent(
            agent.agent_id, limit=event_window
        )
        existing_rules = {
            rule.rule_text: rule
            for rule in self.memory_store.list_rules(agent.agent_id, limit=30)
        }

        candidates: list[RuleCandidateRecord] = []
        promoted_rules: list[RuleRecord] = []
        seen_candidate_keys: set[str] = set()

        for builder in (
            self._eat_success_candidate,
            self._rest_success_candidate,
            self._gather_success_candidates,
            self._talk_success_candidates,
            self._danger_signal_candidates,
            self._false_alarm_location_candidates,
            self._investigate_failure_candidate,
        ):
            for payload in self._iter_payloads(builder(agent, recent_events)):
                candidate_key = payload["candidate_key"]
                if candidate_key in seen_candidate_keys:
                    continue
                seen_candidate_keys.add(candidate_key)

                candidate = self.memory_store.upsert_rule_candidate(
                    agent_id=agent.agent_id,
                    candidate_key=candidate_key,
                    rule_text=payload["rule_text"],
                    condition_json=payload["condition_json"],
                    effect_json=payload["effect_json"],
                    confidence=payload["confidence"],
                    origin_type="direct_experience",
                    updated_at=current_tick,
                    support_increment=payload["support_increment"],
                    status="candidate",
                )
                candidates.append(candidate)
                if candidate.support_count < self.support_threshold:
                    continue

                existing = existing_rules.get(candidate.rule_text)
                specificity = self._specificity_score(candidate.condition_json)
                promoted_rule = self.memory_store.upsert_rule(
                    agent_id=agent.agent_id,
                    rule_text=candidate.rule_text,
                    condition_json=candidate.condition_json,
                    effect_json=candidate.effect_json,
                    confidence=max(
                        candidate.confidence,
                        existing.confidence if existing is not None else 0.0,
                    ),
                    last_validated_at=current_tick,
                    status="active",
                    origin_type="direct_experience",
                    priority=4,
                    specificity_score=specificity,
                    supporting_evidence_increment=1,
                )
                promoted_rules.append(promoted_rule)
                existing_rules[promoted_rule.rule_text] = promoted_rule

        return InductionResult(candidates=candidates, promoted_rules=promoted_rules)

    @staticmethod
    def _iter_payloads(payloads: dict | list[dict] | None) -> list[dict]:
        if payloads is None:
            return []
        if isinstance(payloads, list):
            return payloads
        return [payloads]

    @staticmethod
    def _eat_success_candidate(agent: AgentState, events) -> dict | None:
        eat_events = [event for event in events if event.event_type == "action_eat"]
        grouped: dict[str, list] = {}
        for event in eat_events:
            grouped.setdefault(event.location, []).append(event)
        for location, grouped_events in grouped.items():
            if len(grouped_events) < 3:
                continue
            scores = [
                float(event.metadata.get("outcome_score", 0.0))
                for event in grouped_events
            ]
            hunger_before = [
                float(event.metadata.get("state_before", {}).get("hunger", 0.0))
                for event in grouped_events
            ]
            if mean(scores) <= 0.12 or mean(hunger_before) <= 0.55:
                continue
            return {
                "candidate_key": f"eat_success:{location}",
                "rule_text": f"prefer eat at {location} when hungry",
                "condition_json": {
                    "location": location,
                    "hunger_above": round(mean(hunger_before), 2),
                },
                "effect_json": {"prefer_action": "eat", "prefer_location": location},
                "confidence": min(0.92, 0.30 + mean(scores)),
                "support_increment": len(grouped_events),
            }
        return None

    @staticmethod
    def _rest_success_candidate(agent: AgentState, events) -> dict | None:
        rest_events = [event for event in events if event.event_type == "action_rest"]
        grouped: dict[str, list] = {}
        for event in rest_events:
            grouped.setdefault(event.location, []).append(event)
        for location, grouped_events in grouped.items():
            if len(grouped_events) < 3:
                continue
            scores = [
                float(event.metadata.get("outcome_score", 0.0))
                for event in grouped_events
            ]
            fatigue_before = [
                float(event.metadata.get("state_before", {}).get("fatigue", 0.0))
                for event in grouped_events
            ]
            if mean(scores) <= 0.10 or mean(fatigue_before) <= 0.50:
                continue
            return {
                "candidate_key": f"rest_success:{location}",
                "rule_text": f"prefer rest at {location} when tired",
                "condition_json": {
                    "location": location,
                    "fatigue_min": round(mean(fatigue_before), 2),
                },
                "effect_json": {"prefer_action": "rest", "prefer_location": location},
                "confidence": min(0.88, 0.28 + mean(scores)),
                "support_increment": len(grouped_events),
            }
        return None

    @staticmethod
    def _gather_success_candidates(agent: AgentState, events) -> list[dict]:
        gather_events = [
            event
            for event in events
            if event.event_type == "action_gather"
            and int(event.metadata.get("amount", 0)) > 0
        ]
        grouped: dict[tuple[str, str], list] = {}
        for event in gather_events:
            resource_type = str(event.metadata.get("resource_type", "unknown"))
            grouped.setdefault((event.location, resource_type), []).append(event)

        food_eat_events = sorted(
            [
                event
                for event in events
                if event.event_type == "action_eat"
                and event.location is not None
                and float(event.metadata.get("outcome_score", 0.0)) > 0.20
            ],
            key=lambda event: event.tick,
        )

        payloads: list[dict] = []
        for (location, resource_type), grouped_events in grouped.items():
            grouped_events = sorted(grouped_events, key=lambda event: event.tick)
            avg_amount = mean(
                int(event.metadata.get("amount", 0)) for event in grouped_events
            )
            support_increment = len(grouped_events)
            successful_loops = 0
            followup_outcomes: list[float] = []

            if resource_type == "food":
                used_followups: set[int] = set()
                for gather_event in grouped_events:
                    followup_idx = next(
                        (
                            idx
                            for idx, eat_event in enumerate(food_eat_events)
                            if idx not in used_followups
                            and eat_event.location == location
                            and 0 <= eat_event.tick - gather_event.tick <= 2
                        ),
                        None,
                    )
                    if followup_idx is None:
                        continue
                    used_followups.add(followup_idx)
                    successful_loops += 1
                    followup_outcomes.append(
                        float(
                            food_eat_events[followup_idx].metadata.get(
                                "outcome_score", 0.0
                            )
                        )
                    )

            if avg_amount >= 5.0:
                support_increment = max(
                    support_increment,
                    min(4, int(round(avg_amount / 2.0))),
                )
            elif avg_amount >= 3.0:
                support_increment = max(support_increment, 2)

            if successful_loops > 0:
                # A gather followed by a successful eat is a strong procedural signal
                # that the route itself works, even if the agent only completed it once.
                support_increment = max(
                    support_increment,
                    3,
                    successful_loops + 2,
                )

            if support_increment < 2:
                continue

            condition_json = {"location": location}
            if resource_type == "food":
                hunger_before = mean(
                    float(event.metadata.get("state_before", {}).get("hunger", 0.0))
                    for event in grouped_events
                )
                if hunger_before > 0.55:
                    condition_json["hunger_above"] = round(
                        max(0.4, hunger_before - 0.10), 2
                    )

            confidence = min(
                0.90,
                0.26 + (0.08 * len(grouped_events)) + (0.04 * avg_amount),
            )
            if successful_loops > 0:
                confidence = min(
                    0.94,
                    confidence
                    + (0.10 * successful_loops)
                    + (0.16 * mean(followup_outcomes)),
                )

            payloads.append(
                {
                    "candidate_key": f"gather_success:{location}:{resource_type}",
                    "rule_text": f"prefer gather at {location} for {resource_type}",
                    "condition_json": condition_json,
                    "effect_json": {
                        "prefer_action": "gather",
                        "prefer_location": location,
                        "predicted_risk_bias": 0.0,
                    },
                    "confidence": confidence,
                    "support_increment": support_increment,
                }
            )
        return payloads

    @staticmethod
    def _talk_success_candidates(agent: AgentState, events) -> list[dict]:
        grouped: dict[str, list] = {}
        for event in events:
            if event.event_type != "action_talk":
                continue
            trust_delta = float(
                event.metadata.get("social_delta", {}).get("trust_delta", 0.0)
            )
            if trust_delta <= 0.0:
                continue
            target_ids = [
                agent_id
                for agent_id in event.agents_involved
                if agent_id != agent.agent_id
            ]
            if not target_ids:
                continue
            grouped.setdefault(target_ids[0], []).append(event)

        payloads: list[dict] = []
        for target_agent_id, grouped_events in grouped.items():
            if len(grouped_events) < 2:
                continue
            avg_trust_gain = mean(
                float(event.metadata.get("social_delta", {}).get("trust_delta", 0.0))
                for event in grouped_events
            )
            payloads.append(
                {
                    "candidate_key": f"talk_success:{target_agent_id}",
                    "rule_text": f"prefer talk with {target_agent_id}",
                    "condition_json": {"target_agent_id": target_agent_id},
                    "effect_json": {
                        "prefer_talk_with": target_agent_id,
                        "social_bias": 0.10,
                    },
                    "confidence": min(
                        0.92, 0.26 + (0.10 * len(grouped_events)) + avg_trust_gain
                    ),
                    "support_increment": len(grouped_events),
                }
            )
        return payloads

    @staticmethod
    def _danger_signal_candidates(agent: AgentState, events) -> list[dict]:
        grouped: dict[tuple[str, bool], list] = {}
        for event in events:
            if event.event_type != "action_investigate":
                continue
            if bool(event.metadata.get("missed")):
                continue
            stimulus_type = event.metadata.get("stimulus_type")
            observations = [
                str(item) for item in event.metadata.get("observation_beliefs", [])
            ]
            observed_danger = stimulus_type in {
                "noise_in_forest",
                "agent_conflict",
            } or any("dangerous" in item for item in observations)
            if not observed_danger:
                continue
            is_night = bool(
                event.metadata.get("context_tags", {}).get("is_night", False)
            )
            grouped.setdefault((event.location, is_night), []).append(event)

        payloads: list[dict] = []
        for (location, is_night), grouped_events in grouped.items():
            if len(grouped_events) < 2:
                continue
            condition_json = {"location": location}
            if is_night:
                condition_json["is_night"] = True
            suffix = " at night" if is_night else ""
            payloads.append(
                {
                    "candidate_key": f"danger_signal:{location}:night={is_night}",
                    "rule_text": f"avoid {location}{suffix}",
                    "condition_json": condition_json,
                    "effect_json": {
                        "avoid_location": location,
                        "predicted_risk_bias": -0.18,
                    },
                    "confidence": min(0.94, 0.34 + (0.10 * len(grouped_events))),
                    "support_increment": len(grouped_events),
                }
            )
        return payloads

    @staticmethod
    def _false_alarm_location_candidates(agent: AgentState, events) -> list[dict]:
        grouped: dict[tuple[str, bool], list] = {}
        for event in events:
            if event.event_type != "action_investigate":
                continue
            observations = [
                str(item) for item in event.metadata.get("observation_beliefs", [])
            ]
            false_alarm = event.metadata.get("stimulus_type") is None or any(
                " is safe" in item for item in observations
            )
            if not false_alarm:
                continue
            is_night = bool(
                event.metadata.get("context_tags", {}).get("is_night", False)
            )
            grouped.setdefault((event.location, is_night), []).append(event)

        payloads: list[dict] = []
        for (location, is_night), grouped_events in grouped.items():
            if len(grouped_events) < 2:
                continue
            condition_json = {"location": location}
            if is_night:
                condition_json["is_night"] = True
            suffix = " at night" if is_night else ""
            payloads.append(
                {
                    "candidate_key": f"false_alarm:{location}:night={is_night}",
                    "rule_text": f"avoid investigate at {location}{suffix}",
                    "condition_json": condition_json,
                    "effect_json": {
                        "avoid_action": "investigate",
                        "information_gain_bias": -0.12,
                        "predicted_risk_bias": -0.08,
                    },
                    "confidence": min(0.88, 0.28 + (0.10 * len(grouped_events))),
                    "support_increment": len(grouped_events),
                }
            )
        return payloads

    @staticmethod
    def _investigate_failure_candidate(agent: AgentState, events) -> dict | None:
        failing_events = [
            event
            for event in events
            if event.event_type == "action_investigate"
            and float(event.metadata.get("outcome_score", 0.0)) < 0.0
            and float(event.metadata.get("state_before", {}).get("fatigue", 0.0))
            >= 0.60
        ]
        if len(failing_events) < 3:
            return None
        fatigue_threshold = mean(
            float(event.metadata.get("state_before", {}).get("fatigue", 0.0))
            for event in failing_events
        )
        return {
            "candidate_key": "investigate_failure:fatigue",
            "rule_text": "avoid investigate when fatigued",
            "condition_json": {"fatigue_min": round(fatigue_threshold, 2)},
            "effect_json": {
                "avoid_action": "investigate",
                "predicted_risk_bias": -0.16,
                "information_gain_bias": -0.08,
            },
            "confidence": min(
                0.90,
                0.32
                + abs(
                    mean(
                        float(event.metadata.get("outcome_score", 0.0))
                        for event in failing_events
                    )
                ),
            ),
            "support_increment": len(failing_events),
        }

    @staticmethod
    def _specificity_score(condition_json: dict) -> float:
        return min(0.95, 0.24 + (0.12 * len(condition_json)))

    def prune_rules(self, agent: AgentState, current_tick: int, lookback: int):
        """Active meta-cognitive pruning of low-quality rules (Level 4)."""
        rules = self.memory_store.list_rules(agent.agent_id, limit=100)
        recent_events = self.memory_store.recent_events_for_agent(
            agent.agent_id, limit=lookback
        )

        # Identify rules that were applied during failures
        failing_actions = [
            e for e in recent_events if e.metadata.get("outcome_score", 0.0) < -0.1
        ]

        for rule in rules:
            # 1. Decay by age
            age = current_tick - rule.last_validated_at
            if age > 100:
                rule.confidence *= 0.95  # Slow decay for old unvalidated rules

            # 2. Penalty for failure
            for fail_event in failing_actions:
                applied_ids = fail_event.metadata.get("rule_ids_applied_json", [])
                if rule.rule_id in applied_ids:
                    rule.confidence *= (
                        0.85  # Significant penalty for leading to failure
                    )

            # Fix 4: Relaxed prune thresholds
            if rule.confidence < 0.15:
                self.memory_store.delete_rule(rule.rule_id)
            elif rule.confidence < 0.30 and rule.status == "active":
                rule.status = "candidate"
                self.memory_store.save_rule(rule)
            else:
                self.memory_store.save_rule(rule)

        # 4. Level 5: Source Intelligence Feedback
        # If an action failed, and it was influenced by a rumor belief, penalize the source
        for fail_event in failing_actions:
            # Check if this agent had a rumor belief about this location/topic
            loc = fail_event.location
            beliefs = self.memory_store.list_beliefs(agent.agent_id, subject=loc)
            for b in beliefs:
                if b.source_type == BELIEF_SOURCE_RUMOR and b.source_agent_id:
                    # Penalize the source because their info led to a bad outcome
                    source_id = b.source_agent_id
                    if source_id in agent.mental_models:
                        mm = agent.mental_models[source_id]
                        domain = "safety"  # fallback
                        if "field" in loc or "tavern" in loc:
                            domain = "food"

                        if "reliability" not in mm or not isinstance(
                            mm["reliability"], dict
                        ):
                            mm["reliability"] = {
                                "food": 0.5,
                                "wood": 0.5,
                                "safety": 0.5,
                            }

                        mm["reliability"][domain] = max(
                            0.05, mm["reliability"].get(domain, 0.5) - 0.15
                        )
