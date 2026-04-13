from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from village_sim.agents.models import AgentState
from village_sim.memory.models import RuleCandidateRecord, RuleRecord, BELIEF_SOURCE_RUMOR
from village_sim.memory.store import MemoryStore


@dataclass
class InductionResult:
    candidates: list[RuleCandidateRecord]
    promoted_rules: list[RuleRecord]


class DirectExperienceRuleInducer:
    def __init__(self, memory_store: MemoryStore, support_threshold: int = 3) -> None:
        self.memory_store = memory_store
        self.support_threshold = support_threshold

    def process_agent(self, agent: AgentState, current_tick: int, lookback: int = 24) -> InductionResult:
        # Step 1: Prune old or failing rules
        self.prune_rules(agent, current_tick, lookback)
        
        recent_events = self.memory_store.recent_events_for_agent(agent.agent_id, limit=lookback)
        existing_rules = {rule.rule_text: rule for rule in self.memory_store.list_rules(agent.agent_id, limit=30)}

        candidates: list[RuleCandidateRecord] = []
        promoted_rules: list[RuleRecord] = []

        for builder in (
            self._eat_success_candidate,
            self._rest_success_candidate,
            self._investigate_failure_candidate,
        ):
            payload = builder(agent, recent_events)
            if payload is None:
                continue
            candidate = self.memory_store.upsert_rule_candidate(
                agent_id=agent.agent_id,
                candidate_key=payload["candidate_key"],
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
            promoted_rules.append(
                self.memory_store.upsert_rule(
                    agent_id=agent.agent_id,
                    rule_text=candidate.rule_text,
                    condition_json=candidate.condition_json,
                    effect_json=candidate.effect_json,
                    confidence=max(candidate.confidence, existing.confidence if existing is not None else 0.0),
                    last_validated_at=current_tick,
                    status="active" if candidate.support_count >= self.support_threshold + 1 else "candidate",
                    origin_type="direct_experience",
                    priority=3,
                    specificity_score=specificity,
                    supporting_evidence_increment=1,
                )
            )

        return InductionResult(candidates=candidates, promoted_rules=promoted_rules)

    @staticmethod
    def _eat_success_candidate(agent: AgentState, events) -> dict | None:
        eat_events = [event for event in events if event.event_type == "action_eat"]
        grouped: dict[str, list] = {}
        for event in eat_events:
            grouped.setdefault(event.location, []).append(event)
        for location, grouped_events in grouped.items():
            if len(grouped_events) < 3:
                continue
            scores = [float(event.metadata.get("outcome_score", 0.0)) for event in grouped_events]
            hunger_before = [
                float(event.metadata.get("state_before", {}).get("hunger", 0.0))
                for event in grouped_events
            ]
            if mean(scores) <= 0.12 or mean(hunger_before) <= 0.55:
                continue
            return {
                "candidate_key": f"eat_success:{location}",
                "rule_text": f"prefer eat at {location} when hungry",
                "condition_json": {"location": location, "hunger_above": round(mean(hunger_before), 2)},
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
            scores = [float(event.metadata.get("outcome_score", 0.0)) for event in grouped_events]
            fatigue_before = [
                float(event.metadata.get("state_before", {}).get("fatigue", 0.0))
                for event in grouped_events
            ]
            if mean(scores) <= 0.10 or mean(fatigue_before) <= 0.50:
                continue
            return {
                "candidate_key": f"rest_success:{location}",
                "rule_text": f"prefer rest at {location} when tired",
                "condition_json": {"location": location, "fatigue_min": round(mean(fatigue_before), 2)},
                "effect_json": {"prefer_action": "rest", "prefer_location": location},
                "confidence": min(0.88, 0.28 + mean(scores)),
                "support_increment": len(grouped_events),
            }
        return None

    @staticmethod
    def _investigate_failure_candidate(agent: AgentState, events) -> dict | None:
        failing_events = [
            event
            for event in events
            if event.event_type == "action_investigate"
            and float(event.metadata.get("outcome_score", 0.0)) < 0.0
            and float(event.metadata.get("state_before", {}).get("fatigue", 0.0)) >= 0.60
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
            "effect_json": {"avoid_action": "investigate", "predicted_risk_bias": -0.16, "information_gain_bias": -0.08},
            "confidence": min(0.90, 0.32 + abs(mean(float(event.metadata.get("outcome_score", 0.0)) for event in failing_events))),
            "support_increment": len(failing_events),
        }

    @staticmethod
    def _specificity_score(condition_json: dict) -> float:
        return min(0.95, 0.24 + (0.12 * len(condition_json)))

    def prune_rules(self, agent: AgentState, current_tick: int, lookback: int):
        """Active meta-cognitive pruning of low-quality rules (Level 4)."""
        rules = self.memory_store.list_rules(agent.agent_id, limit=100)
        recent_events = self.memory_store.recent_events_for_agent(agent.agent_id, limit=lookback)
        
        # Identify rules that were applied during failures
        failing_actions = [e for e in recent_events if e.metadata.get("outcome_score", 0.0) < -0.1]
        
        for rule in rules:
            # 1. Decay by age
            age = current_tick - rule.last_validated_at
            if age > 100:
                rule.confidence *= 0.95 # Slow decay for old unvalidated rules
                
            # 2. Penalty for failure
            for fail_event in failing_actions:
                applied_ids = fail_event.metadata.get("rule_ids_applied_json", [])
                if rule.rule_id in applied_ids:
                    rule.confidence *= 0.85 # Significant penalty for leading to failure
                    
            # 3. Cleanup or Status demotion
            if rule.confidence < 0.20:
                self.memory_store.delete_rule(rule.rule_id)
            elif rule.confidence < 0.45 and rule.status == "active":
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
                        domain = "safety" # fallback
                        if "field" in loc or "tavern" in loc: domain = "food"
                        
                        if "reliability" not in mm or not isinstance(mm["reliability"], dict):
                             mm["reliability"] = {"food": 0.5, "wood": 0.5, "safety": 0.5}
                             
                        mm["reliability"][domain] = max(0.05, mm["reliability"].get(domain, 0.5) - 0.15)
