from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from village_sim.agents import AgentState
from village_sim.memory.models import RuleRecord

if TYPE_CHECKING:
    from village_sim.cognition.utility import ActionProposal, DecisionContext


@dataclass
class RuleEvaluationResult:
    total_modifier: float = 0.0
    applied_rules: list[str] = field(default_factory=list)
    applied_rule_ids: list[int] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)


class ActionRuleEngine:
    def evaluate(self, agent: AgentState, context: "DecisionContext", proposal: "ActionProposal") -> RuleEvaluationResult:
        if not context.config.enable_rule_usage or not context.rules:
            return RuleEvaluationResult()

        matched = [
            rule for rule in context.rules
            if rule.status != "deprecated"
            and rule.confidence >= 0.20
            and self._rule_condition_matches(agent, context, proposal, rule)
        ]
        matched.sort(key=self._rule_rank, reverse=True)

        domain_winners: dict[str, tuple[float, RuleRecord, float]] = {}
        additive_modifier = 0.0
        result = RuleEvaluationResult()

        for rule in matched:
            for domain, effect_modifier in self._domain_effects(rule, proposal):
                existing = domain_winners.get(domain)
                if existing is None:
                    domain_winners[domain] = (self._rule_rank(rule), rule, effect_modifier)
                    continue

                _, previous_rule, previous_modifier = existing
                if previous_modifier * effect_modifier < 0:
                    dominant, dominated, dominant_modifier = self._pick_dominant(
                        previous_rule,
                        previous_modifier,
                        rule,
                        effect_modifier,
                    )
                    domain_winners[domain] = (self._rule_rank(dominant), dominant, dominant_modifier)
                    result.conflicts.append(
                        f"{domain}: {previous_rule.rule_text} vs {rule.rule_text}"
                    )
                else:
                    if abs(effect_modifier) > abs(previous_modifier):
                        domain_winners[domain] = (self._rule_rank(rule), rule, effect_modifier)

            additive_modifier += self._general_modifier(rule, proposal)

        used_rule_ids: set[int] = set()
        for _, rule, effect_modifier in domain_winners.values():
            additive_modifier += effect_modifier
            result.applied_rules.append(rule.rule_text)
            if rule.rule_id is not None and rule.rule_id not in used_rule_ids:
                result.applied_rule_ids.append(rule.rule_id)
                used_rule_ids.add(rule.rule_id)

        # Keep general modifiers and domain effects from the same rule visible in trace once.
        for rule in matched:
            if rule.rule_id is not None and rule.rule_id in used_rule_ids:
                continue
            general_modifier = self._general_modifier(rule, proposal)
            if abs(general_modifier) >= 0.01:
                result.applied_rules.append(rule.rule_text)
                if rule.rule_id is not None:
                    result.applied_rule_ids.append(rule.rule_id)
                    used_rule_ids.add(rule.rule_id)

        result.total_modifier = additive_modifier
        return result

    @staticmethod
    def _rule_rank(rule: RuleRecord) -> float:
        status_bonus = 1.0 if rule.status == "active" else 0.0
        return (rule.priority * 10.0) + (rule.specificity_score * 4.0) + (rule.confidence * 2.0) + status_bonus

    @staticmethod
    def _pick_dominant(
        first_rule: RuleRecord,
        first_modifier: float,
        second_rule: RuleRecord,
        second_modifier: float,
    ) -> tuple[RuleRecord, RuleRecord, float]:
        first_rank = ActionRuleEngine._rule_rank(first_rule)
        second_rank = ActionRuleEngine._rule_rank(second_rule)
        if second_rank > first_rank:
            return second_rule, first_rule, second_modifier
        return first_rule, second_rule, first_modifier

    def _domain_effects(self, rule: RuleRecord, proposal: "ActionProposal") -> list[tuple[str, float]]:
        effect = rule.effect_json
        modifier_scale = max(0.12, rule.confidence)
        domain_effects: list[tuple[str, float]] = []

        prefer_action = effect.get("prefer_action")
        if prefer_action is not None and proposal.action_type == prefer_action:
            domain_effects.append((f"action:{prefer_action}", 0.16 * modifier_scale))

        avoid_action = effect.get("avoid_action")
        if avoid_action is not None and proposal.action_type == avoid_action:
            domain_effects.append((f"action:{avoid_action}", -0.18 * modifier_scale))

        prefer_location = effect.get("prefer_location")
        if prefer_location is not None and proposal.target_location == prefer_location:
            domain_effects.append((f"location:{prefer_location}", 0.14 * modifier_scale))

        avoid_location = effect.get("avoid_location")
        if avoid_location is not None and proposal.target_location == avoid_location:
            domain_effects.append((f"location:{avoid_location}", -0.18 * modifier_scale))

        prefer_talk_with = effect.get("prefer_talk_with")
        if prefer_talk_with is not None and proposal.target_agent_id == prefer_talk_with:
            domain_effects.append((f"social:{prefer_talk_with}", 0.18 * modifier_scale))

        return domain_effects

    @staticmethod
    def _general_modifier(rule: RuleRecord, proposal: "ActionProposal") -> float:
        effect = rule.effect_json
        modifier = 0.0
        modifier += float(effect.get("predicted_risk_bias", 0.0)) * rule.confidence
        modifier += float(effect.get("social_bias", 0.0)) * rule.confidence
        modifier += float(effect.get("information_gain_bias", 0.0)) * rule.confidence
        if proposal.target_agent_id is not None:
            modifier += float(effect.get("trust_weight_modifier", 0.0)) * rule.confidence
        return modifier

    @staticmethod
    def _rule_condition_matches(
        agent: AgentState,
        context: "DecisionContext",
        proposal: "ActionProposal",
        rule: RuleRecord,
    ) -> bool:
        condition = rule.condition_json
        fear_min = condition.get("fear_min")
        if fear_min is not None and agent.fear < float(fear_min):
            return False
        fear_max = condition.get("fear_max")
        if fear_max is not None and agent.fear > float(fear_max):
            return False
        calm_below = condition.get("calm_below")
        if calm_below is not None and agent.calm >= float(calm_below):
            return False
        fatigue_min = condition.get("fatigue_min")
        if fatigue_min is not None and agent.fatigue < float(fatigue_min):
            return False
        energy_below = condition.get("energy_below")
        if energy_below is not None and agent.energy >= float(energy_below):
            return False
        hunger_above = condition.get("hunger_above")
        if hunger_above is not None and agent.hunger <= float(hunger_above):
            return False
        is_night = condition.get("is_night")
        if is_night is not None and bool(is_night) != bool(context.world.is_night):
            return False
        scarcity_active = condition.get("scarcity_active")
        if scarcity_active is not None:
            location = condition.get("location") or proposal.target_location or context.current_location
            if location is None:
                return False
            has_shortage = location in context.world.resource_shortages
            if bool(scarcity_active) != has_shortage:
                return False
        target_agent_id = condition.get("target_agent_id")
        if target_agent_id is not None:
            if proposal.action_type != "talk":
                return False
            if proposal.target_agent_id != target_agent_id:
                return False
        target_role = condition.get("target_role")
        if target_role is not None:
            target_agent = next((other for other in context.nearby_agents if other.agent_id == proposal.target_agent_id), None)
            if target_agent is None or target_agent.role != target_role:
                return False
        location = condition.get("location")
        if location is not None:
            if proposal.target_location is not None:
                if proposal.target_location != location:
                    return False
            elif context.current_location != location:
                return False
        recent_false_alarms_min = condition.get("recent_false_alarms_min")
        if recent_false_alarms_min is not None:
            false_alarms = sum(
                1
                for event in context.recent_events
                if event.event_type == "action_investigate"
                and (event.metadata.get("stimulus_type") is None or any(" is safe" in str(item) for item in event.metadata.get("observation_beliefs", [])))
            )
            if false_alarms < int(recent_false_alarms_min):
                return False
        return True
