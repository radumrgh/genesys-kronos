from __future__ import annotations

import math
from statistics import mean

from village_sim.memory.models import MetricsSummary
from village_sim.simulation.run_stats import CHILD_PREFIX, MIGRANT_PREFIX


def compute_metrics(engine) -> MetricsSummary:
    events = engine.memory_store.list_events()
    investigations = [
        event for event in events if event.event_type == "action_investigate"
    ]
    world_signals = [
        event
        for event in events
        if event.event_type
        in {"noise_in_forest", "resource_shortage", "agent_conflict"}
    ]
    action_events = [
        event for event in events if event.event_type.startswith("action_")
    ]
    goal_changes = sum(1 for event in events if event.event_type == "goal_change")
    conflict_events = sum(1 for event in events if event.event_type == "agent_conflict")

    confirmed = 0
    false_alarms = 0
    for investigation in investigations:
        matched = any(
            signal.location == investigation.location
            and signal.tick <= investigation.tick
            and signal.tick >= investigation.tick - 3
            for signal in world_signals
        )
        if matched:
            confirmed += 1
        else:
            false_alarms += 1
    curiosity_precision = confirmed / max(1, confirmed + false_alarms)

    belief_influenced_actions = 0
    rule_influenced_actions = 0
    for event in action_events:
        trace = event.metadata.get("decision_trace", {})
        belief_modifier = abs(float(trace.get("belief_modifier", 0.0)))
        rule_modifier = abs(float(trace.get("rule_modifier", 0.0)))
        if belief_modifier >= 0.05:
            belief_influenced_actions += 1
        if rule_modifier >= 0.05:
            rule_influenced_actions += 1
    total_actions = len(action_events)
    belief_influence_rate = belief_influenced_actions / max(1, total_actions)
    rule_influence_rate = rule_influenced_actions / max(1, total_actions)
    goal_churn_rate = goal_changes / max(1, total_actions)

    rules_by_agent = {
        agent.agent_id: engine.memory_store.list_rules(agent.agent_id, limit=50)
        for agent in engine.agents
    }
    active_rules = 0
    rule_specialization_count = 0
    direct_experience_rules_created = 0
    temporal_rules_created = 0
    overgeneralized_rules_deprecated = 0
    total_rules = 0
    reused_rules = 0
    for agent in engine.agents:
        rules = rules_by_agent[agent.agent_id]
        active_rules += sum(1 for rule in rules if rule.status == "active")
        rule_specialization_count += sum(
            1 for rule in rules if rule.parent_rule_id is not None
        )
        direct_experience_rules_created += sum(
            1 for rule in rules if rule.origin_type == "direct_experience"
        )
        temporal_rules_created += sum(
            1 for rule in rules if "is_night" in rule.condition_json
        )
        overgeneralized_rules_deprecated += sum(
            1
            for rule in rules
            if rule.status == "deprecated" and rule.parent_rule_id is None
        )
        reused_rules += sum(1 for rule in rules if rule.usage_count > 1)
        total_rules += len(rules)
    rule_reuse_rate = reused_rules / max(1, total_rules)

    average_rule_specificity = sum(
        rule.specificity_score for rules in rules_by_agent.values() for rule in rules
    ) / max(1, total_rules)

    trust_values = [trust for agent in engine.agents for trust in agent.trust.values()]
    trust_distribution = {
        "mean": round(mean(trust_values), 4) if trust_values else 0.0,
        "min": round(min(trust_values), 4) if trust_values else 0.0,
        "max": round(max(trust_values), 4) if trust_values else 0.0,
        "stddev": round(_stddev(trust_values), 4) if trust_values else 0.0,
    }

    stats = engine.run_stats
    # The dead count as 0: averaging only survivors would reward losing agents.
    stability_values = [
        (agent.energy + (1.0 - agent.hunger) + (1.0 - agent.fatigue) + agent.calm) / 4.0
        if agent.is_alive
        else 0.0
        for agent in engine.agents
    ]
    stability_score = mean(stability_values) if stability_values else 0.0
    average_plan_success_rate = (
        mean(agent.plan_success_rate for agent in engine.agents)
        if engine.agents
        else 0.0
    )
    context_sensitive_decisions = 0
    for event in action_events:
        trace = event.metadata.get("decision_trace", {})
        if trace.get("applied_rules") and (
            event.metadata.get("context_tags", {}).get("is_night") is not None
            or event.metadata.get("context_tags", {}).get("scenario_name")
        ):
            context_sensitive_decisions += 1

    # Phase 20-22 metrics
    norm_crystallization_count = 0
    if hasattr(engine, "emergent_norms_engine"):
        norm_crystallization_count = len(
            engine.emergent_norms_engine.get_active_norms()
        )

    language_drift_tokens = 0
    if hasattr(engine, "language_drift"):
        language_drift_tokens = len(engine.language_drift.drifted_tokens)

    redstone_patterns_discovered = 0
    for agent in engine.agents:
        if hasattr(agent, "redstone_learner") and agent.redstone_learner is not None:
            redstone_patterns_discovered += len(agent.redstone_learner.patterns)

    metacognitive_calibration_score = 0.0
    calibration_scores = []
    for agent in engine.agents:
        if (
            hasattr(agent, "metacognitive_monitor")
            and agent.metacognitive_monitor is not None
        ):
            if agent.metacognitive_monitor.is_well_calibrated:
                calibration_scores.append(1.0)
            else:
                calibration_scores.append(0.0)
    if calibration_scores:
        metacognitive_calibration_score = mean(calibration_scores)

    cultural_transmission_count = 0
    if hasattr(engine, "ritual_transmission"):
        cultural_transmission_count = sum(
            r.transmission_count for r in engine.ritual_transmission.rituals.values()
        )

    return MetricsSummary(
        investigations_confirmed=confirmed,
        false_alarms=false_alarms,
        curiosity_precision=curiosity_precision,
        goal_changes=goal_changes,
        goal_churn_rate=goal_churn_rate,
        belief_influenced_actions=belief_influenced_actions,
        belief_influence_rate=belief_influence_rate,
        rule_influenced_actions=rule_influenced_actions,
        rule_influence_rate=rule_influence_rate,
        total_actions=total_actions,
        conflict_events=conflict_events,
        conflict_rate=conflict_events / max(1, engine.world.tick),
        survival_rate=stats.survival_rate(engine.agents),
        wellbeing=stats.wellbeing,
        wellbeing_parts=stats.wellbeing_parts,
        births=sum(a.agent_id.startswith(CHILD_PREFIX) for a in engine.agents),
        immigrants=sum(a.agent_id.startswith(MIGRANT_PREFIX) for a in engine.agents),
        stability_score=stability_score,
        active_rules=active_rules,
        rule_specialization_count=rule_specialization_count,
        direct_experience_rules_created=direct_experience_rules_created,
        temporal_rules_created=temporal_rules_created,
        rule_reuse_rate=rule_reuse_rate,
        average_rule_specificity=average_rule_specificity,
        average_plan_success_rate=average_plan_success_rate,
        overgeneralized_rules_deprecated=overgeneralized_rules_deprecated,
        context_sensitive_decision_rate=context_sensitive_decisions
        / max(1, total_actions),
        trust_distribution=trust_distribution,
        strategy_switches=stats.strategy_switches,
        strategy_switch_rate=stats.strategy_switch_rate,
        norm_crystallization_count=norm_crystallization_count,
        language_drift_tokens=language_drift_tokens,
        redstone_patterns_discovered=redstone_patterns_discovered,
        metacognitive_calibration_score=metacognitive_calibration_score,
        cultural_transmission_count=cultural_transmission_count,
    )


def _stddev(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    average = mean(values)
    variance = sum((value - average) ** 2 for value in values) / len(values)
    return math.sqrt(variance)
