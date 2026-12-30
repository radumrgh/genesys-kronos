from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


BELIEF_SOURCE_OBSERVATION = "observation"
BELIEF_SOURCE_INFERENCE = "inference"
BELIEF_SOURCE_RUMOR = "rumor"


@dataclass
class MemoryEvent:
    tick: int
    location: str
    agents_involved: list[str]
    event_type: str
    emotional_intensity: float
    summary: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RelationshipRecord:
    agent_id: str
    target_id: str
    trust: float
    familiarity: float
    resentment: float
    attachment: float
    updated_tick: int


@dataclass
class BeliefRecord:
    belief_id: int | None
    agent_id: str
    subject: str
    predicate: str
    object: str
    confidence: float
    source_type: str
    source_agent_id: str | None
    created_at: int
    updated_at: int
    evidence_count: int


@dataclass
class RuleRecord:
    rule_id: int | None
    agent_id: str
    rule_text: str
    condition_json: dict[str, Any]
    effect_json: dict[str, Any]
    confidence: float
    usage_count: int
    last_validated_at: int
    tested_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    last_used_at: int | None = None
    status: str = "candidate"
    supporting_evidence_count: int = 0
    contradicting_evidence_count: int = 0
    failure_contexts_json: list[dict[str, Any]] = field(default_factory=list)
    priority: int = 0
    specificity_score: float = 0.0
    origin_type: str = "reflection"
    parent_rule_id: int | None = None
    last_success_at: int | None = None
    last_failure_at: int | None = None


@dataclass
class RuleCandidateRecord:
    candidate_id: int | None
    agent_id: str
    candidate_key: str
    rule_text: str
    condition_json: dict[str, Any]
    effect_json: dict[str, Any]
    confidence: float
    origin_type: str
    support_count: int
    status: str
    created_at: int
    updated_at: int


@dataclass
class MetricsSummary:
    investigations_confirmed: int
    false_alarms: int
    curiosity_precision: float
    goal_changes: int
    goal_churn_rate: float
    belief_influenced_actions: int
    belief_influence_rate: float
    rule_influenced_actions: int
    rule_influence_rate: float
    total_actions: int
    conflict_events: int
    conflict_rate: float
    survival_rate: float  # founders alive / all founders
    stability_score: float
    active_rules: int
    rule_specialization_count: int
    direct_experience_rules_created: int
    temporal_rules_created: int
    rule_reuse_rate: float
    average_rule_specificity: float
    average_plan_success_rate: float
    overgeneralized_rules_deprecated: int
    context_sensitive_decision_rate: float
    trust_distribution: dict[str, float]
    # Phase 20-22 metrics
    strategy_switches: int = 0  # controller changes made by the agents themselves
    strategy_switch_rate: float = 0.0  # the same, per living agent and tick
    norm_crystallization_count: int = 0
    language_drift_tokens: int = 0
    redstone_patterns_discovered: int = 0
    # Share of agents whose current strategy succeeds at least 15% of the time.
    # It does not compare predicted with observed success.
    metacognitive_calibration_score: float = 0.0
    cultural_transmission_count: int = 0
    # Founder mean of energy, 1-hunger, 1-fatigue and health over every tick so
    # far, with dead founders as 0. None before the first tick.
    wellbeing: float | None = None
    wellbeing_parts: dict[str, float] = field(default_factory=dict)
    births: int = 0
    immigrants: int = 0
