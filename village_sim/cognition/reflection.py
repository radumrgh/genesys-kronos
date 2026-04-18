from __future__ import annotations

from dataclasses import dataclass, field

from village_sim.agents.models import AgentState
from village_sim.cognition.belief_revision import BeliefRevisionEngine
from village_sim.cognition.patterns import build_default_patterns
from village_sim.cognition.patterns.base import PatternFinding, ReflectionContext
from village_sim.memory.models import BELIEF_SOURCE_INFERENCE, BeliefRecord, MemoryEvent, RuleRecord
from village_sim.memory.store import MemoryStore


@dataclass
class ReflectionResult:
    summary: str
    updated_belief: BeliefRecord | None
    updated_rule: RuleRecord | None
    findings: list[PatternFinding] = field(default_factory=list)


class PatternReflector:
    """Registry-based reflection layer.

    Patterns are modular and can be expanded or swapped without changing
    the simulation engine contract.
    """

    def __init__(self, lookback: int = 6, patterns: list | None = None, day_length: int = 24) -> None:
        self.lookback = lookback
        self.patterns = patterns or build_default_patterns()
        self.day_length = day_length

    def reflect(
        self,
        agent_id: str,
        memory_store: MemoryStore,
        current_tick: int,
        belief_engine: BeliefRevisionEngine | None = None,
        agent_state: AgentState | None = None,
        world_state=None,
        agents: list[AgentState] | None = None,
    ) -> ReflectionResult:
        return reflect(
            agent_id=agent_id,
            memory_store=memory_store,
            current_tick=current_tick,
            limit=self.lookback,
            belief_engine=belief_engine,
            agent_state=agent_state,
            patterns=self.patterns,
            day_length=self.day_length,
            world_state=world_state,
            agents=agents,
        )


def reflect(
    agent_id: str,
    memory_store: MemoryStore,
    current_tick: int,
    limit: int = 6,
    belief_engine: BeliefRevisionEngine | None = None,
    agent_state: AgentState | None = None,
    patterns: list | None = None,
    day_length: int = 24,
    world_state=None,
    agents: list[AgentState] | None = None,
) -> ReflectionResult:
    beliefs = list(memory_store.load_beliefs(agent_id).values())
    rules = memory_store.list_rules(agent_id, limit=20)

    # Level 5: Social Audit
    # Every time an agent reflects, they also perform a 'truth audit' on what they've heard.
    if belief_engine and agent_state:
        _audit_source_intelligence(
            agent_state,
            belief_engine,
            memory_store,
            beliefs=beliefs,
            world_state=world_state,
            agents=agents,
        )

    events = memory_store.recent_events_for_agent(agent_id, limit=limit)
    if not events:
        return ReflectionResult(summary="no recent events to reflect on", updated_belief=None, updated_rule=None)

    context = ReflectionContext(
        agent_id=agent_id,
        agent_state=agent_state,
        current_tick=current_tick,
        day_length=day_length,
        recent_events=events,
        beliefs=beliefs,
        rules=rules,
        memory_store=memory_store,
    )
    findings = _run_patterns(context, patterns or build_default_patterns())
    summary = _summarize_findings(events, findings)

    primary_belief: BeliefRecord | None = None
    primary_rule: RuleRecord | None = None

    for finding in findings:
        if finding.belief_payload is not None:
            primary_belief = _store_inference_belief(
                agent_id=agent_id,
                memory_store=memory_store,
                belief_engine=belief_engine,
                agent_state=agent_state,
                subject=str(finding.belief_payload["subject"]),
                predicate=str(finding.belief_payload["predicate"]),
                object_value=str(finding.belief_payload["object_value"]),
                confidence=float(finding.belief_payload["confidence"]),
                current_tick=current_tick,
            )
        if finding.rule_update_payload is not None:
            _apply_rule_update(
                memory_store,
                agent_id,
                finding.rule_update_payload,
                current_tick,
                rules,
            )
        if finding.rule_payload is not None:
            payload = finding.rule_payload
            primary_rule = memory_store.upsert_rule(
                agent_id=agent_id,
                rule_text=str(payload["rule_text"]),
                condition_json=dict(payload["condition_json"]),
                effect_json=dict(payload["effect_json"]),
                confidence=float(payload["confidence"]),
                last_validated_at=current_tick,
                status=str(payload.get("status", "candidate")),
                supporting_evidence_increment=1,
                priority=int(payload.get("priority", 0)),
                specificity_score=float(payload.get("specificity_score", _specificity_score(dict(payload["condition_json"])))),
                origin_type=str(payload.get("origin_type", "reflection")),
                parent_rule_id=payload.get("parent_rule_id"),
            )

    return ReflectionResult(
        summary=summary,
        updated_belief=primary_belief,
        updated_rule=primary_rule,
        findings=findings,
    )


def _audit_source_intelligence(
    agent: AgentState,
    belief_engine: BeliefRevisionEngine,
    memory_store: MemoryStore,
    beliefs: list[BeliefRecord] | None = None,
    world_state=None,
    agents: list[AgentState] | None = None,
) -> None:
    """Simulates agents checking the veracity of rumors over time."""
    from village_sim.memory.models import BELIEF_SOURCE_RUMOR

    world = world_state or memory_store.load_world_state()
    current_beliefs = beliefs or memory_store.list_beliefs(agent.agent_id)
    current_agents = agents or memory_store.load_agents()

    if not world or not current_agents:
        return
    agent_map = {current_agent.agent_id: current_agent for current_agent in current_agents}

    for b in current_beliefs:
        if b.source_type == BELIEF_SOURCE_RUMOR and b.source_agent_id:
            source_id = b.source_agent_id
            
            if source_id not in agent.mental_models:
                agent.mental_models[source_id] = {"perceived_reliability": 0.5}
            
            mm = agent.mental_models[source_id]
            current_rel = mm.get("perceived_reliability", 0.5)
            
            actual_object = None
            # Case 1: Resource Rumors
            if b.subject in world.resource_levels:
                level = world.resource_levels[b.subject]
                actual_object = "abundance" if level > 0.5 else "scarcity"
            
            # Case 2: Agent Location Rumors (subject is agent_id)
            elif b.subject in agent_map:
                target_a = agent_map[b.subject]
                loc_key = world.location_key_at(target_a.position) or target_a.home_key
                actual_object = loc_key

            if actual_object:
                if b.object == actual_object:
                    mm["perceived_reliability"] = min(1.0, current_rel + 0.04)
                else:
                    mm["perceived_reliability"] = max(0.05, current_rel - 0.08)


def _run_patterns(context: ReflectionContext, patterns: list) -> list[PatternFinding]:
    findings: list[PatternFinding] = []
    for pattern in patterns:
        findings.extend(pattern.match(context))
    return findings


def _summarize_findings(events: list[MemoryEvent], findings: list[PatternFinding]) -> str:
    if not findings:
        touched_locations = ", ".join(sorted({event.location for event in events})[:3])
        return f"no new patterns in last {len(events)} events; locations -> {touched_locations}"
    labels = ", ".join(finding.pattern_name for finding in findings[:4])
    return f"{len(findings)} findings from last {len(events)} events -> {labels}"


def _store_inference_belief(
    agent_id: str,
    memory_store: MemoryStore,
    belief_engine: BeliefRevisionEngine | None,
    agent_state: AgentState | None,
    subject: str,
    predicate: str,
    object_value: str,
    confidence: float,
    current_tick: int,
) -> BeliefRecord:
    if belief_engine is not None and agent_state is not None:
        return belief_engine.infer(
            agent=agent_state,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            confidence=confidence,
            current_tick=current_tick,
        ).primary_belief
    return memory_store.upsert_belief(
        agent_id=agent_id,
        subject=subject,
        predicate=predicate,
        object_value=object_value,
        confidence=confidence,
        source_type=BELIEF_SOURCE_INFERENCE,
        updated_at=current_tick,
    )


def _apply_rule_update(
    memory_store: MemoryStore,
    agent_id: str,
    payload: dict,
    current_tick: int,
    rules: list[RuleRecord],
) -> None:
    target_rule_text = payload.get("target_rule_text")
    if target_rule_text is None:
        return
    existing = next((rule for rule in rules if rule.rule_text == target_rule_text), None)
    if existing is None:
        return
    memory_store.upsert_rule(
        agent_id=agent_id,
        rule_text=existing.rule_text,
        condition_json=existing.condition_json,
        effect_json=existing.effect_json,
        confidence=float(payload.get("confidence", existing.confidence)),
        last_validated_at=current_tick,
        usage_increment=0,
        tested_increment=0,
        success_increment=0,
        failure_increment=0,
        last_used_at=existing.last_used_at,
        status=str(payload.get("status", existing.status)),
        supporting_evidence_increment=0,
        contradicting_evidence_increment=0,
        priority=existing.priority,
        specificity_score=existing.specificity_score,
        origin_type=existing.origin_type,
        parent_rule_id=existing.parent_rule_id,
        last_success_at=existing.last_success_at,
        last_failure_at=payload.get("last_failure_at", existing.last_failure_at),
    )


def _specificity_score(condition_json: dict) -> float:
    return min(0.95, 0.24 + (0.12 * len(condition_json)))
