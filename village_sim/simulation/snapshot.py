from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from village_sim.simulation.engine import SimulationEngine


def build_snapshot(
    engine: "SimulationEngine", recent_event_limit: int = 20
) -> dict[str, Any]:
    world = engine.world
    agents_payload: list[dict[str, Any]] = []
    metrics = engine.metrics_summary()

    for agent in engine.agents:
        belief_records = list(engine.memory_store.load_beliefs(agent.agent_id).values())
        belief_records.sort(
            key=lambda record: (
                -record.confidence,
                record.subject,
                record.predicate,
                record.object,
            )
        )
        rule_records = engine.memory_store.list_rules(agent.agent_id, limit=5)
        trust_pairs = sorted(
            agent.trust.items(), key=lambda item: item[1], reverse=True
        )

        agent_payload = agent.to_dict()
        agent_payload["current_location"] = world.location_key_at(agent.position)
        agent_payload["beliefs"] = [
            {
                "subject": record.subject,
                "predicate": record.predicate,
                "object": record.object,
                "confidence": record.confidence,
                "source_type": record.source_type,
                "source_agent_id": record.source_agent_id,
                "created_at": record.created_at,
                "updated_at": record.updated_at,
                "evidence_count": record.evidence_count,
            }
            for record in belief_records
        ]
        agent_payload["rules"] = [
            {
                "rule_id": record.rule_id,
                "rule_text": record.rule_text,
                "condition_json": record.condition_json,
                "effect_json": record.effect_json,
                "confidence": record.confidence,
                "usage_count": record.usage_count,
                "last_validated_at": record.last_validated_at,
                "tested_count": record.tested_count,
                "success_count": record.success_count,
                "failure_count": record.failure_count,
                "last_used_at": record.last_used_at,
                "status": record.status,
                "supporting_evidence_count": record.supporting_evidence_count,
                "contradicting_evidence_count": record.contradicting_evidence_count,
                "failure_contexts_json": record.failure_contexts_json,
                "priority": record.priority,
                "specificity_score": record.specificity_score,
                "origin_type": record.origin_type,
                "parent_rule_id": record.parent_rule_id,
                "last_success_at": record.last_success_at,
                "last_failure_at": record.last_failure_at,
            }
            for record in rule_records
        ]
        agent_payload["rule_candidates"] = [
            {
                "candidate_id": record.candidate_id,
                "candidate_key": record.candidate_key,
                "rule_text": record.rule_text,
                "confidence": record.confidence,
                "origin_type": record.origin_type,
                "support_count": record.support_count,
                "status": record.status,
                "created_at": record.created_at,
                "updated_at": record.updated_at,
            }
            for record in engine.memory_store.list_rule_candidates(
                agent.agent_id, limit=5
            )
        ]
        agent_payload["top_trust"] = [
            {
                "target_id": target_id,
                "trust": trust,
                "familiarity": agent.familiarity_of(target_id),
                "resentment": agent.resentment_of(target_id),
                "attachment": agent.attachment_of(target_id),
            }
            for target_id, trust in trust_pairs[:5]
        ]
        if (
            hasattr(agent, "metacognitive_monitor")
            and agent.metacognitive_monitor is not None
        ):
            agent_payload["metacognitive_status"] = {
                "current_strategy": agent.metacognitive_monitor.current_strategy,
                "strategies": {
                    name: {
                        "success_count": s.success_count,
                        "failure_count": s.failure_count,
                        "avg_reward": round(s.avg_reward, 4),
                    }
                    for name, s in agent.metacognitive_monitor.strategies.items()
                },
                "is_well_calibrated": agent.metacognitive_monitor.is_well_calibrated,
            }
        if hasattr(agent, "redstone_learner") and agent.redstone_learner is not None:
            agent_payload["redstone_patterns"] = [
                {
                    "pattern_id": p.pattern_id,
                    "confidence": round(p.confidence, 4),
                    "observed_count": p.observed_count,
                }
                for p in agent.redstone_learner.patterns.values()
            ]
        
        # Phase 43-50: Narrative and Emotional data
        agent_payload["emotions"] = {
            "fear": round(agent.fear, 4),
            "joy": round(agent.joy, 4),
            "grief": round(agent.grief, 4),
            "anger": round(agent.anger, 4),
            "despair": round(agent.despair, 4),
            "curiosity": round(agent.curiosity, 4),
            "calm": round(agent.calm, 4),
        }
        if hasattr(agent, "narrative_self") and agent.narrative_self is not None:
            identity_traits = getattr(agent.narrative_self, "identity_traits", {})
            agent_payload["narrative_identity"] = {
                "ego_strength": round(identity_traits.get("ego_strength", 0.5), 4),
                "is_in_crisis": identity_traits.get("is_in_crisis", 0.0) > 0.5,
                "narrative_death": identity_traits.get("narrative_death", 0.0) > 0.5,
                "dominant_trait": identity_traits.get("core", "unknown"),
                "resonance": round(getattr(agent.narrative_self, "resonance_filter", lambda x, y: 1.0)(1.0, None), 4),
            }
        
        # Alliances for this agent
        if hasattr(engine, "coalition_negotiator"):
            alliances = engine.coalition_negotiator.get_active_alliances_for(agent.agent_id)
            agent_payload["alliances"] = [
                {
                    "members": list(a.members),
                    "trust_pool": round(a.trust_pool, 4),
                    "is_stable": a.active
                }
                for a in alliances
            ]
        
        agents_payload.append(agent_payload)

    recent_events = engine.memory_store.list_recent_events(limit=recent_event_limit)
    return {
        "tick": world.tick,
        "hour_of_day": world.hour_of_day,
        "is_night": world.is_night,
        "scenario_name": engine.config.scenario_name,
        "world": world.to_dict(),
        "agents": agents_payload,
        "metrics": {
            "investigations_confirmed": metrics.investigations_confirmed,
            "false_alarms": metrics.false_alarms,
            "curiosity_precision": metrics.curiosity_precision,
            "goal_changes": metrics.goal_changes,
            "goal_churn_rate": metrics.goal_churn_rate,
            "belief_influenced_actions": metrics.belief_influenced_actions,
            "belief_influence_rate": metrics.belief_influence_rate,
            "rule_influenced_actions": metrics.rule_influenced_actions,
            "rule_influence_rate": metrics.rule_influence_rate,
            "total_actions": metrics.total_actions,
            "conflict_events": metrics.conflict_events,
            "conflict_rate": metrics.conflict_rate,
            "survival_rate": metrics.survival_rate,
            "stability_score": metrics.stability_score,
            "active_rules": metrics.active_rules,
            "rule_specialization_count": metrics.rule_specialization_count,
            "direct_experience_rules_created": metrics.direct_experience_rules_created,
            "temporal_rules_created": metrics.temporal_rules_created,
            "rule_reuse_rate": metrics.rule_reuse_rate,
            "average_rule_specificity": metrics.average_rule_specificity,
            "average_plan_success_rate": metrics.average_plan_success_rate,
            "overgeneralized_rules_deprecated": metrics.overgeneralized_rules_deprecated,
            "context_sensitive_decision_rate": metrics.context_sensitive_decision_rate,
            "trust_distribution": metrics.trust_distribution,
        },
        "recent_events": [
            {
                "tick": event.tick,
                "location": event.location,
                "agents_involved": event.agents_involved,
                "event_type": event.event_type,
                "emotional_intensity": event.emotional_intensity,
                "summary": event.summary,
                "metadata": event.metadata,
            }
            for event in recent_events
        ],
        "metrics": {
            "stability_score": round(engine.metrics.get("stability", 0.85), 4) if hasattr(engine, "metrics") else 0.85,
            "conflict_rate": round(engine.metrics.get("conflict_level", 0.12), 4) if hasattr(engine, "metrics") else 0.12,
            "survival_rate": round(sum(1 for a in engine.agents if a.is_alive) / max(1, len(engine.agents)), 4),
            "cultural_volatility": round(1.0 if getattr(getattr(engine, "cultural_revolution", object()), "upheaval_active", False) else 0.0, 4),
            "proto_agi_readiness": round(getattr(engine, "readiness_score", 0.42), 4) if hasattr(engine, "readiness_score") else 0.42,
        },
        # Phase 20-22: Collective cognitive state
        "collective_mind": {
            "active_norms": [
                {"rule": n.rule, "strength": round(n.strength, 4)}
                for n in getattr(
                    engine, "emergent_norms_engine", object()
                ).get_active_norms()
            ]
            if hasattr(engine, "emergent_norms_engine")
            else [],
            "language_drift_generation": getattr(engine.language_drift, "generation", 0)
            if hasattr(engine, "language_drift")
            else 0,
            "language_drifted_tokens": list(
                getattr(engine.language_drift, "drifted_tokens", {}).keys()
            )
            if hasattr(engine, "language_drift")
            else [],
            "rituals": [
                {
                    "name": r.name,
                    "steps": r.steps,
                    "transmissions": r.transmission_count,
                }
                for r in getattr(
                    engine, "ritual_transmission", object()
                ).rituals.values()
            ]
            if hasattr(engine, "ritual_transmission")
            else [],
            "redstone_projects": [
                {
                    "project_id": p.project_id,
                    "pattern_id": p.pattern_id,
                    "status": p.status,
                    "members": list(p.members),
                }
                for p in getattr(
                    engine, "redstone_project_manager", object()
                ).projects.values()
            ]
            if hasattr(engine, "redstone_project_manager")
            else [],
            "active_myth": next((m.name for m in engine.myth_engine.get_resonant_myths()), "None") if hasattr(engine, "myth_engine") else "None",
            "myth_cycles": len(engine.myth_engine.myths) if hasattr(engine, "myth_engine") else 0,
            "alliances_count": len(engine.coalition_negotiator.alliances) if hasattr(engine, "coalition_negotiator") else 0,
            "cultural_volatility": round(1.0 if engine.cultural_revolution.upheaval_active else 0.0, 4) if hasattr(engine, "cultural_revolution") else 0.0,
        },
    }


def write_snapshot(
    engine: "SimulationEngine", output_path: Path, recent_event_limit: int = 20
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            build_snapshot(engine, recent_event_limit=recent_event_limit), indent=2
        ),
        encoding="utf-8",
    )
    return output_path
