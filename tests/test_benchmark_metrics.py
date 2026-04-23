from __future__ import annotations

import pytest

from village_sim.memory.models import MemoryEvent
from village_sim.simulation.evaluation import (
    build_proto_agi_scorecard,
    summarize_benchmark_payload,
)
from village_sim.simulation.metrics import compute_metrics


def _record_event(mock_engine, **kwargs) -> None:
    mock_engine.memory_store.record_event(
        MemoryEvent(
            tick=kwargs.get("tick", 1),
            location=kwargs.get("location", "well"),
            agents_involved=kwargs.get(
                "agents_involved", [mock_engine.agents[0].agent_id]
            ),
            event_type=kwargs["event_type"],
            emotional_intensity=kwargs.get("emotional_intensity", 0.2),
            summary=kwargs.get("summary", kwargs["event_type"]),
            metadata=kwargs.get("metadata", {}),
        )
    )


def test_compute_metrics_reports_learning_signal_quality(mock_engine):
    agent = mock_engine.agents[0]
    mock_engine.world.tick = 10
    for current in mock_engine.agents:
        current.plan_success_rate = 0.5

    _record_event(
        mock_engine,
        tick=1,
        location="forest",
        event_type="noise_in_forest",
        summary="A real signal in the forest.",
    )
    _record_event(
        mock_engine,
        tick=2,
        location="forest",
        event_type="action_investigate",
        summary="Investigates the forest noise.",
    )
    _record_event(
        mock_engine,
        tick=5,
        location="meadow",
        event_type="action_investigate",
        summary="Investigates a weak lead.",
    )
    _record_event(
        mock_engine,
        tick=6,
        location="field",
        event_type="action_gather",
        summary="Gathers based on a belief.",
        metadata={"decision_trace": {"belief_modifier": 0.12}},
    )
    _record_event(
        mock_engine,
        tick=7,
        location="forest",
        event_type="action_move",
        summary="Moves because a learned rule fires.",
        metadata={
            "decision_trace": {
                "belief_modifier": 0.0,
                "rule_modifier": 0.22,
                "applied_rules": ["avoid_forest_at_night"],
            },
            "context_tags": {"is_night": True},
        },
    )
    _record_event(
        mock_engine,
        tick=8,
        location="well",
        event_type="goal_change",
        summary="Changes goal once.",
    )
    _record_event(
        mock_engine,
        tick=9,
        location="well",
        event_type="goal_change",
        summary="Changes goal twice.",
    )

    mock_engine.memory_store.upsert_rule(
        agent_id=agent.agent_id,
        rule_text="avoid_forest_at_night",
        condition_json={"is_night": True},
        effect_json={"action": "avoid_forest"},
        confidence=0.7,
        last_validated_at=10,
        usage_increment=2,
        status="active",
        specificity_score=0.8,
    )
    mock_engine.memory_store.upsert_rule(
        agent_id=agent.agent_id,
        rule_text="rest_when_tired",
        condition_json={"fatigue_above": 0.7},
        effect_json={"action": "rest"},
        confidence=0.6,
        last_validated_at=10,
        usage_increment=1,
        status="active",
        specificity_score=0.4,
    )

    metrics = compute_metrics(mock_engine)

    assert metrics.total_actions == 4
    assert metrics.investigations_confirmed == 1
    assert metrics.false_alarms == 1
    assert metrics.curiosity_precision == pytest.approx(0.5)
    assert metrics.goal_changes == 2
    assert metrics.goal_churn_rate == pytest.approx(0.5)
    assert metrics.belief_influence_rate == pytest.approx(0.25)
    assert metrics.rule_influence_rate == pytest.approx(0.25)
    assert metrics.active_rules == 2
    assert metrics.rule_reuse_rate == pytest.approx(0.5)
    assert metrics.average_plan_success_rate == pytest.approx(0.5)
    assert metrics.context_sensitive_decision_rate == pytest.approx(0.25)


def test_proto_agi_scorecard_uses_new_metrics():
    mean_metrics = {
        "survival_rate": 0.92,
        "rule_influence_rate": 0.18,
        "active_rules": 14.0,
        "direct_experience_rules_created": 24.0,
        "context_sensitive_decision_rate": 0.31,
        "curiosity_precision": 0.29,
        "goal_churn_rate": 0.18,
        "rule_reuse_rate": 0.44,
        "average_plan_success_rate": 0.71,
        "stability_score": 0.81,
        "false_alarms": 8.0,
        "rule_specialization_count": 6.0,
        # Phase 20-22 metrics required for perfect score
        "strategy_switch_rate": 0.10,
        "norm_crystallization_count": 2.0,
        "metacognitive_calibration_score": 0.60,
    }
    payload = {
        "scenarios": {
            "F": {
                "aggregate": {
                    "mean": mean_metrics,
                }
            }
        }
    }

    scorecard = build_proto_agi_scorecard(mean_metrics)
    summary = summarize_benchmark_payload(payload)

    assert scorecard["gates_passed"] == scorecard["gates_total"] == 10
    assert scorecard["readiness_score"] == pytest.approx(1.0)
    assert scorecard["failing_gates"] == []
    assert summary["F"]["curiosity_precision"] == pytest.approx(0.29)
    assert summary["F"]["goal_churn_rate"] == pytest.approx(0.18)
    assert summary["F"]["rule_influence_rate"] == pytest.approx(0.18)
    assert summary["F"]["proto_agi_readiness"] == pytest.approx(1.0)
    assert summary["F"]["proto_agi_gates_passed"] == pytest.approx(10.0)
