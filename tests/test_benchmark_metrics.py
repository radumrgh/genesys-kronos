from __future__ import annotations

import pytest

from village_sim.config import SimulationConfig
from village_sim.memory.models import MemoryEvent
from village_sim.simulation.benchmark import run_benchmarks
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


def test_benchmark_payload_reports_its_own_runs(tmp_path):
    config = SimulationConfig(
        database_path=tmp_path / "bench.db", starting_agents=3, width=20, height=20
    )
    payload = run_benchmarks(
        base_config=config,
        ticks=8,
        seeds=[7],
        scenario_names=["C"],
        output_path=tmp_path / "out.json",
    )
    run = payload["scenarios"]["C"]["runs"][0]["metrics"]
    summary = payload["evaluation_summary"]["C"]
    assert 0 < run["wellbeing"] <= 1
    assert summary["wellbeing"] == pytest.approx(run["wellbeing"], abs=1e-4)
    assert summary["survival_rate"] == run["survival_rate"] == 1.0
    checks = payload["behaviour_checks"]["C"]
    assert checks["checks"]["survival_rate"]["passed"] is True
    assert summary["behaviour_checks_passed"] == checks["passed"]
