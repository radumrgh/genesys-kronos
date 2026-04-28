from __future__ import annotations

import pytest
from village_sim.simulation.evaluation import (
    build_proto_agi_scorecard,
    PROTO_AGI_TARGETS,
)
from village_sim.simulation.benchmark import run_benchmarks
from village_sim.config import SimulationConfig
from pathlib import Path
import tempfile


class TestPhase24ProtoAGIScorecard:
    """Phase 24: Proto-AGI Scorecard v2."""

    def test_scorecard_has_all_targets(self):
        targets = PROTO_AGI_TARGETS
        assert "survival_rate" in targets
        assert "rule_influence_rate" in targets
        assert "curiosity_precision" in targets
        assert "goal_churn_rate" in targets
        assert "strategy_switch_rate" in targets

    def test_scorecard_evaluation(self):
        fake_metrics = {
            "survival_rate": 0.85,
            "stability_score": 0.6,
            "rule_influence_rate": 0.15,
            "curiosity_precision": 0.4,
            "goal_churn_rate": 0.25,
            "belief_influence_rate": 0.1,
            "average_plan_success_rate": 0.7,
            "active_rules": 5,
        }
        scorecard = build_proto_agi_scorecard(fake_metrics)
        assert scorecard["gates_total"] == len(PROTO_AGI_TARGETS)
        assert scorecard["gates_passed"] >= 0
        assert scorecard["readiness_score"] >= 0.0

    def test_benchmark_generates_scorecard(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "bench.db"
            config = SimulationConfig(
                database_path=db, seed=7, starting_agents=3, width=20, height=20
            )
            result = run_benchmarks(
                base_config=config,
                ticks=20,
                seeds=[7],
                scenario_names=["C"],
            )
            assert "scenarios" in result
            scenario = result["scenarios"]["C"]
            assert "aggregate" in scenario
            assert "proto_agi_scorecards" in result
