from __future__ import annotations

import gc
import shutil
import tempfile
from pathlib import Path

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.metrics import compute_metrics
from village_sim.simulation.evaluation import build_proto_agi_scorecard


class TestBenchmarkV2Metrics:
    """Phase 20-22 metrics should be present in MetricsSummary."""

    def test_metrics_include_protoagi_fields(self):
        temp_dir = tempfile.mkdtemp()
        try:
            config = SimulationConfig(
                database_path=Path(temp_dir) / "metrics.db",
                seed=42,
                starting_agents=3,
                width=20,
                height=20,
            )
            engine = SimulationEngine(config, reset=True)
            try:
                for _ in range(10):
                    engine.step()
                metrics = compute_metrics(engine)
                assert hasattr(metrics, "strategy_switch_rate")
                assert hasattr(metrics, "norm_crystallization_count")
                assert hasattr(metrics, "language_drift_tokens")
                assert hasattr(metrics, "redstone_patterns_discovered")
                assert hasattr(metrics, "metacognitive_calibration_score")
                assert hasattr(metrics, "cultural_transmission_count")
            finally:
                engine.close()
                gc.collect()
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_protoagi_scorecard_includes_new_targets(self):
        mean_metrics = {
            "survival_rate": 0.95,
            "rule_influence_rate": 0.20,
            "active_rules": 15.0,
            "direct_experience_rules_created": 25.0,
            "context_sensitive_decision_rate": 0.30,
            "curiosity_precision": 0.30,
            "goal_churn_rate": 0.15,
            "strategy_switch_rate": 0.10,
            "norm_crystallization_count": 2.0,
            "metacognitive_calibration_score": 0.60,
        }
        scorecard = build_proto_agi_scorecard(mean_metrics)
        assert scorecard["gates_passed"] >= 8
        assert scorecard["gates_total"] == 10
        assert "strategy_switch_rate" in scorecard["checks"]
        assert "norm_crystallization_count" in scorecard["checks"]
