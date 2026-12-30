from __future__ import annotations
import pytest
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.snapshot import build_snapshot

class TestSnapshotRegression:
    """Verify fixes for metrics consolidation."""

    def test_metrics_contain_consolidated_fields(self):
        config = SimulationConfig()
        engine = SimulationEngine(config, reset=True)
        try:
            # Advance simulation to generate some data
            for _ in range(5):
                engine.step()
            
            snap = build_snapshot(engine)
            metrics = snap["metrics"]
            
            # Check for fields that were previously overwritten or missing
            assert "investigations_confirmed" in metrics, "Missing investigations_confirmed in metrics"
            assert "goal_churn_rate" in metrics, "Missing goal_churn_rate in metrics"
            assert "active_rules" in metrics, "Missing active_rules in metrics"
            assert "trust_distribution" in metrics, "Missing trust_distribution in metrics"
        finally:
            engine.close()

    def test_no_duplicate_metrics_keys(self):
        # In Python dict literals, {a:1, a:2} is {a:2}.
        # Our fix consolidated them into one block.
        # This test is implicit in the previous one, but we can verify the structure.
        config = SimulationConfig()
        engine = SimulationEngine(config, reset=True)
        try:
            snap = build_snapshot(engine)
            # If the bug was present, investigations_confirmed would be missing because 
            # the second 'metrics' key (hardcoded) would overwrite the first one.
            assert "investigations_confirmed" in snap["metrics"]
        finally:
            engine.close()
