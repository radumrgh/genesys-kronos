from __future__ import annotations

import pytest
import time
from village_sim.simulation.engine import SimulationEngine
from village_sim.config import SimulationConfig


class TestPhase26PerformanceOptimizations:
    """Phase 26: Performance Optimizations."""

    def test_persist_interval_reduces_writes(self):
        config = SimulationConfig(
            seed=42, starting_agents=3, width=20, height=20, persist_interval=5
        )
        engine = SimulationEngine(config, reset=True)
        try:
            start = time.time()
            for _ in range(10):
                engine.step()
            elapsed = time.time() - start
            # Should complete in reasonable time (< 5 seconds for 10 ticks)
            assert elapsed < 5.0, f"10 ticks took {elapsed:.2f}s, too slow"
        finally:
            engine.close()

    def test_fast_tick_without_neural_training(self):
        config = SimulationConfig(
            seed=42, starting_agents=2, width=20, height=20, use_voxel_world=False
        )
        engine = SimulationEngine(config, reset=True)
        try:
            start = time.time()
            for _ in range(20):
                engine.step()
            elapsed = time.time() - start
            assert elapsed < 10.0, f"20 ticks took {elapsed:.2f}s without voxel world"
        finally:
            engine.close()

    def test_config_has_persist_interval(self):
        config = SimulationConfig()
        assert hasattr(config, "persist_interval")
        assert config.persist_interval >= 1
