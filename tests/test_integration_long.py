from __future__ import annotations

import gc
import shutil
import tempfile
from pathlib import Path

import pytest

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.cognition.metacognition import StrategySwitcher
from village_sim.cognition.cultural_evolution import LanguageDrift

pytestmark = pytest.mark.slow


class TestNormEmergence:
    """Phase 21: Norms should crystallize from repeated social interactions."""

    def test_norm_emergence_over_time(self):
        temp_dir = tempfile.mkdtemp()
        try:
            config = SimulationConfig(
                database_path=Path(temp_dir) / "norms.db",
                seed=42,
                starting_agents=5,
                width=20,
                height=20,
                forest_noise_chance=0.0,
                shortage_chance=0.0,
                conflict_chance=0.0,
            )
            engine = SimulationEngine(config, reset=True)
            try:
                for _ in range(10):
                    engine.step()

                for _ in range(6):
                    engine.emergent_norms_engine.observe_interaction(
                        "share", "success", ["a1", "a2"]
                    )

                norms = engine.emergent_norms_engine.get_active_norms()
                assert len(norms) >= 1, (
                    f"Expected at least 1 crystallized norm, got {len(norms)}"
                )
            finally:
                engine.close()
                gc.collect()
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestMetacognitionIntegration:
    """Phase 20: Strategy switching should occur after sustained poor performance."""

    def test_strategy_switch_on_failure(self):
        temp_dir = tempfile.mkdtemp()
        try:
            config = SimulationConfig(
                database_path=Path(temp_dir) / "meta.db",
                seed=42,
                starting_agents=3,
                width=20,
                height=20,
                forest_noise_chance=0.0,
                shortage_chance=0.0,
                conflict_chance=0.0,
            )
            engine = SimulationEngine(config, reset=True)
            try:
                agent = engine.agents[0]
                original = agent.controller_type

                monitor = agent.metacognitive_monitor
                for i in range(12):
                    monitor.record_outcome(original, success=False, tick=i)
                for i in range(12):
                    monitor.record_outcome("greedy", success=True, tick=i + 100)

                switch = StrategySwitcher.apply(agent, monitor)
                assert switch is not None, "Expected strategy switch recommendation"
                assert agent.controller_type == "greedy"
            finally:
                engine.close()
                gc.collect()
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestLanguageDrift:
    """Phase 21: Language should drift across simulated generations."""

    def test_language_drift_across_generations(self):
        rng = __import__("random").Random(42)
        drift = LanguageDrift(rng)
        all_changes = []
        for gen in range(3):
            for _ in range(100):
                drift.record_utterance(["hello", "friend", "food", "shelter"])
            for _ in range(20):
                drift.record_utterance(["archaic_word"])
            changes = drift.advance_generation()
            all_changes.extend(changes)
        assert drift.generation == 3
        assert len(all_changes) > 0 or len(drift.drifted_tokens) > 0
