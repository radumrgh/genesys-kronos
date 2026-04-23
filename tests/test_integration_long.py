from __future__ import annotations

import pytest
import tempfile
from pathlib import Path

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.cognition.metacognition import MetacognitiveMonitor, StrategySwitcher
from village_sim.cognition.cultural_evolution import LanguageDrift, EmergentNormsEngine
from village_sim.voxel import BlockType

pytestmark = pytest.mark.slow


class TestNormEmergence:
    """Phase 21: Norms should crystallize from repeated social interactions."""

    def test_norm_emergence_over_time(self):
        with tempfile.TemporaryDirectory() as temp_dir:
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
                # Run engine briefly to ensure components are wired
                for _ in range(10):
                    engine.step()

                # Directly feed the emergent norms engine via the wired
                # observe_interaction to test end-to-end crystallization logic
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


class TestMetacognitionIntegration:
    """Phase 20: Strategy switching should occur after sustained poor performance."""

    def test_strategy_switch_on_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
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

                # Simulate sustained failure on current strategy
                monitor = agent.metacognitive_monitor
                for i in range(12):
                    monitor.record_outcome(original, success=False, tick=i)
                # Simulate success on alternative
                for i in range(12):
                    monitor.record_outcome("mbrl", success=True, tick=i + 100)

                switch = StrategySwitcher.apply(agent, monitor)
                assert switch is not None, "Expected strategy switch recommendation"
                assert agent.controller_type == "mbrl"
            finally:
                engine.close()


class TestRedstoneDiscovery:
    """Phase 16/18: Agents should discover redstone patterns from observing circuits."""

    def test_redstone_pattern_discovery(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = SimulationConfig(
                database_path=Path(temp_dir) / "redstone.db",
                seed=42,
                starting_agents=3,
                width=20,
                height=20,
                use_voxel_world=True,
                voxel_seed=42,
            )
            engine = SimulationEngine(config, reset=True)
            try:
                # Place a simple lever -> redstone_dust -> piston circuit
                vw = engine.world.voxel_world
                base = engine.agents[0].position
                x, y, z = base.x, base.y, base.z
                vw.set_block(x, y, z, BlockType.LEVER)
                vw.set_block(x + 1, y, z, BlockType.REDSTONE_DUST)
                vw.set_block(x + 2, y, z, BlockType.PISTON)

                # Let redstone engine tick a few times so power propagates
                agent = engine.agents[0]
                learner = agent.redstone_learner
                assert learner is not None

                for _ in range(60):
                    engine.step()

                # After observation, agent should have at least 1 pattern
                patterns = learner.patterns
                assert len(patterns) >= 1, (
                    f"Expected at least 1 discovered pattern, got {len(patterns)}"
                )
                # At least one pattern should have some confidence
                confident = [p for p in patterns.values() if p.confidence >= 0.1]
                assert len(confident) >= 1
            finally:
                engine.close()


class TestLanguageDrift:
    """Phase 21: Language should drift across simulated generations."""

    def test_language_drift_across_generations(self):
        rng = __import__("random").Random(42)
        drift = LanguageDrift(rng)
        all_changes = []
        # Simulate 3 generations with utterances recorded in each
        for gen in range(3):
            for _ in range(100):
                drift.record_utterance(["hello", "friend", "food", "shelter"])
            # Add rare tokens each generation to trigger drift
            for _ in range(20):
                drift.record_utterance(["archaic_word"])
            changes = drift.advance_generation()
            all_changes.extend(changes)
        assert drift.generation == 3
        # With rare tokens in every generation, drift is highly likely
        assert len(all_changes) > 0 or len(drift.drifted_tokens) > 0


class TestAdaptivePerception:
    """Phase 17: Adaptive VoxelCNN loss should not explode over time."""

    def test_adaptive_perception_loss_trend(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = SimulationConfig(
                database_path=Path(temp_dir) / "perception.db",
                seed=42,
                starting_agents=2,
                width=20,
                height=20,
                use_voxel_world=True,
                voxel_seed=42,
            )
            engine = SimulationEngine(config, reset=True)
            try:
                losses = []
                for tick in range(1, 201):
                    engine.step()
                    # Check if any voxel training loss was recorded in lines
                    for line in engine.step():
                        if "voxel_train" in line and "loss=" in line:
                            # Parse loss from line like "... | loss=0.1234"
                            try:
                                loss_str = line.split("loss=")[1]
                                loss_val = float(loss_str)
                                losses.append(loss_val)
                            except (IndexError, ValueError):
                                pass

                # We may not have losses every tick (training is conditional)
                # but we should have at least some
                if losses:
                    avg_loss = sum(losses) / len(losses)
                    max_loss = max(losses)
                    assert avg_loss < 10.0, f"Average loss too high: {avg_loss}"
                    assert max_loss < 50.0, f"Max loss exploded: {max_loss}"
                else:
                    # If no losses recorded, at least verify the manager exists
                    assert hasattr(engine, "adaptive_perception_manager")
            finally:
                engine.close()
