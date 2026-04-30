from __future__ import annotations

import tempfile
from pathlib import Path

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine


class TestPersistencePhase2022:
    """Phase 20-22 state should survive engine close and reopen."""

    def test_metacognition_persistence(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            db_path = Path(temp_dir) / "persist.db"
            config = SimulationConfig(
                database_path=db_path,
                seed=42,
                starting_agents=3,
                width=20,
                height=20,
            )
            engine = SimulationEngine(config, reset=True)
            try:
                for _ in range(10):
                    engine.step()
                # Record some metacognitive data
                agent = engine.agents[0]
                agent.metacognitive_monitor.record_outcome(
                    "cognitive", success=True, reward=1.0, tick=1
                )
                original_strategies = dict(agent.metacognitive_monitor.strategies)
            finally:
                engine.close()

            # Re-open engine without reset
            engine2 = SimulationEngine(config, reset=False)
            try:
                agent2 = next(a for a in engine2.agents if a.agent_id == agent.agent_id)
                assert agent2.metacognitive_monitor is not None
                assert "cognitive" in agent2.metacognitive_monitor.strategies
                assert (
                    agent2.metacognitive_monitor.strategies["cognitive"].success_count
                    == original_strategies["cognitive"].success_count
                )
            finally:
                engine2.close()

    def test_cultural_evolution_persistence(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            db_path = Path(temp_dir) / "persist.db"
            config = SimulationConfig(
                database_path=db_path,
                seed=42,
                starting_agents=3,
                width=20,
                height=20,
            )
            engine = SimulationEngine(config, reset=True)
            try:
                for _ in range(10):
                    engine.step()
                # Seed some cultural state
                engine.emergent_norms_engine.observe_interaction(
                    "share", "success", ["a1", "a2"]
                )
                engine.language_drift.record_utterance(["hello"])
                original_norms = len(engine.emergent_norms_engine.get_active_norms())
                original_drift = len(engine.language_drift.drifted_tokens)
            finally:
                engine.close()

            engine2 = SimulationEngine(config, reset=False)
            try:
                assert (
                    len(engine2.emergent_norms_engine.get_active_norms())
                    == original_norms
                )
                assert len(engine2.language_drift.drifted_tokens) == original_drift
            finally:
                engine2.close()
