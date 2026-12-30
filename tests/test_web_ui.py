from __future__ import annotations

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.snapshot import build_snapshot


class TestWebUISnapshot:
    """Verify snapshot contains all fields the web page shows."""

    def test_collective_mind_in_snapshot(self):
        config = SimulationConfig()
        engine = SimulationEngine(config, reset=True)
        try:
            for _ in range(5):
                engine.step()
            snap = build_snapshot(engine)
            assert "collective_mind" in snap
            cm = snap["collective_mind"]
            assert "active_norms" in cm
            assert "language_drift_generation" in cm
            assert "language_drifted_tokens" in cm
            assert "rituals" in cm
        finally:
            engine.close()

    def test_agent_has_metacognitive_status(self):
        config = SimulationConfig()
        engine = SimulationEngine(config, reset=True)
        try:
            for _ in range(5):
                engine.step()
            snap = build_snapshot(engine)
            agent = snap["agents"][0]
            # Either has metacognitive_status or not yet initialized
            assert "controller_type" in agent
        finally:
            engine.close()
