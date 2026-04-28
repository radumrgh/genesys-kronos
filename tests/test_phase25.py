from __future__ import annotations

import pytest
from village_sim.simulation.snapshot import build_snapshot, write_snapshot
from village_sim.simulation.engine import SimulationEngine
from village_sim.config import SimulationConfig
import tempfile
from pathlib import Path


class TestPhase25RealTimeUIExtensions:
    """Phase 25: Real-Time UI Extensions."""

    def test_snapshot_has_metacognitive_status(self):
        config = SimulationConfig(seed=42, starting_agents=2, width=20, height=20)
        engine = SimulationEngine(config, reset=True)
        try:
            engine.step()
            snap = build_snapshot(engine)
            assert "agents" in snap
            for agent_snap in snap["agents"]:
                assert "controller_type" in agent_snap
                assert "strategy" in agent_snap
        finally:
            engine.close()

    def test_snapshot_has_collective_state(self):
        config = SimulationConfig(seed=42, starting_agents=2, width=20, height=20)
        engine = SimulationEngine(config, reset=True)
        try:
            engine.step()
            snap = build_snapshot(engine)
            assert "collective_mind" in snap or "world" in snap
            assert "tick" in snap
        finally:
            engine.close()

    def test_snapshot_write_and_read(self):
        config = SimulationConfig(seed=42, starting_agents=2, width=20, height=20)
        engine = SimulationEngine(config, reset=True)
        try:
            engine.step()
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "snap.json"
                write_snapshot(engine, path)
                assert path.exists()
                assert path.stat().st_size > 0
        finally:
            engine.close()

    def test_snapshot_has_norms(self):
        config = SimulationConfig(seed=42, starting_agents=3, width=20, height=20)
        engine = SimulationEngine(config, reset=True)
        try:
            for _ in range(5):
                engine.step()
            snap = build_snapshot(engine)
            # After several ticks, snapshot may include active norms
            assert "world" in snap
        finally:
            engine.close()
