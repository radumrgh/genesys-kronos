"""What a real engine run must show about drives, plans, food and talk."""

from __future__ import annotations

import pytest

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine


@pytest.fixture
def make_engine(tmp_path):
    engines = []

    def make(**overrides):
        settings = {
            "database_path": tmp_path / f"v{len(engines)}.db",
            "seed": 7,
            "persist_interval": 10_000,
            "enable_parallel_tasks": False,
        }
        engine = SimulationEngine(SimulationConfig(**{**settings, **overrides}), reset=True)
        engines.append(engine)
        return engine

    yield make
    for engine in engines:
        engine.close()


def test_a_run_leaves_the_survival_drives_alone(make_engine):
    """Walking scores badly every tick; that must not wear down hunger and fatigue."""
    engine = make_engine()
    before = {
        (a.agent_id, trait): a.genetic_weights[trait]
        for a in engine.agents
        for trait in ("hunger", "fatigue")
    }
    for _ in range(40):  # evolution, the one remaining slow drift, starts at tick 50
        engine.step()
    after = {
        (a.agent_id, trait): a.genetic_weights[trait]
        for a in engine.agents
        for trait in ("hunger", "fatigue")
        if (a.agent_id, trait) in before
    }
    assert after == pytest.approx(before, abs=0.2)
