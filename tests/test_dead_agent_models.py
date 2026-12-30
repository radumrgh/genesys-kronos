from __future__ import annotations

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine


def test_models_of_dead_agents_are_dropped(tmp_path):
    """Nothing reads a dead agent's networks, so they must not keep training."""
    engine = SimulationEngine(
        SimulationConfig(
            database_path=tmp_path / "village.db",
            seed=7,
            starting_agents=4,
            enable_parallel_tasks=False,
        ),
        reset=True,
    )
    try:
        for _ in range(10):  # the meta-learner is first built on tick 10
            engine.step()
        victim = engine.agents[0]
        assert engine.forward_model_manager.get(victim.agent_id) is not None
        assert engine.deep_meta_manager.get(victim.agent_id) is not None

        victim.is_alive = False
        for _ in range(2):
            engine.step()

        assert engine.forward_model_manager.get(victim.agent_id) is None
        assert engine.deep_meta_manager.get(victim.agent_id) is None
        survivor = next(a for a in engine.agents if a.is_alive)
        assert engine.forward_model_manager.get(survivor.agent_id) is not None
    finally:
        engine.close()
