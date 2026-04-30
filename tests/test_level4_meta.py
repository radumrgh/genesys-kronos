from __future__ import annotations
import gc
import shutil
import unittest
import tempfile
from pathlib import Path
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.cognition.strategy import StrategyManager


class TestLevel4Meta(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_meta.db"
        self.config = SimulationConfig(
            database_path=self.db_path, seed=42, starting_agents=1, width=20, height=20
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_strategy_pivot(self):
        """Verify that an agent with low success rate pivots strategy."""
        engine = SimulationEngine(self.config, reset=True)
        try:
            agent = engine.agents[0]

            # Setup: Failing agent
            agent.strategy = "balanced"
            agent.plan_success_rate = 0.2

            # Trigger evaluation (normally every 5 ticks)
            engine.world.tick = 5
            pivot_log = StrategyManager.evaluate_strategy(agent, engine.rng)

            self.assertIsNotNone(pivot_log)
            self.assertNotEqual(agent.strategy, "balanced")
            self.assertEqual(
                agent.plan_success_rate, 0.5, "Success rate should reset after pivot"
            )
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
