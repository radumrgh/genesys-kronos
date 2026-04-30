from __future__ import annotations
import gc
import shutil
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.cognition.tom import TheoryOfMind


class TestLevel3Social(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_social.db"
        self.config = SimulationConfig(
            database_path=self.db_path,
            seed=42,
            starting_agents=2,
            width=20,
            height=20,
            enable_rumor_propagation=True,
            rumor_base_spread_chance=1.0,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_strategic_rumor_selection(self):
        """Verify that an agent with low trust/high resentment chooses to deceive."""
        engine = SimulationEngine(self.config, reset=True)
        try:
            a1 = engine.agents[0]
            a2 = engine.agents[1]

            # Setup: a1 hates a2
            a1.role = "gossip_prone"
            a1.update_trust(a2.agent_id, -0.4)  # result 0.1
            a1.update_resentment(a2.agent_id, 0.7)

            # Verify ToM should_deceive
            self.assertTrue(TheoryOfMind.should_deceive(a1, a2.agent_id))

            # Seed rng to guarantee spread_threshold check passes (0.40 < 0.46)
            engine.action_handler.rng = type(engine.action_handler.rng)(99)

            # Simulate a1 sharing a rumor to a2
            summary = engine.action_handler._share_top_belief_as_rumor(a1, a2)

            # Since it's intentional deception, it should fabricate a false rumor
            self.assertIsNotNone(summary)
            # Strategic rumors are fabricated; verify we got a non-empty summary string
            self.assertTrue(
                len(summary[0]) > 0,
                "Strategic deception should produce a rumor summary",
            )
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
