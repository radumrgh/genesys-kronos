from __future__ import annotations
import unittest
import tempfile
from pathlib import Path
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.cognition.tom import TheoryOfMind

class TestLevel3Social(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_social.db"
        self.config = SimulationConfig(
            database_path=self.db_path,
            seed=42,
            starting_agents=2,
            width=20,
            height=20,
            enable_rumor_propagation=True,
            rumor_base_spread_chance=1.0
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_strategic_rumor_selection(self):
        """Verify that an agent with low trust/high resentment chooses to deceive."""
        engine = SimulationEngine(self.config, reset=True)
        try:
            a1 = engine.agents[0]
            a2 = engine.agents[1]
            
            # Setup: a1 hates a2
            a1.role = "gossip_prone"
            a1.update_trust(a2.agent_id, -0.4) # result 0.1
            a1.update_resentment(a2.agent_id, 0.7)
            
            # Verify ToM should_deceive
            self.assertTrue(TheoryOfMind.should_deceive(a1, a2.agent_id))
            
            # Simulate a1 sharing a rumor to a2
            summary = engine.action_handler._share_top_belief_as_rumor(a1, a2)
            
            # Since it's intentional deception, it should be about safety
            print(f"DEBUG Rumor: {summary}")
            self.assertIsNotNone(summary)
            # Strategic rumors in our implementation are: forest/field/well is safe/abundance
            self.assertTrue("safe" in summary[0] or "abundance" in summary[0], "Strategic deception should give false positive info")
        finally:
            engine.close()

if __name__ == '__main__':
    unittest.main()
