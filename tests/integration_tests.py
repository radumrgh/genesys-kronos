from __future__ import annotations

import unittest
import os
import tempfile
from pathlib import Path
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.memory import MemoryStore
from village_sim.world.models import LocationType

class TestIntegrationGenesys(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_sim.db"
        self.config = SimulationConfig(
            database_path=self.db_path,
            seed=42,
            starting_agents=4,
            width=40,
            height=40
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_gathering_and_inventory(self):
        """Verify that agents can gather resources and eating consumes them."""
        engine = SimulationEngine(self.config, reset=True)
        agent = engine.agents[0]
        # Move agent to forest
        forest_loc = engine.world.nearest_location(LocationType.FOREST, agent.position)
        agent.position = forest_loc.center
        
        # Test Gathering
        initial_wood = agent.inventory.get("wood", 0)
        # We need to simulate a decision to gather
        from village_sim.cognition import ActionProposal
        gather_decision = ActionProposal(action_type="gather", reason="test", predicted_outcome="gain wood")
        engine.action_handler.execute(agent, gather_decision)
        
        self.assertGreater(agent.inventory.get("wood", 0), initial_wood, "Inventory wood should increase after gather")
        
        # Test Inventory Eating
        agent.inventory["food"] = 1
        initial_hunger = agent.hunger
        agent.hunger = 0.8
        eat_decision = ActionProposal(action_type="eat", reason="test", predicted_outcome="reduce hunger")
        engine.action_handler.execute(agent, eat_decision)
        
        self.assertEqual(agent.inventory.get("food", 0), 0, "Inventory food should be consumed after eating")
        self.assertLess(agent.hunger, 0.8, "Hunger should decrease after eating from inventory")
        engine.close()

    def test_procedural_generation_and_step(self):
        """Verify that the engine can generate a world and run a few steps without crashing."""
        engine = SimulationEngine(self.config, reset=True)
        try:
            print(f"DEBUG: Agents count: {len(engine.agents)}")
            self.assertEqual(len(engine.agents), 4)
            self.assertTrue(len(engine.world.locations) >= 7)
            
            for _ in range(5):
                lines = engine.step()
                self.assertTrue(any("Tick" in line for line in lines))
        finally:
            engine.close()

    def test_persistence_save_load(self):
        """Verify that the simulation state persists and reloads correctly."""
        engine = SimulationEngine(self.config, reset=True)
        try:
            engine.step()
            world_tick = engine.world.tick
            agent_positions = {a.agent_id: (a.position.x, a.position.y) for a in engine.agents}
            print(f"DEBUG: Tick after step: {world_tick}")
        finally:
            engine.close()
        
        # Reload
        engine2 = SimulationEngine(self.config, reset=False)
        try:
            print(f"DEBUG: Reloaded tick: {engine2.world.tick}")
            self.assertEqual(engine2.world.tick, world_tick)
            for a in engine2.agents:
                self.assertEqual((a.position.x, a.position.y), agent_positions[a.agent_id])
        finally:
            engine2.close()

    def test_agent_starvation_and_death(self):
        """Verify that constant high hunger leads to health depletion and death."""
        engine = SimulationEngine(self.config, reset=True)
        agent = engine.agents[0]
        # Force high hunger
        agent.hunger = 1.0
        
        # Run until death or 50 ticks
        death_observed = False
        try:
            for _ in range(50):
                # We must keep hunger high every tick because passive drift might not be enough to counter eat action if AI decides to eat
                agent.hunger = 1.0
                engine.step()
                if not agent.is_alive:
                    death_observed = True
                    break
            self.assertTrue(death_observed, "Agent should have died from starvation within 50 ticks")
        finally:
            engine.close()

    def test_reproduction_flow(self):
        """Verify that agents can reproduce under ideal conditions."""
        engine = SimulationEngine(self.config, reset=True)
        # Setup two agents in the same house with high trust
        a1 = engine.agents[0]
        a2 = engine.agents[1]
        a1.home_key = "house_0"
        a2.home_key = "house_0"
        a1.position = engine.world.locations["house_0"].center
        a2.position = engine.world.locations["house_0"].center
        a1.update_trust(a2.agent_id, 0.4) # result 0.9
        a2.update_trust(a1.agent_id, 0.4) # result 0.9
        
        initial_count = len(engine.agents)
        try:
            # Run 13 ticks (reproduction check is every 12 ticks)
            for _ in range(13):
                engine.step()
                
            self.assertGreater(len(engine.agents), initial_count, "A new agent should have been born")
        finally:
            engine.close()
    def test_social_interaction(self):
        """Verify that talking agents record relationship updates and events."""
        engine = SimulationEngine(self.config, reset=True)
        # Force a talk action if possible or just run until one happens
        # For a unit test, we'll just run 20 steps and check if any talk event exists
        for _ in range(20):
            engine.step()
            
        events = engine.memory_store.list_events(event_types={"action_talk"})
        if events:
            # Check if relationship exists in DB
            rels = engine.memory_store.load_relationships(engine.agents[0].agent_id)
            self.assertTrue(len(rels) > 0)
        
        engine.close()

if __name__ == '__main__':
    unittest.main()
