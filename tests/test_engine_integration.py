from __future__ import annotations

import gc
import shutil
import tempfile
import unittest
from pathlib import Path

from village_sim.cognition import ActionProposal
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.world.models import LocationType


class TestIntegrationGenesys(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_sim.db"
        self.config = SimulationConfig(
            database_path=self.db_path,
            seed=42,
            starting_agents=4,
            width=40,
            height=40,
            forest_noise_chance=0.0,
            shortage_chance=0.0,
            conflict_chance=0.0,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_engine(self, reset: bool = True) -> SimulationEngine:
        return SimulationEngine(self.config, reset=reset)

    def test_gathering_and_inventory(self) -> None:
        """Agents can gather wood and consume inventory food."""
        engine = self._make_engine()
        try:
            agent = engine.agents[0]
            forest_loc = engine.world.nearest_location(
                LocationType.FOREST, agent.position
            )
            assert forest_loc is not None
            agent.position = forest_loc.center

            initial_wood = agent.inventory.get("wood", 0)
            gather_decision = ActionProposal(
                action_type="gather",
                reason="integration test",
                predicted_outcome="gain wood",
            )
            engine.action_handler.execute(agent, gather_decision)
            self.assertGreater(agent.inventory.get("wood", 0), initial_wood)

            agent.inventory["food"] = 1
            agent.hunger = 0.8
            eat_decision = ActionProposal(
                action_type="eat",
                reason="integration test",
                predicted_outcome="reduce hunger",
            )
            engine.action_handler.execute(agent, eat_decision)
            self.assertEqual(agent.inventory.get("food", 0), 0)
            self.assertLess(agent.hunger, 0.8)
        finally:
            engine.close()

    def test_procedural_generation_and_step(self) -> None:
        """The engine builds a valid world and advances ticks cleanly."""
        engine = self._make_engine()
        try:
            required_locations = {
                "well",
                "tavern",
                "field",
                "forest",
                "quarry",
                "meadow",
            }
            self.assertEqual(len(engine.agents), 4)
            self.assertTrue(required_locations.issubset(engine.world.locations))

            for expected_tick in range(1, 6):
                lines = engine.step()
                self.assertEqual(engine.world.tick, expected_tick)
                self.assertTrue(any("Tick" in line for line in lines))
        finally:
            engine.close()

    def test_persistence_save_load(self) -> None:
        """World and agent positions survive a save/load cycle."""
        engine = self._make_engine()
        try:
            engine.step()
            world_tick = engine.world.tick
            agent_positions = {
                agent.agent_id: (agent.position.x, agent.position.y)
                for agent in engine.agents
            }
        finally:
            engine.close()

        engine2 = self._make_engine(reset=False)
        try:
            self.assertEqual(engine2.world.tick, world_tick)
            for agent in engine2.agents:
                self.assertEqual(
                    (agent.position.x, agent.position.y),
                    agent_positions[agent.agent_id],
                )
        finally:
            engine2.close()

    def test_extreme_hunger_applies_survival_pressure(self) -> None:
        """Extreme hunger should trigger survival actions and intermittent health loss."""
        engine = self._make_engine()
        try:
            agent = engine.agents[0]
            initial_health = agent.health
            health_history: list[float] = []
            action_history: list[str] = []

            for _ in range(12):
                agent.hunger = 1.0
                agent.inventory["food"] = 0
                engine.step()
                health_history.append(agent.health)
                action_history.append(agent.last_action)

            self.assertLess(min(health_history), initial_health)
            self.assertIn("eat", action_history)
            self.assertTrue(agent.is_alive)
        finally:
            engine.close()

    def test_reproduction_flow(self) -> None:
        """Nearby adult agents with strong attachment can produce a child."""
        engine = self._make_engine()
        try:
            a1 = engine.agents[0]
            a2 = engine.agents[1]
            shared_home = "house_0"
            shared_position = engine.world.locations[shared_home].center

            a1.gender = "female"
            a2.gender = "male"
            a1.home_key = shared_home
            a2.home_key = shared_home
            a1.position = shared_position
            a2.position = shared_position
            a1.age = 60
            a2.age = 60
            a1.energy = 0.9
            a2.energy = 0.9
            a1.health = 0.9
            a2.health = 0.9
            a1.inventory["food"] = 8
            a2.inventory["food"] = 8
            a1.update_attachment(a2.agent_id, 0.9)
            a2.update_attachment(a1.agent_id, 0.9)
            engine._update_agent_grid()

            initial_count = len(engine.agents)
            decision = ActionProposal(
                action_type="reproduce",
                reason="integration test",
                predicted_outcome="a child is born",
            )
            result = engine.action_handler.execute(a1, decision)

            self.assertIn("birth", result)
            self.assertGreater(len(engine.agents), initial_count)
            birth_events = engine.memory_store.list_events(event_types={"agent_birth"})
            self.assertEqual(len(birth_events), 1)
        finally:
            engine.close()

    def test_talk_persists_relationship_updates(self) -> None:
        """Talking records a social event and persists relationship changes."""
        engine = self._make_engine()
        try:
            speaker = engine.agents[0]
            listener = engine.agents[1]
            shared_position = engine.world.locations["well"].center
            speaker.position = shared_position
            listener.position = shared_position

            decision = ActionProposal(
                action_type="talk",
                reason="integration test",
                predicted_outcome="relationship improves",
                target_agent_id=listener.agent_id,
            )
            engine.action_handler.execute(speaker, decision)

            events = engine.memory_store.list_events(event_types={"action_talk"})
            self.assertEqual(len(events), 1)
            relationships = engine.memory_store.load_relationships(speaker.agent_id)
            self.assertIn(listener.agent_id, relationships)
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
