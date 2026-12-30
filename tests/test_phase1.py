from __future__ import annotations

from village_sim.simulation.baselines import (
    GreedyController,
    OracleController,
    RandomController,
)


# ---------------------------------------------------------------------------
# Baseline Controllers
# ---------------------------------------------------------------------------


class MockEngine:
    def __init__(
        self, hunger=0.0, fatigue=0.0, energy=1.0, fear=0.0, health=1.0, food=0
    ):
        self.world = MockWorld()
        self.agents = []


class MockWorld:
    def __init__(self):
        self.is_night = False
        self._resources = {"field": 0.5, "forest": 0.3}

    def location_key_at(self, position):
        return "field"

    def available_resource(self, key):
        return self._resources.get(key, 0.0)


class MockAgent:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        self.inventory = kwargs.get("inventory", {"food": 0})
        self.position = kwargs.get("position", None)
        self.home_key = kwargs.get("home_key", "house_1")


class TestBaselineControllers:
    def test_random_controller_returns_proposal(self):
        ctrl = RandomController()
        agent = MockAgent(hunger=0.5, fatigue=0.5, energy=0.5, fear=0.1)
        engine = MockEngine()
        prop = ctrl.choose_action(agent, engine)
        assert prop.action_type in RandomController.ACTIONS
        assert prop.target_location in RandomController.LOCATIONS

    def test_greedy_critical_hunger(self):
        ctrl = GreedyController()
        agent = MockAgent(hunger=0.8, fatigue=0.2, energy=0.6, fear=0.1, food=1)
        engine = MockEngine()
        prop = ctrl.choose_action(agent, engine)
        # Should try to eat or move to food
        assert prop.action_type in ("eat", "move")

    def test_greedy_critical_fatigue(self):
        ctrl = GreedyController()
        agent = MockAgent(hunger=0.2, fatigue=0.8, energy=0.2, fear=0.1)
        engine = MockEngine()
        prop = ctrl.choose_action(agent, engine)
        assert prop.action_type in ("rest", "move")

    def test_oracle_prefers_gather_when_healthy(self):
        ctrl = OracleController()
        agent = MockAgent(
            hunger=0.2,
            fatigue=0.2,
            energy=0.9,
            fear=0.0,
            health=1.0,
            inventory={"food": 5},
        )
        engine = MockEngine()
        prop = ctrl.choose_action(agent, engine)
        # Oracle should gather or move optimally when all needs are low
        assert prop.action_type in ("gather", "move")

    def test_oracle_eats_when_hungry(self):
        ctrl = OracleController()
        agent = MockAgent(
            hunger=0.6,
            fatigue=0.2,
            energy=0.9,
            fear=0.0,
            inventory={"food": 3},
        )
        engine = MockEngine()
        prop = ctrl.choose_action(agent, engine)
        assert prop.action_type == "eat"
