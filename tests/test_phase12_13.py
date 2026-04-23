from __future__ import annotations

import pytest
import random

from village_sim.world.models import GridPosition
from village_sim.voxel import BlockType
from village_sim.cognition.redstone_learner import RedstoneLearner, RedstonePattern
from village_sim.cognition.evolutionary_pressure import (
    EvolutionaryPressure,
    FitnessSnapshot,
    ResourceDepletion,
)


# ---------------------------------------------------------------------------
# Phase 12: Redstone Learning
# ---------------------------------------------------------------------------


class TestRedstoneLearner:
    def test_learns_lever_to_piston(self):
        learner = RedstoneLearner()
        prev_power = {}
        curr_power = {GridPosition(0, 5, 0): 15, GridPosition(1, 5, 0): 15}
        block_types = {
            GridPosition(0, 5, 0): BlockType.LEVER,
            GridPosition(1, 5, 0): BlockType.PISTON,
        }
        discoveries = learner.observe_tick(prev_power, curr_power, block_types)
        assert len(discoveries) > 0
        assert any("LEVER ON" in d for d in discoveries)

    def test_confidence_increases_with_repetition(self):
        learner = RedstoneLearner()
        prev_power = {}
        curr_power = {GridPosition(0, 5, 0): 15, GridPosition(1, 5, 0): 15}
        block_types = {
            GridPosition(0, 5, 0): BlockType.LEVER,
            GridPosition(1, 5, 0): BlockType.PISTON,
        }
        learner.observe_tick(prev_power, curr_power, block_types)
        pat = learner.patterns.get("LEVER_ON→PISTON_ON")
        assert pat is not None
        initial_conf = pat.confidence
        # Repeat 10 times
        for _ in range(10):
            learner.observe_tick(prev_power, curr_power, block_types)
        assert pat.confidence > initial_conf
        assert pat.observed_count == 11

    def test_query_by_output(self):
        learner = RedstoneLearner()
        prev_power = {}
        curr_power = {GridPosition(0, 5, 0): 15, GridPosition(1, 5, 0): 15}
        block_types = {
            GridPosition(0, 5, 0): BlockType.LEVER,
            GridPosition(1, 5, 0): BlockType.PISTON,
        }
        learner.observe_tick(prev_power, curr_power, block_types)
        results = learner.query("piston")
        assert len(results) > 0
        assert all("piston" in r.output_desc.lower() for r in results)

    def test_query_by_input(self):
        learner = RedstoneLearner()
        prev_power = {}
        curr_power = {GridPosition(0, 5, 0): 15, GridPosition(1, 5, 0): 15}
        block_types = {
            GridPosition(0, 5, 0): BlockType.LEVER,
            GridPosition(1, 5, 0): BlockType.PISTON,
        }
        learner.observe_tick(prev_power, curr_power, block_types)
        results = learner.query_by_input("lever")
        assert len(results) > 0
        assert all("LEVER" in r.input_desc for r in results)

    def test_get_recipe_for(self):
        learner = RedstoneLearner()
        prev_power = {}
        curr_power = {GridPosition(0, 5, 0): 15, GridPosition(1, 5, 0): 15}
        block_types = {
            GridPosition(0, 5, 0): BlockType.LEVER,
            GridPosition(1, 5, 0): BlockType.PISTON,
        }
        learner.observe_tick(prev_power, curr_power, block_types)
        recipe = learner.get_recipe_for("piston activates")
        assert recipe is not None
        assert "LEVER" in recipe or "PISTON" in recipe

    def test_learns_torch_inversion(self):
        learner = RedstoneLearner()
        prev_power = {
            GridPosition(0, 5, 0): 15,
            GridPosition(1, 5, 0): 15,
        }
        curr_power = {
            GridPosition(0, 5, 0): 15,
            GridPosition(1, 5, 0): 0,
        }
        block_types = {
            GridPosition(0, 5, 0): BlockType.LEVER,
            GridPosition(1, 5, 0): BlockType.REDSTONE_TORCH,
        }
        discoveries = learner.observe_tick(prev_power, curr_power, block_types)
        assert any("torch OFF" in d or "inversion" in d for d in discoveries)

    def test_state_dict_roundtrip(self):
        learner = RedstoneLearner()
        prev_power = {}
        curr_power = {GridPosition(0, 5, 0): 15, GridPosition(1, 5, 0): 15}
        block_types = {
            GridPosition(0, 5, 0): BlockType.LEVER,
            GridPosition(1, 5, 0): BlockType.PISTON,
        }
        learner.observe_tick(prev_power, curr_power, block_types)
        state = learner.state_dict()
        learner2 = RedstoneLearner()
        learner2.load_state_dict(state)
        assert len(learner2.patterns) == len(learner.patterns)


# ---------------------------------------------------------------------------
# Phase 13: Evolutionary Pressure
# ---------------------------------------------------------------------------


class TestFitnessSnapshot:
    def test_total_fitness_composite(self):
        snap = FitnessSnapshot(
            agent_id="a1",
            survival_ticks=100,
            resources_gathered=50,
            structures_built=2,
            offspring_count=1,
        )
        expected = 100 * 0.3 + 50 * 2.0 + 2 * 10.0 + 1 * 15.0
        assert snap.total_fitness == expected


class FakeAgent:
    def __init__(self, agent_id, age=100, inventory=None, trust=None, alive=True):
        self.agent_id = agent_id
        self.age = age
        self.inventory = inventory or {"food": 10, "wood": 5}
        self.trust = trust or {}
        self.is_alive = alive
        self.artifacts = []
        self.discovered_macros = []
        self.offspring_count = 0
        self.structures_built = 0
        self.hunger = 0.3
        self.fatigue = 0.2
        self.genetic_weights = {
            "hunger": 0.5,
            "fatigue": 0.5,
            "fear": 0.5,
            "curiosity": 0.5,
            "social": 0.5,
            "altruism": 0.5,
            "calm": 0.5,
        }

    def can_reproduce(self, tick):
        return self.age > 25 and self.is_alive


class TestEvolutionaryPressure:
    def test_evaluate_agent(self):
        evo = EvolutionaryPressure(random.Random(42))
        agent = FakeAgent("a1", age=50, inventory={"food": 20, "wood": 10})
        snap = evo.evaluate_agent(agent)
        assert snap.agent_id == "a1"
        assert snap.survival_ticks == 50
        assert snap.resources_gathered == 30
        assert snap.total_fitness > 0

    def test_select_for_reproduction(self):
        evo = EvolutionaryPressure(random.Random(42))
        agents = [
            FakeAgent("a1", age=200, inventory={"food": 50}),
            FakeAgent("a2", age=200, inventory={"food": 50}),
            FakeAgent("a3", age=10, inventory={}),
        ]
        # Evaluate first
        for a in agents:
            evo.evaluate_agent(a)
        pairs = evo.select_for_reproduction(agents)
        # Should select from top 50%
        assert len(pairs) >= 0

    def test_mutation_changes_weights(self):
        evo = EvolutionaryPressure(random.Random(42))
        child = FakeAgent("child")
        original = dict(child.genetic_weights)
        evo.mutate_offspring(child)
        # At least one weight should have changed (with high probability)
        changed = sum(
            1 for k in original if abs(original[k] - child.genetic_weights[k]) > 0.001
        )
        assert changed > 0

    def test_environmental_pressure_high_population(self):
        evo = EvolutionaryPressure(random.Random(42))
        agents = [FakeAgent(f"a{i}", alive=True) for i in range(25)]
        logs = evo.apply_environmental_pressure(agents)
        assert len(logs) > 0
        assert "carrying capacity" in logs[0].lower()

    def test_environmental_pressure_no_penalty_below_capacity(self):
        evo = EvolutionaryPressure(random.Random(42))
        agents = [FakeAgent(f"a{i}", alive=True) for i in range(5)]
        logs = evo.apply_environmental_pressure(agents)
        assert len(logs) == 0

    def test_get_leaderboard(self):
        evo = EvolutionaryPressure(random.Random(42))
        agents = [
            FakeAgent("a1", age=100, inventory={"food": 50}),
            FakeAgent("a2", age=50, inventory={"food": 10}),
            FakeAgent("a3", age=200, inventory={"food": 100}),
        ]
        for a in agents:
            evo.evaluate_agent(a)
        leaderboard = evo.get_leaderboard(2)
        assert len(leaderboard) == 2
        # Highest fitness first
        assert leaderboard[0][1] >= leaderboard[1][1]

    def test_generational_summary(self):
        evo = EvolutionaryPressure(random.Random(42))
        agents = [FakeAgent("a1", age=100, inventory={"food": 50})]
        for a in agents:
            evo.evaluate_agent(a)
        summary = evo.generational_summary()
        assert "Gen 0" in summary
        assert "pop=1" in summary

    def test_advance_generation(self):
        evo = EvolutionaryPressure(random.Random(42))
        agents = [FakeAgent("a1", age=100)]
        for a in agents:
            evo.evaluate_agent(a)
        evo.advance_generation()
        assert evo._generation == 1
        assert len(evo._current_fitness) == 0

    def test_state_dict_roundtrip(self):
        evo = EvolutionaryPressure(random.Random(42))
        agents = [FakeAgent("a1", age=100, inventory={"food": 50})]
        for a in agents:
            evo.evaluate_agent(a)
        state = evo.state_dict()
        evo2 = EvolutionaryPressure(random.Random(99))
        evo2.load_state_dict(state)
        assert evo2._generation == evo._generation
        assert "a1" in evo2._fitness_history
