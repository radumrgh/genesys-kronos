from __future__ import annotations

import pytest
import random
from unittest.mock import MagicMock

from village_sim.cognition.attention import AttentionEngine
from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition


class MockWorld:
    def __init__(self):
        self.tick = 1
        self.is_night = False

    def location_key_at(self, pos):
        return "field"

    def available_resource(self, loc):
        return 0.5


class MockCell:
    def __init__(self, resources=0, agents=0, stimuli=0):
        self.resources = resources
        self.agents = agents
        self.stimuli = stimuli


class MockSensoryField:
    def __init__(self, grid):
        self.grid = grid


class TestLearnedAttention:
    def _make_agent(self, name="Test") -> AgentState:
        return AgentState(
            agent_id=f"agent_{name}",
            name=name,
            home_key="house",
            role="balanced",
            position=GridPosition(1, 1),
            energy=0.5,
            hunger=0.6,
            fatigue=0.6,
            fear=0.5,
            curiosity=0.5,
            calm=0.8,
        )

    def test_per_agent_weights(self):
        engine = AttentionEngine()
        agent = self._make_agent()
        agent.genetic_weights["hunger"] = 0.8

        world = MockWorld()
        salience = engine.compute_salience(agent, world)

        # food salience should be hunger * weight = 0.6 * 0.8 = 0.48
        assert salience["food"] == pytest.approx(0.48, rel=0.01)

    def test_spatial_salience_from_sensory_field(self):
        engine = AttentionEngine()
        agent = self._make_agent()
        world = MockWorld()

        grid = [
            [MockCell(resources=1), MockCell(resources=0)],
            [MockCell(agents=1), MockCell(stimuli=1)],
        ]
        sensory = MockSensoryField(grid)

        salience = engine.compute_salience(agent, world, sensory_field=sensory)

        assert "spatial_food" in salience
        assert "spatial_agents" in salience
        assert "spatial_danger" in salience

    def test_nfm_surprise_signal(self):
        engine = AttentionEngine()
        agent = self._make_agent()
        world = MockWorld()
        surprise = {"general": 0.4}

        salience = engine.compute_salience(agent, world, nfm_surprise=surprise)

        assert "surprise_general" in salience
        assert salience["surprise_general"] == pytest.approx(0.2, rel=0.01)

    def test_softmax_selection(self):
        engine = AttentionEngine()
        agent = self._make_agent()
        agent.curiosity = 0.2  # low curiosity = low temperature = sharper selection

        salience = {
            "food": 0.5,
            "rest": 0.1,
            "safety": 0.05,
        }
        engine.update_attention_focus(agent, salience)

        assert len(agent.attention_focus) <= 3
        # With low temperature, food should be first
        assert agent.attention_focus[0] == "food"

    def test_relevance_feedback_increases_weight(self):
        engine = AttentionEngine()
        agent = self._make_agent()
        agent.genetic_weights["hunger"] = 0.5
        initial = agent.genetic_weights["hunger"]

        engine.apply_relevance_feedback(agent, "food", outcome_score=0.5)

        updated = agent.genetic_weights["hunger"]
        assert updated > initial

    def test_relevance_feedback_decreases_weight(self):
        engine = AttentionEngine()
        agent = self._make_agent()
        initial = agent.genetic_weights.get("hunger", 0.5)

        engine.apply_relevance_feedback(agent, "food", outcome_score=-0.5)

        updated = agent.genetic_weights.get("hunger", initial)
        assert updated < initial

    def test_weight_clamping(self):
        engine = AttentionEngine()
        agent = self._make_agent()
        agent.genetic_weights["hunger"] = 1.9

        engine.apply_relevance_feedback(agent, "food", outcome_score=0.5)
        assert agent.genetic_weights["hunger"] <= engine.MAX_WEIGHT

        agent.genetic_weights["hunger"] = 0.11
        engine.apply_relevance_feedback(agent, "food", outcome_score=-0.5)
        assert agent.genetic_weights["hunger"] >= engine.MIN_WEIGHT
