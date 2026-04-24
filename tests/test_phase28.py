from __future__ import annotations

import pytest
import random
from unittest.mock import MagicMock

from village_sim.cognition.counterfactual import CounterfactualEngine


# ---------------------------------------------------------------------------
# Counterfactual NFM Integration
# ---------------------------------------------------------------------------


class MockAgent:
    """Minimal stand-in for AgentState."""

    def __init__(self):
        self.agent_id = "test_agent"
        self.name = "Test"
        self.world = MagicMock()
        self.world.tick = 42

    def dominant_need(self):
        return "hunger"


class MockNFM:
    """Minimal stand-in for NeuralForwardModel."""

    def __init__(self, warm: bool = True, predictions: dict | None = None):
        self._warm = warm
        self._predictions = predictions or {}

    @property
    def is_warm(self) -> bool:
        return self._warm

    def predict(self, state, action_type, location):
        return self._predictions.get(
            action_type,
            {
                "delta_hunger": 0.0,
                "delta_fatigue": 0.0,
                "delta_energy": 0.0,
                "delta_health": 0.0,
                "delta_fear": 0.0,
                "delta_calm": 0.0,
                "delta_curiosity": 0.0,
            },
        )


class TestCounterfactualNFM:
    def test_state_before_stored_in_scenario(self):
        engine = CounterfactualEngine(random.Random(42))
        agent = MockAgent()
        state_before = {"hunger": 0.8, "energy": 0.3}
        alternatives = [
            {"action_type": "eat", "score": 0.5},
            {"action_type": "rest", "score": 0.1},
        ]

        thought = engine.analyze_failure(
            agent, "move", -0.2, state_before, alternatives
        )

        assert thought is not None
        assert len(engine.scenarios) == 1
        assert engine.scenarios[0]["state_before"] == state_before
        assert engine.scenarios[0]["nfm_based"] is False

    def test_nfm_fallback_when_cold(self):
        engine = CounterfactualEngine(random.Random(42))
        agent = MockAgent()
        state_before = {"hunger": 0.8}
        alternatives = [
            {"action_type": "eat", "score": 0.6},
            {"action_type": "rest", "score": 0.1},
        ]
        nfm = MockNFM(warm=False)

        thought = engine.analyze_failure(
            agent, "move", -0.2, state_before, alternatives, nfm=nfm
        )

        assert thought is not None
        assert "utility regret" in thought
        assert engine.scenarios[0]["nfm_based"] is False

    def test_nfm_based_counterfactual(self):
        engine = CounterfactualEngine(random.Random(42))
        agent = MockAgent()
        state_before = {"hunger": 0.8, "energy": 0.3}
        alternatives = [
            {"action_type": "eat", "score": 0.1},
            {"action_type": "rest", "score": 0.1},
        ]
        # eat reduces hunger (negative delta_hunger = good)
        # move increases hunger (positive delta_hunger = bad)
        nfm = MockNFM(
            warm=True,
            predictions={
                "eat": {
                    "delta_hunger": -0.3,
                    "delta_fatigue": 0.0,
                    "delta_energy": 0.1,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                    "delta_curiosity": 0.0,
                },
                "move": {
                    "delta_hunger": 0.2,
                    "delta_fatigue": 0.1,
                    "delta_energy": -0.1,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                    "delta_curiosity": 0.0,
                },
            },
        )

        thought = engine.analyze_failure(
            agent, "move", -0.2, state_before, alternatives, nfm=nfm
        )

        assert thought is not None
        assert "NFM regret" in thought
        assert engine.scenarios[0]["nfm_based"] is True
        # eat should be the better alternative based on NFM
        assert engine.scenarios[0]["better_alt"] == "eat"

    def test_nfm_no_regret_when_actual_is_best(self):
        engine = CounterfactualEngine(random.Random(42))
        agent = MockAgent()
        state_before = {"hunger": 0.8}
        alternatives = [
            {"action_type": "eat", "score": 0.1},
        ]
        # move is actually better than eat according to NFM
        nfm = MockNFM(
            warm=True,
            predictions={
                "eat": {
                    "delta_hunger": 0.2,
                    "delta_fatigue": 0.0,
                    "delta_energy": 0.0,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                    "delta_curiosity": 0.0,
                },
                "move": {
                    "delta_hunger": 0.0,
                    "delta_fatigue": 0.0,
                    "delta_energy": 0.0,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                    "delta_curiosity": 0.0,
                },
            },
        )

        thought = engine.analyze_failure(
            agent, "move", -0.2, state_before, alternatives, nfm=nfm
        )

        # No better alternative found by NFM
        assert thought is None

    def test_nfm_bias_weight_higher_than_utility(self):
        engine = CounterfactualEngine(random.Random(42))
        agent = MockAgent()
        state_before = {"hunger": 0.8}
        alternatives = [
            {"action_type": "eat", "score": 0.6},
        ]

        # Record a utility-based scenario
        engine.analyze_failure(agent, "move", -0.2, state_before, alternatives)
        utility_bias = engine.get_bias_for_action(agent, "eat")

        # Record an NFM-based scenario
        nfm = MockNFM(
            warm=True,
            predictions={
                "eat": {
                    "delta_hunger": -0.5,
                    "delta_fatigue": 0.0,
                    "delta_energy": 0.2,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                    "delta_curiosity": 0.0,
                },
                "move": {
                    "delta_hunger": 0.2,
                    "delta_fatigue": 0.0,
                    "delta_energy": 0.0,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                    "delta_curiosity": 0.0,
                },
            },
        )
        engine.analyze_failure(agent, "move", -0.2, state_before, alternatives, nfm=nfm)
        nfm_bias = engine.get_bias_for_action(agent, "eat")

        # Both scenarios have the same regret magnitude (~0.7) but
        # NFM-based weight is 0.08 vs utility weight 0.05, so the
        # combined bias after two scenarios should be larger than
        # utility alone would give for two scenarios.
        assert nfm_bias > utility_bias

    def test_no_failure_when_score_positive(self):
        engine = CounterfactualEngine(random.Random(42))
        agent = MockAgent()
        alternatives = [{"action_type": "eat", "score": 0.6}]

        thought = engine.analyze_failure(agent, "move", 0.1, {}, alternatives)

        assert thought is None
        assert len(engine.scenarios) == 0
