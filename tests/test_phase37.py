from __future__ import annotations

import pytest

from village_sim.cognition.causal import CausalEngine


class MockModel:
    """Mock predictive model for testing abductive counterfactuals."""

    def __init__(self, predictions=None):
        self.is_warm = True
        self._predictions = predictions or {}

    def predict(self, state, action_type, location):
        key = f"{action_type}_{location}"
        return dict(
            self._predictions.get(
                key,
                {
                    "delta_hunger": 0.1,
                    "delta_energy": -0.05,
                    "delta_fatigue": 0.05,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                },
            )
        )


class TestAbductiveCausalReasoning:
    def test_abduct_computes_noise(self):
        engine = CausalEngine()
        observed = {
            "delta_hunger": 0.3,
            "delta_energy": -0.1,
            "delta_fatigue": 0.0,
        }
        predicted = {
            "delta_hunger": 0.1,
            "delta_energy": -0.05,
            "delta_fatigue": 0.05,
        }
        noise = engine.abduct(observed, predicted)
        assert noise["hunger"] == pytest.approx(0.2, rel=0.01)
        assert noise["energy"] == pytest.approx(-0.05, rel=0.01)
        assert noise["fatigue"] == pytest.approx(-0.05, rel=0.01)

    def test_what_if_returns_counterfactual(self):
        engine = CausalEngine()
        model = MockModel(
            {
                "move_field": {
                    "delta_hunger": 0.1,
                    "delta_energy": -0.05,
                    "delta_fatigue": 0.05,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                },
                "rest_field": {
                    "delta_hunger": 0.05,
                    "delta_energy": 0.2,
                    "delta_fatigue": -0.3,
                    "delta_health": 0.05,
                    "delta_fear": -0.1,
                    "delta_calm": 0.1,
                },
            }
        )

        actual_history = {
            "hunger": 0.5,
            "energy": 0.5,
            "fatigue": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "action_type": "move",
            "delta_hunger": 0.3,  # actual: worse than predicted
            "delta_energy": -0.2,
            "delta_fatigue": 0.2,
            "delta_health": 0.0,
            "delta_fear": 0.0,
            "delta_calm": 0.0,
        }

        result = engine.what_if(actual_history, "rest", model, "field")
        assert result is not None
        assert "counterfactual_deltas" in result
        assert "inferred_noise" in result
        assert "confidence" in result
        assert result["alternative_action"] == "rest"
        # Noise should be non-zero because actual != predicted
        assert any(abs(v) > 0.01 for v in result["inferred_noise"].values())

    def test_what_if_confidence_decreases_with_noise(self):
        engine = CausalEngine()
        # High noise scenario
        model = MockModel()
        actual_history = {
            "hunger": 0.5,
            "energy": 0.5,
            "fatigue": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "action_type": "move",
            "delta_hunger": 0.5,  # very different from predicted 0.1
            "delta_energy": -0.3,  # very different from predicted -0.05
            "delta_fatigue": 0.3,
            "delta_health": 0.0,
            "delta_fear": 0.0,
            "delta_calm": 0.0,
        }
        result = engine.what_if(actual_history, "rest", model, "field")
        assert result is not None
        # High noise should lead to lower confidence
        assert result["confidence"] < 1.0

    def test_what_if_returns_none_when_model_cold(self):
        engine = CausalEngine()
        model = MockModel()
        model.is_warm = False
        actual_history = {"action_type": "move", "delta_hunger": 0.1}
        result = engine.what_if(actual_history, "rest", model, "field")
        assert result is None

    def test_deep_regret_positive_when_alternative_better(self):
        engine = CausalEngine()
        # rest is clearly better than move
        model = MockModel(
            {
                "move_field": {
                    "delta_hunger": 0.2,
                    "delta_energy": -0.1,
                    "delta_fatigue": 0.1,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                },
                "rest_field": {
                    "delta_hunger": 0.0,
                    "delta_energy": 0.3,
                    "delta_fatigue": -0.3,
                    "delta_health": 0.1,
                    "delta_fear": -0.1,
                    "delta_calm": 0.2,
                },
            }
        )

        actual_history = {
            "hunger": 0.5,
            "energy": 0.5,
            "fatigue": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "action_type": "move",
            "delta_hunger": 0.2,
            "delta_energy": -0.1,
            "delta_fatigue": 0.1,
            "delta_health": 0.0,
            "delta_fear": 0.0,
            "delta_calm": 0.0,
        }

        regret = engine.deep_regret(actual_history, "rest", model, "field")
        assert regret is not None
        assert regret > 0.0  # rest would have been better

    def test_deep_regret_negative_when_alternative_worse(self):
        engine = CausalEngine()
        # move is better than rest
        model = MockModel(
            {
                "move_field": {
                    "delta_hunger": 0.0,
                    "delta_energy": 0.2,
                    "delta_fatigue": -0.1,
                    "delta_health": 0.1,
                    "delta_fear": 0.0,
                    "delta_calm": 0.1,
                },
                "rest_field": {
                    "delta_hunger": 0.2,
                    "delta_energy": -0.1,
                    "delta_fatigue": 0.1,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                },
            }
        )

        actual_history = {
            "hunger": 0.5,
            "energy": 0.5,
            "fatigue": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "action_type": "move",
            "delta_hunger": 0.0,
            "delta_energy": 0.2,
            "delta_fatigue": -0.1,
            "delta_health": 0.1,
            "delta_fear": 0.0,
            "delta_calm": 0.1,
        }

        regret = engine.deep_regret(actual_history, "rest", model, "field")
        assert regret is not None
        assert regret < 0.0  # rest would have been worse

    def test_abduct_zero_noise_when_perfect_prediction(self):
        engine = CausalEngine()
        observed = {
            "delta_hunger": 0.1,
            "delta_energy": -0.05,
        }
        predicted = {
            "delta_hunger": 0.1,
            "delta_energy": -0.05,
        }
        noise = engine.abduct(observed, predicted)
        assert all(abs(v) < 0.001 for v in noise.values())

    def test_what_if_with_rollout(self):
        engine = CausalEngine()

        class MockModelWithRollout:
            def __init__(self):
                self.is_warm = True

            def predict(self, state, action_type, location):
                return {
                    "delta_hunger": 0.1,
                    "delta_energy": -0.05,
                    "delta_fatigue": 0.05,
                    "delta_health": 0.0,
                    "delta_fear": 0.0,
                    "delta_calm": 0.0,
                }

            def imagine_rollout(self, state, action_type, location, steps=5):
                return [{"step": i + 1} for i in range(steps)]

        model = MockModelWithRollout()
        actual_history = {
            "hunger": 0.5,
            "energy": 0.5,
            "fatigue": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "action_type": "move",
            "delta_hunger": 0.1,
            "delta_energy": -0.05,
            "delta_fatigue": 0.05,
            "delta_health": 0.0,
            "delta_fear": 0.0,
            "delta_calm": 0.0,
        }
        result = engine.what_if(actual_history, "rest", model, "field", steps=3)
        assert result is not None
        assert result["rollout"] is not None
        assert len(result["rollout"]) == 3

    def test_deep_regret_none_when_model_cold(self):
        engine = CausalEngine()
        model = MockModel()
        model.is_warm = False
        actual_history = {"action_type": "move", "delta_hunger": 0.1}
        regret = engine.deep_regret(actual_history, "rest", model, "field")
        assert regret is None
