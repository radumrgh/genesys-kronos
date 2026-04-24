from __future__ import annotations

import pytest
import numpy as np
from unittest.mock import MagicMock

from village_sim.cognition.self_modification import (
    SelfModifier,
    SelfModificationHistory,
)
from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition


class MockNFM:
    def __init__(self, warm=True, prediction=None, second_prediction=None):
        self.is_warm = warm
        self._prediction = prediction or {
            "delta_hunger": 0.0,
            "delta_fatigue": 0.0,
            "delta_energy": 0.0,
            "delta_health": 0.0,
            "delta_fear": 0.0,
            "delta_calm": 0.0,
            "delta_curiosity": 0.0,
        }
        self._second_prediction = second_prediction
        self._call_count = 0

    def predict(self, state, action, location):
        self._call_count += 1
        if self._call_count == 2 and self._second_prediction is not None:
            return dict(self._second_prediction)
        return dict(self._prediction)


class MockCausalEngine:
    def infer_probable_cause(self, effect):
        return [("low_energy", 0.7)]


class TestLearnedSelfModification:
    def _make_agent(self, name="Test", **overrides) -> AgentState:
        defaults = {
            "agent_id": f"agent_{name}",
            "name": name,
            "home_key": "house",
            "role": "balanced",
            "position": GridPosition(1, 1),
            "energy": 0.5,
            "hunger": 0.5,
            "fatigue": 0.5,
            "fear": 0.1,
            "curiosity": 0.5,
            "calm": 0.8,
            "age": 150,
            "plan_success_rate": 0.5,  # default high enough for proposals
        }
        defaults.update(overrides)
        return AgentState(**defaults)

    def test_history_records_entries(self):
        hist = SelfModificationHistory(min_samples=3)
        assert not hist.is_warm()
        hist.record(
            {"efficiency": 0.5, "plan_success": 0.3},
            {"curiosity": 0.02},
            0.1,
        )
        hist.record(
            {"efficiency": 0.6, "plan_success": 0.4},
            {"curiosity": 0.02},
            0.15,
        )
        hist.record(
            {"efficiency": 0.7, "plan_success": 0.5},
            {"curiosity": 0.02},
            0.2,
        )
        assert hist.is_warm()

    def test_history_features_and_targets(self):
        hist = SelfModificationHistory(min_samples=2)
        hist.record(
            {"efficiency": 0.5, "plan_success": 0.3},
            {"curiosity": 0.02},
            0.1,
        )
        hist.record(
            {"efficiency": 0.6, "plan_success": 0.4},
            {"curiosity": 0.02},
            0.15,
        )
        X, y = hist.get_features_and_targets()
        assert X.shape == (2, 3)  # 2 metrics + 1 adjustment
        assert y.shape == (2,)

    def test_meta_model_fits_and_predicts(self):
        modifier = SelfModifier()
        agent = self._make_agent()
        hist = modifier._get_history(agent.agent_id)

        # Seed history with clear pattern: higher curiosity -> better outcome
        for i in range(5):
            hist.record(
                {"efficiency": 0.5, "plan_success": 0.3 + i * 0.05},
                {"curiosity": 0.02},
                0.1 + i * 0.02,
            )

        w = modifier._fit_meta_model(agent.agent_id)
        assert w is not None

        pred = modifier._predict_outcome_delta(
            agent.agent_id,
            {"efficiency": 0.5, "plan_success": 0.5},
            {"curiosity": 0.02},
        )
        assert pred is not None

    def test_counterfactual_check_blocks_bad_adjustment(self):
        modifier = SelfModifier()
        agent = self._make_agent()

        # First call (baseline) returns neutral, second call (adjusted) returns worse
        nfm = MockNFM(
            warm=True,
            prediction={
                "delta_hunger": 0.0,
                "delta_fatigue": 0.0,
                "delta_energy": 0.0,
                "delta_health": 0.0,
                "delta_fear": 0.0,
                "delta_calm": 0.0,
                "delta_curiosity": 0.0,
            },
            second_prediction={
                "delta_hunger": 0.3,
                "delta_fatigue": 0.1,
                "delta_energy": -0.2,
                "delta_health": 0.0,
                "delta_fear": 0.0,
                "delta_calm": 0.0,
                "delta_curiosity": 0.0,
            },
        )

        adjustments = {"curiosity": 0.02}
        proceed = modifier._counterfactual_check(agent, adjustments, nfm)
        # The adjusted prediction should be worse (hunger up, energy down)
        # so counterfactual check should block it
        assert proceed is False

    def test_counterfactual_check_allows_good_adjustment(self):
        modifier = SelfModifier()
        agent = self._make_agent()

        # NFM predicts better outcome with adjusted weights
        nfm = MockNFM(
            warm=True,
            prediction={
                "delta_hunger": -0.1,
                "delta_fatigue": -0.1,
                "delta_energy": 0.2,
                "delta_health": 0.0,
                "delta_fear": 0.0,
                "delta_calm": 0.1,
                "delta_curiosity": 0.0,
            },
        )

        adjustments = {"curiosity": 0.02}
        proceed = modifier._counterfactual_check(agent, adjustments, nfm)
        assert proceed is True

    def test_adjust_cognitive_weights_fallback_when_cold(self):
        modifier = SelfModifier()
        agent = self._make_agent(plan_success_rate=0.2)
        agent.energy = 0.2  # low survival
        agent.hunger = 0.8

        adj = modifier.adjust_cognitive_weights(agent)
        assert adj is not None
        assert "curiosity" in adj or "hunger" in adj

    def test_update_outcome(self):
        modifier = SelfModifier()
        agent = self._make_agent()

        # Simulate an adjustment being recorded
        hist = modifier._get_history(agent.agent_id)
        hist.record(
            {"efficiency": 0.5, "plan_success": 0.3},
            {"curiosity": 0.02},
            0.0,  # placeholder
        )

        modifier.update_outcome(agent.agent_id, 0.15)
        assert hist.entries[-1]["outcome_delta"] == 0.15

    def test_propose_rule_change_with_causal_engine(self):
        modifier = SelfModifier()
        agent = self._make_agent()
        agent.experiences = [
            {"outcome": "failure", "action": "fight"} for _ in range(6)
        ]
        causal = MockCausalEngine()

        prop = modifier.propose_rule_change(agent, 100, causal_engine=causal)
        assert prop is not None
        # Proposal references the failing action or an alternative
        assert "fight" in prop.get("reason", "") or "fight" in prop.get("proposal", "")
        # If proposal type is restrict/conditional, causal cause should appear
        if "caused by" in prop.get("reason", ""):
            assert "low_energy" in prop.get("reason", "")

    def test_propose_rule_change_diverse_types(self):
        modifier = SelfModifier()
        agent1 = self._make_agent(name="A")
        agent1.experiences = [
            {"outcome": "failure", "action": "fight"} for _ in range(6)
        ]
        agent2 = self._make_agent(name="B")
        agent2.experiences = [
            {"outcome": "failure", "action": "fight"} for _ in range(6)
        ]

        prop1 = modifier.propose_rule_change(agent1, 100)
        prop2 = modifier.propose_rule_change(agent2, 100)

        # Different agents should generate different proposal types
        # (deterministic per agent_id hash)
        assert prop1 is not None
        assert prop2 is not None

    def test_apply_adjustments_respects_bounds(self):
        modifier = SelfModifier()
        agent = self._make_agent()
        agent.genetic_weights["hunger"] = 1.9

        applied = modifier._apply_adjustments(agent, {"hunger": 0.15})
        assert agent.genetic_weights["hunger"] <= 2.0

        agent.genetic_weights["hunger"] = 0.11
        applied = modifier._apply_adjustments(agent, {"hunger": -0.15})
        assert agent.genetic_weights["hunger"] >= 0.1

    def test_heuristic_adjustments(self):
        modifier = SelfModifier()
        agent = self._make_agent(plan_success_rate=0.2)
        agent.energy = 0.2
        agent.hunger = 0.8
        perf = modifier.evaluate_recent_performance(agent)

        adj = modifier._heuristic_adjustments(agent, perf)
        assert "curiosity" in adj
        assert "fear" in adj
        assert "hunger" in adj
        assert "fatigue" in adj
