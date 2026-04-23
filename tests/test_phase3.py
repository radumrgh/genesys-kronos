from __future__ import annotations

import pytest
import torch

from village_sim.cognition.mbrl_planner import (
    ACTION_INDEX,
    MBRLManager,
    MBRLPlanner,
    StateEncoder,
    compute_reward,
    _PolicyNet,
    _ValueNet,
)
from village_sim.cognition.forward_model import NeuralForwardModel
from village_sim.cognition.perception import SensoryField


# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------


class MockAgent:
    def __init__(self):
        self.agent_id = "a1"
        self.hunger = 0.5
        self.fatigue = 0.3
        self.energy = 0.7
        self.health = 1.0
        self.fear = 0.1
        self.calm = 0.8
        self.curiosity = 0.4
        self.age = 50
        self.trust = {"a2": 0.6}
        self.attachment = {"a2": 0.3}
        self.resentment = {}


class MockContext:
    def __init__(self):
        self.current_location = "field"
        self.beliefs = {}
        self.world = type("W", (), {"is_night": False})()


class MockBelief:
    def __init__(self, obj):
        self.object = obj


# ---------------------------------------------------------------------------
# State Encoder
# ---------------------------------------------------------------------------


class TestStateEncoder:
    def test_encode_shape(self):
        agent = MockAgent()
        ctx = MockContext()
        vec = StateEncoder.encode(agent, ctx)
        assert isinstance(vec, torch.Tensor)
        assert vec.shape[0] == 124  # STATE_DIM

    def test_encode_with_sensory_field(self):
        agent = MockAgent()
        ctx = MockContext()
        field = SensoryField(size=5)
        vec = StateEncoder.encode(agent, ctx, field)
        assert vec.shape[0] == 124

    def test_belief_summary(self):
        agent = MockAgent()
        ctx = MockContext()
        ctx.beliefs = {
            ("forest", "is", "safe"): MockBelief("safe"),
            ("field", "has", "abundance"): MockBelief("abundance"),
            ("tavern", "is", "dangerous"): MockBelief("dangerous"),
        }
        vec = StateEncoder.encode(agent, ctx)
        # Last 14 dims: 4 belief ratios + 10 location one-hot
        # Location one-hot: field = index 3
        assert vec[-10 + 3].item() == 1.0


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


class TestNetworks:
    def test_policy_output_shape(self):
        net = _PolicyNet()
        x = torch.randn(124)
        out = net(x)
        assert out.shape == (8,)
        assert torch.isclose(out.sum(), torch.tensor(1.0), atol=1e-5)

    def test_value_output_shape(self):
        net = _ValueNet()
        x = torch.randn(124)
        out = net(x)
        assert out.shape == (1,)


# ---------------------------------------------------------------------------
# MBRL Planner
# ---------------------------------------------------------------------------


class TestMBRLPlanner:
    def test_choose_action_when_nfm_cold(self):
        fm = NeuralForwardModel("a1", seed=42)
        planner = MBRLPlanner("a1", fm, seed=42)
        agent = MockAgent()
        ctx = MockContext()
        action, _ = planner.choose_action(agent, ctx)
        assert action in ACTION_INDEX

    def test_record_and_train(self):
        fm = NeuralForwardModel("a1", seed=42)
        planner = MBRLPlanner("a1", fm, seed=42)
        state_vec = torch.randn(124)
        for _ in range(20):
            planner.record_transition(state_vec, "move", 0.5)
        loss = planner.train_step()
        assert loss is not None
        assert loss > 0.0

    def test_imagination_uses_nfm_when_warm(self):
        fm = NeuralForwardModel("a1", seed=42)
        # Warm up the NFM
        before = {
            "hunger": 0.5,
            "fatigue": 0.3,
            "energy": 0.7,
            "health": 1.0,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.4,
            "age": 50,
            "is_night": False,
        }
        after = dict(before)
        after["hunger"] = 0.45
        for _ in range(12):
            fm.record_experience(before, after, "move", "field")
        fm.train_step()
        assert fm.is_warm

        planner = MBRLPlanner("a1", fm, seed=42)
        agent = MockAgent()
        ctx = MockContext()
        action, _ = planner.choose_action(agent, ctx)
        assert action in ACTION_INDEX

    def test_state_dict_roundtrip(self):
        fm = NeuralForwardModel("a1", seed=42)
        planner = MBRLPlanner("a1", fm, seed=42)
        state = planner.state_dict()
        planner2 = MBRLPlanner("a1", fm, seed=42)
        planner2.load_state_dict(state)
        assert planner2._step_count == state["step_count"]


# ---------------------------------------------------------------------------
# Reward Function
# ---------------------------------------------------------------------------


class TestComputeReward:
    def test_alive_positive_reward(self):
        before = {
            "hunger": 0.5,
            "fatigue": 0.3,
            "energy": 0.7,
            "fear": 0.1,
            "calm": 0.8,
            "health": 1.0,
        }
        after = {
            "hunger": 0.4,
            "fatigue": 0.3,
            "energy": 0.8,
            "fear": 0.1,
            "calm": 0.8,
            "health": 1.0,
        }
        r = compute_reward(before, after, True)
        assert r > 0

    def test_death_penalty(self):
        before = {
            "hunger": 0.5,
            "fatigue": 0.3,
            "energy": 0.7,
            "fear": 0.1,
            "calm": 0.8,
            "health": 1.0,
        }
        after = {
            "hunger": 0.5,
            "fatigue": 0.3,
            "energy": 0.7,
            "fear": 0.1,
            "calm": 0.8,
            "health": 1.0,
        }
        r = compute_reward(before, after, False)
        assert r == -10.0

    def test_hunger_increase_negative(self):
        before = {
            "hunger": 0.5,
            "fatigue": 0.3,
            "energy": 0.7,
            "fear": 0.1,
            "calm": 0.8,
            "health": 1.0,
        }
        after = {
            "hunger": 0.6,
            "fatigue": 0.3,
            "energy": 0.7,
            "fear": 0.1,
            "calm": 0.8,
            "health": 1.0,
        }
        r = compute_reward(before, after, True)
        assert r < 0


# ---------------------------------------------------------------------------
# MBRL Manager
# ---------------------------------------------------------------------------


class TestMBRLManager:
    def test_lifecycle(self):
        mgr = MBRLManager()
        fm = NeuralForwardModel("a1", seed=1)
        p1 = mgr.get_or_create("a1", fm, seed=1)
        p2 = mgr.get_or_create("a1", fm, seed=1)
        assert p1 is p2
        assert mgr.get("a2") is None

    def test_train_all(self):
        mgr = MBRLManager()
        fm = NeuralForwardModel("a1", seed=1)
        p = mgr.get_or_create("a1", fm, seed=1)
        for _ in range(20):
            p.record_transition(torch.randn(124), "move", 0.5)
        losses = mgr.train_all()
        assert losses["a1"] is not None
