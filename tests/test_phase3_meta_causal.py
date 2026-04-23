from __future__ import annotations

import pytest
import torch

from village_sim.cognition.deep_meta_learning import (
    DeepMetaLearner,
    DeepMetaLearningManager,
    _ContextEmbeddingNet,
)
from village_sim.cognition.neural_causal import (
    NeuralCausalDiscovery,
    NeuralCausalManager,
    _CausalGNN,
    STATE_VARIABLES,
    NUM_VARS,
)


# ---------------------------------------------------------------------------
# Deep Meta-Learning
# ---------------------------------------------------------------------------


class TestContextEmbeddingNet:
    def test_output_shape(self):
        net = _ContextEmbeddingNet()
        x = torch.randn(6)
        out = net(x)
        assert out.shape == (7,)
        assert (out >= 0).all() and (out <= 1).all()


class TestDeepMetaLearner:
    def test_predict_modulation(self):
        learner = DeepMetaLearner("a1", seed=42)
        mods = learner.predict_modulation(
            is_night=False,
            alive_count=5,
            avg_hunger=0.5,
            avg_energy=0.7,
            resource_field=0.8,
            resource_forest=0.6,
        )
        assert set(mods.keys()) == {
            "hunger",
            "fatigue",
            "fear",
            "curiosity",
            "social",
            "altruism",
            "calm",
        }
        for v in mods.values():
            assert 0.0 <= v <= 1.0

    def test_record_and_train(self):
        learner = DeepMetaLearner("a1", seed=42)
        ctx = learner.encode_context(False, 5, 0.5, 0.7, 0.8, 0.6)
        target = torch.rand(7)
        for _ in range(20):
            learner.record(ctx, target)
        loss = learner.train_step()
        assert loss is not None
        assert loss > 0.0

    def test_state_dict_roundtrip(self):
        learner = DeepMetaLearner("a1", seed=42)
        state = learner.state_dict()
        learner2 = DeepMetaLearner("a1", seed=42)
        learner2.load_state_dict(state)
        assert learner2._step_count == state["step_count"]


class TestDeepMetaLearningManager:
    def test_lifecycle(self):
        mgr = DeepMetaLearningManager()
        l1 = mgr.get_or_create("a1", seed=1)
        l2 = mgr.get_or_create("a1", seed=1)
        assert l1 is l2


# ---------------------------------------------------------------------------
# Neural Causal Discovery
# ---------------------------------------------------------------------------


class TestCausalGNN:
    def test_forward_shape(self):
        gnn = _CausalGNN()
        state = torch.rand(NUM_VARS)
        deltas, adj = gnn(state)
        assert deltas.shape == (NUM_VARS,)
        assert adj.shape == (NUM_VARS, NUM_VARS)
        # Diagonal should be zero
        assert (torch.diag(adj) == 0).all()

    def test_adjacency_is_soft(self):
        gnn = _CausalGNN()
        state = torch.rand(NUM_VARS)
        _, adj = gnn(state)
        assert (adj >= 0).all() and (adj <= 1).all()


class TestNeuralCausalDiscovery:
    def test_record_and_train(self):
        engine = NeuralCausalDiscovery("a1", seed=42)
        for _ in range(20):
            state = torch.rand(NUM_VARS)
            delta = torch.randn(NUM_VARS) * 0.1
            engine.record_transition(state, delta)
        loss = engine.train_step()
        assert loss is not None
        assert loss > 0.0

    def test_causal_graph(self):
        engine = NeuralCausalDiscovery("a1", seed=42)
        for _ in range(20):
            state = torch.rand(NUM_VARS)
            delta = torch.randn(NUM_VARS) * 0.1
            engine.record_transition(state, delta)
        engine.train_step()
        graph = engine.get_causal_graph()
        assert graph is not None
        # At least some edges should have been learned
        assert len(graph) > 0

    def test_state_dict_roundtrip(self):
        engine = NeuralCausalDiscovery("a1", seed=42)
        state = engine.state_dict()
        engine2 = NeuralCausalDiscovery("a1", seed=42)
        engine2.load_state_dict(state)
        assert engine2._step_count == state["step_count"]


class TestNeuralCausalManager:
    def test_lifecycle(self):
        mgr = NeuralCausalManager()
        e1 = mgr.get_or_create("a1", seed=1)
        e2 = mgr.get_or_create("a1", seed=1)
        assert e1 is e2

    def test_train_all(self):
        mgr = NeuralCausalManager()
        e = mgr.get_or_create("a1", seed=1)
        for _ in range(20):
            e.record_transition(torch.rand(NUM_VARS), torch.randn(NUM_VARS) * 0.1)
        losses = mgr.train_all()
        assert losses["a1"] is not None
