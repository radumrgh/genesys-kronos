from __future__ import annotations

import torch

from village_sim.cognition.deep_meta_learning import (
    DeepMetaLearner,
    DeepMetaLearningManager,
    _ContextEmbeddingNet,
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
