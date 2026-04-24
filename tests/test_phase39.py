from __future__ import annotations

import pytest
import torch

from village_sim.cognition.learned_tom import ToMPredictor, ToMManager


class TestToMPredictor:
    def test_predict_returns_four_labels(self):
        pred = ToMPredictor("a1")
        probs = pred.predict(
            my_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
            other_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
            relationship={
                "trust": 0.5,
                "familiarity": 0.0,
                "resentment": 0.0,
                "attachment": 0.0,
            },
            context={"is_night": False, "resource_scarcity": 0.5},
        )
        assert set(probs.keys()) == {"cooperate", "compete", "ignore", "deceive"}
        assert sum(probs.values()) == pytest.approx(1.0, abs=0.01)

    def test_train_step_returns_none_when_cold(self):
        pred = ToMPredictor("a1")
        assert pred.train_step() is None

    def test_train_step_returns_loss_when_warm(self):
        pred = ToMPredictor("a1")
        for _ in range(6):
            pred.record(
                my_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                other_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                relationship={
                    "trust": 0.5,
                    "familiarity": 0.0,
                    "resentment": 0.0,
                    "attachment": 0.0,
                },
                context={"is_night": False, "resource_scarcity": 0.5},
                actual_action_label=0,
            )
        loss = pred.train_step()
        assert loss is not None
        assert loss > 0.0

    def test_is_warm_after_warmup(self):
        pred = ToMPredictor("a1")
        assert not pred.is_warm
        for _ in range(4):
            pred.record(
                my_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                other_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                relationship={
                    "trust": 0.5,
                    "familiarity": 0.0,
                    "resentment": 0.0,
                    "attachment": 0.0,
                },
                context={"is_night": False, "resource_scarcity": 0.5},
                actual_action_label=0,
            )
        assert not pred.is_warm
        pred.record(
            my_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
            other_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
            relationship={
                "trust": 0.5,
                "familiarity": 0.0,
                "resentment": 0.0,
                "attachment": 0.0,
            },
            context={"is_night": False, "resource_scarcity": 0.5},
            actual_action_label=0,
        )
        assert pred.is_warm

    def test_state_dict_roundtrip(self):
        pred = ToMPredictor("a1")
        for _ in range(6):
            pred.record(
                my_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                other_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                relationship={
                    "trust": 0.5,
                    "familiarity": 0.0,
                    "resentment": 0.0,
                    "attachment": 0.0,
                },
                context={"is_night": False, "resource_scarcity": 0.5},
                actual_action_label=0,
            )
        pred.train_step()
        state = pred.state_dict()
        pred2 = ToMPredictor("a1")
        pred2.load_state_dict(state)
        assert pred2.is_warm
        assert pred2._steps == pred._steps


class TestToMManager:
    def test_get_or_create_creates_predictor(self):
        mgr = ToMManager("a1")
        p = mgr.get_or_create("a2")
        assert p is not None
        assert isinstance(p, ToMPredictor)

    def test_get_returns_none_when_missing(self):
        mgr = ToMManager("a1")
        assert mgr.get("a2") is None

    def test_train_all_returns_losses(self):
        mgr = ToMManager("a1")
        p = mgr.get_or_create("a2")
        for _ in range(6):
            p.record(
                my_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                other_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                relationship={
                    "trust": 0.5,
                    "familiarity": 0.0,
                    "resentment": 0.0,
                    "attachment": 0.0,
                },
                context={"is_night": False, "resource_scarcity": 0.5},
                actual_action_label=0,
            )
        losses = mgr.train_all()
        assert "a2" in losses
        assert losses["a2"] is not None

    def test_state_dict_roundtrip(self):
        mgr = ToMManager("a1")
        p = mgr.get_or_create("a2")
        for _ in range(6):
            p.record(
                my_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                other_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                relationship={
                    "trust": 0.5,
                    "familiarity": 0.0,
                    "resentment": 0.0,
                    "attachment": 0.0,
                },
                context={"is_night": False, "resource_scarcity": 0.5},
                actual_action_label=0,
            )
        p.train_step()
        state = mgr.state_dict()
        mgr2 = ToMManager("a1")
        mgr2.load_state_dict(state)
        assert mgr2.get("a2") is not None
        assert mgr2.get("a2").is_warm


class TestRecursiveToMFallback:
    def test_simulate_alliance_uses_learned_tom_when_warm(self):
        from village_sim.cognition.recursive_tom import RecursiveTheoryOfMind

        class FakeAgent:
            def __init__(self):
                self.energy = 0.5
                self.hunger = 0.5
                self.fear = 0.1
                self.trust = {"a2": 0.8}
                self.familiarity = {"a2": 0.5}
                self.resentment = {"a2": 0.0}
                self.attachment = {"a2": 0.6}
                self.mental_models = {
                    "a2": {
                        "perceived_reliability": 0.8,
                        "perceived_power": 0.5,
                        "perceived_energy": 0.5,
                        "perceived_hunger": 0.5,
                        "perceived_fear": 0.1,
                    }
                }
                self.tom_manager = ToMManager("a1")

            def trust_of(self, tid):
                return self.trust.get(tid, 0.5)

            def familiarity_of(self, tid):
                return self.familiarity.get(tid, 0.0)

            def resentment_of(self, tid):
                return self.resentment.get(tid, 0.0)

            def attachment_of(self, tid):
                return self.attachment.get(tid, 0.0)

        agent = FakeAgent()
        pred = agent.tom_manager.get_or_create("a2")
        for _ in range(6):
            pred.record(
                my_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                other_state={"energy": 0.5, "hunger": 0.5, "fear": 0.1},
                relationship={
                    "trust": 0.8,
                    "familiarity": 0.5,
                    "resentment": 0.0,
                    "attachment": 0.6,
                },
                context={"is_night": False, "resource_scarcity": 0.5},
                actual_action_label=0,
            )
        pred.train_step()

        result = RecursiveTheoryOfMind.simulate_alliance_formation(agent, "a2", depth=2)
        assert "alliance_value" in result
        assert "net_value" in result
