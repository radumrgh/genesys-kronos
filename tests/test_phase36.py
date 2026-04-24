from __future__ import annotations

import pytest
import torch

from village_sim.cognition.extended_world_model import (
    ExtendedWorldModel,
    ExtendedWorldModelWrapper,
    ExtendedWorldModelManager,
    SELF_DELTAS,
    TERRAIN_DELTAS,
    AGENT_DELTAS,
    RESOURCE_DELTAS,
)


class TestExtendedWorldModel:
    def test_curriculum_starts_at_phase_0(self):
        model = ExtendedWorldModel(input_dim=50)
        assert model.curriculum_phase == 0
        outputs = model(torch.randn(2, 50))
        assert "self" in outputs
        assert "terrain" not in outputs
        assert "agent" not in outputs
        assert "resource" not in outputs

    def test_curriculum_advances_manually(self):
        model = ExtendedWorldModel(input_dim=50)
        model.set_curriculum_phase(1)
        outputs = model(torch.randn(2, 50))
        assert "self" in outputs
        assert "terrain" in outputs
        assert "agent" not in outputs

    def test_curriculum_auto_advance(self):
        model = ExtendedWorldModel(input_dim=50)
        model._min_steps_per_phase = 1
        # Phase 0: self loss below threshold -> advance to 1
        advanced = model.maybe_advance_curriculum({"self": 0.01})
        assert advanced is True
        assert model.curriculum_phase == 1

    def test_curriculum_no_advance_when_loss_high(self):
        model = ExtendedWorldModel(input_dim=50)
        model._min_steps_per_phase = 1
        advanced = model.maybe_advance_curriculum({"self": 0.20})
        assert advanced is False
        assert model.curriculum_phase == 0

    def test_wrapper_predict_returns_self_deltas(self):
        wrapper = ExtendedWorldModelWrapper("test_agent")
        state = {
            "hunger": 0.5,
            "fatigue": 0.5,
            "energy": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.5,
            "age": 100,
            "is_night": False,
            "terrain_type": 4.0,
            "resource_density": 0.5,
            "nearby_agent_count": 2.0,
            "avg_nearby_trust": 0.6,
            "inventory_size": 3.0,
        }
        result = wrapper.predict(state, "move", "field")
        assert "delta_hunger" in result
        assert "delta_energy" in result
        assert len([k for k in result if k.startswith("delta_")]) >= len(SELF_DELTAS)

    def test_wrapper_predict_extended_when_curriculum_advanced(self):
        wrapper = ExtendedWorldModelWrapper("test_agent")
        wrapper.model.set_curriculum_phase(3)
        state = {
            "hunger": 0.5,
            "fatigue": 0.5,
            "energy": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.5,
            "age": 100,
            "is_night": False,
            "terrain_type": 4.0,
            "resource_density": 0.5,
            "nearby_agent_count": 2.0,
            "avg_nearby_trust": 0.6,
            "inventory_size": 3.0,
        }
        result = wrapper.predict(state, "move", "field")
        # All heads active
        for name in TERRAIN_DELTAS + AGENT_DELTAS + RESOURCE_DELTAS:
            assert name in result

    def test_wrapper_record_and_train(self):
        wrapper = ExtendedWorldModelWrapper("test_agent")
        before = {
            "hunger": 0.5,
            "fatigue": 0.5,
            "energy": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.5,
            "age": 100,
            "is_night": False,
            "terrain_type": 4.0,
            "resource_density": 0.5,
            "nearby_agent_count": 2.0,
            "avg_nearby_trust": 0.6,
            "inventory_size": 3.0,
        }
        after = dict(before)
        after["hunger"] = 0.55
        after["energy"] = 0.48

        for _ in range(15):
            wrapper.record_experience(before, after, "move", "field")

        assert wrapper.is_warm
        loss = wrapper.train_step()
        assert loss is not None
        assert loss > 0.0

    def test_wrapper_head_losses(self):
        wrapper = ExtendedWorldModelWrapper("test_agent")
        before = {
            "hunger": 0.5,
            "fatigue": 0.5,
            "energy": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.5,
            "age": 100,
            "is_night": False,
            "terrain_type": 4.0,
            "resource_density": 0.5,
            "nearby_agent_count": 2.0,
            "avg_nearby_trust": 0.6,
            "inventory_size": 3.0,
        }
        after = dict(before)
        after["hunger"] = 0.55

        for _ in range(15):
            wrapper.record_experience(before, after, "move", "field")

        wrapper.train_step()
        losses = wrapper.head_losses
        assert "self" in losses

    def test_imagine_rollout(self):
        wrapper = ExtendedWorldModelWrapper("test_agent")
        before = {
            "hunger": 0.5,
            "fatigue": 0.5,
            "energy": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.5,
            "age": 100,
            "is_night": False,
            "terrain_type": 4.0,
            "resource_density": 0.5,
            "nearby_agent_count": 2.0,
            "avg_nearby_trust": 0.6,
            "inventory_size": 3.0,
        }
        # Seed some experiences to warm up
        for _ in range(15):
            wrapper.record_experience(before, before, "move", "field")

        rollout = wrapper.imagine_rollout(before, "move", "field", steps=5)
        assert len(rollout) == 5
        for i, step in enumerate(rollout):
            assert step["step"] == i + 1
            assert "predicted_state" in step
            assert "predicted_deltas" in step
            assert "uncertainty" in step
            # Uncertainty grows with depth
            assert step["uncertainty"] > 0.0

    def test_uncertainty_grows_with_depth(self):
        wrapper = ExtendedWorldModelWrapper("test_agent")
        before = {
            "hunger": 0.5,
            "fatigue": 0.5,
            "energy": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.5,
            "age": 100,
            "is_night": False,
            "terrain_type": 4.0,
            "resource_density": 0.5,
            "nearby_agent_count": 2.0,
            "avg_nearby_trust": 0.6,
            "inventory_size": 3.0,
        }
        for _ in range(15):
            wrapper.record_experience(before, before, "move", "field")

        rollout = wrapper.imagine_rollout(before, "move", "field", steps=3)
        uncertainties = [s["uncertainty"] for s in rollout]
        assert uncertainties[0] < uncertainties[1] < uncertainties[2]

    def test_manager_interface(self):
        mgr = ExtendedWorldModelManager()
        m1 = mgr.get_or_create("agent_1", seed=42)
        m2 = mgr.get("agent_1")
        assert m1 is m2
        m3 = mgr.get("agent_2")
        assert m3 is None

    def test_manager_train_all(self):
        mgr = ExtendedWorldModelManager()
        m = mgr.get_or_create("agent_1")
        before = {
            "hunger": 0.5,
            "fatigue": 0.5,
            "energy": 0.5,
            "health": 0.5,
            "fear": 0.1,
            "calm": 0.8,
            "curiosity": 0.5,
            "age": 100,
            "is_night": False,
            "terrain_type": 4.0,
            "resource_density": 0.5,
            "nearby_agent_count": 2.0,
            "avg_nearby_trust": 0.6,
            "inventory_size": 3.0,
        }
        for _ in range(15):
            m.record_experience(before, before, "move", "field")

        losses = mgr.train_all()
        assert "agent_1" in losses
        assert losses["agent_1"] is not None

    def test_state_dict_roundtrip(self):
        wrapper = ExtendedWorldModelWrapper("test_agent")
        wrapper.model.set_curriculum_phase(2)
        state = wrapper.state_dict()

        wrapper2 = ExtendedWorldModelWrapper("test_agent")
        wrapper2.load_state_dict(state)
        assert wrapper2.model.curriculum_phase == 2
        assert wrapper2._step_count == 0
