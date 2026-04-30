from __future__ import annotations

import torch

from village_sim.cognition.redstone_cooperation import (
    RedstoneProjectManager,
)
from village_sim.cognition.adaptive_perception import (
    AdaptiveVoxelCNN,
    PredictionHead,
    ValueHead,
    PerceptionExperienceBuffer,
    OnlinePerceptionTrainer,
)
from village_sim.cognition.redstone_planner import RedstonePlanner
from village_sim.cognition.redstone_learner import RedstoneLearner, RedstonePattern
from village_sim.cognition.transfer import AgentCognitiveState
from village_sim.voxel import BlockType
from village_sim.world.models import GridPosition


# ---------------------------------------------------------------------------
# Phase 16: Multi-Agent Cooperation
# ---------------------------------------------------------------------------


class FakeAgentCoop:
    def __init__(self, agent_id, name, inventory=None):
        self.agent_id = agent_id
        self.name = name
        self.inventory = inventory or {}
        self.trust = {}
        self.energy = 0.5
        self.joy = 0.0

    def update_trust(self, target_id, delta):
        new_value = max(0.0, min(1.0, self.trust.get(target_id, 0.5) + delta))
        self.trust[target_id] = new_value
        return new_value


class TestRedstoneProjectManager:
    def test_register_project(self):
        mgr = RedstoneProjectManager()
        proj = mgr.register_project(
            pattern_id="clock",
            components=["lever", "redstone_dust", "piston"],
            leader_id="a1",
            member_ids=["a1", "a2"],
        )
        assert proj.project_id.startswith("proj_")
        assert proj.leader_id == "a1"
        assert "a2" in proj.members

    def test_assign_roles(self):
        mgr = RedstoneProjectManager()
        proj = mgr.register_project(
            pattern_id="clock",
            components=["lever", "redstone_dust"],
            leader_id="a1",
            member_ids=["a1", "a2", "a3"],
        )
        inv = {
            "a1": {"redstone": 5, "lever": 1},
            "a2": {},
            "a3": {"wood": 10},
        }
        success = mgr.assign_roles(proj.project_id, inv)
        assert success is True
        assert proj.assignments["a1"].role in ("builder", "tester")
        assert proj.assignments["a2"].role == "gatherer"

    def test_record_placement(self):
        mgr = RedstoneProjectManager()
        proj = mgr.register_project(
            pattern_id="clock",
            components=["lever"],
            leader_id="a1",
            member_ids=["a1"],
        )
        mgr.assign_roles(proj.project_id, {"a1": {"lever": 1}})
        ok = mgr.record_placement(
            proj.project_id, "a1", GridPosition(0, 5, 0), BlockType.LEVER
        )
        assert ok is True
        assert len(proj.placed_blocks) == 1

    def test_distribute_reward(self):
        mgr = RedstoneProjectManager()
        proj = mgr.register_project(
            pattern_id="clock",
            components=["lever"],
            leader_id="a1",
            member_ids=["a1", "a2"],
        )
        proj.status = "complete"
        agents = [
            FakeAgentCoop("a1", "Alice"),
            FakeAgentCoop("a2", "Bob"),
        ]
        logs = mgr.distribute_reward(proj.project_id, agents)
        assert len(logs) > 0
        assert agents[0].joy > 0

    def test_get_agent_project(self):
        mgr = RedstoneProjectManager()
        proj = mgr.register_project(
            pattern_id="clock",
            components=["lever"],
            leader_id="a1",
            member_ids=["a1"],
        )
        found = mgr.get_agent_project("a1")
        assert found is not None
        assert found.project_id == proj.project_id

    def test_state_dict_roundtrip(self):
        mgr = RedstoneProjectManager()
        mgr.register_project(
            pattern_id="clock",
            components=["lever"],
            leader_id="a1",
            member_ids=["a1", "a2"],
        )
        state = mgr.state_dict()
        mgr2 = RedstoneProjectManager()
        mgr2.load_state_dict(state)
        assert len(mgr2.projects) == 1


# ---------------------------------------------------------------------------
# Phase 17: Adaptive VoxelCNN
# ---------------------------------------------------------------------------


class TestAdaptiveVoxelCNN:
    def test_forward_returns_dict(self):
        model = AdaptiveVoxelCNN(
            volume_size=8, feature_dim=64, num_block_types=32, seed=1
        )
        vol = torch.zeros(2, 8, 8, 8, dtype=torch.long)
        out = model(vol)
        assert "features" in out
        assert "prediction" in out
        assert "value" in out
        assert out["features"].shape == (2, 64)
        assert out["value"].shape == (2, 1)

    def test_prediction_head_shape(self):
        head = PredictionHead(feature_dim=64, volume_size=8, num_block_types=32)
        feat = torch.randn(2, 64)
        pred = head(feat)
        assert pred.shape == (2, 32, 8, 8, 8)

    def test_value_head_shape(self):
        head = ValueHead(feature_dim=64)
        feat = torch.randn(2, 64)
        val = head(feat)
        assert val.shape == (2, 1)

    def test_experience_buffer_sample(self):
        buf = PerceptionExperienceBuffer(capacity=100)
        for i in range(50):
            buf.push(
                torch.zeros(8, 8, 8, dtype=torch.long),
                "move",
                torch.ones(8, 8, 8, dtype=torch.long),
                float(i),
                False,
            )
        batch = buf.sample(batch_size=16)
        assert batch is not None
        assert batch["voxels"].shape == (16, 8, 8, 8)
        assert batch["rewards"].shape == (16,)

    def test_experience_buffer_not_enough(self):
        buf = PerceptionExperienceBuffer(capacity=100)
        buf.push(torch.zeros(8, 8, 8), "a", torch.ones(8, 8, 8), 1.0, False)
        batch = buf.sample(batch_size=16)
        assert batch is None

    def test_trainer_train_step(self):
        model = AdaptiveVoxelCNN(
            volume_size=8, feature_dim=32, num_block_types=16, seed=1
        )
        trainer = OnlinePerceptionTrainer(model, lr=1e-3)
        buf = PerceptionExperienceBuffer(capacity=100)
        for _ in range(40):
            buf.push(
                torch.randint(0, 16, (8, 8, 8)),
                "move",
                torch.randint(0, 16, (8, 8, 8)),
                1.0,
                False,
            )
        batch = buf.sample(batch_size=16)
        losses = trainer.train_step(batch)
        assert "prediction_loss" in losses
        assert "value_loss" in losses
        assert "contrastive_loss" in losses
        assert "total_loss" in losses
        assert losses["total_loss"] > 0

    def test_trainer_soft_update(self):
        model = AdaptiveVoxelCNN(
            volume_size=8, feature_dim=32, num_block_types=16, seed=1
        )
        trainer = OnlinePerceptionTrainer(model, tau=0.1)
        # Check target params changed after soft update
        old_target = list(trainer.target_model.parameters())[0].data.clone()
        buf = PerceptionExperienceBuffer(capacity=100)
        for _ in range(40):
            buf.push(
                torch.randint(0, 16, (8, 8, 8)),
                "move",
                torch.randint(0, 16, (8, 8, 8)),
                1.0,
                False,
            )
        batch = buf.sample(batch_size=16)
        trainer.train_step(batch)
        new_target = list(trainer.target_model.parameters())[0].data
        assert not torch.equal(old_target, new_target)


# ---------------------------------------------------------------------------
# Phase 18: Redstone Planner
# ---------------------------------------------------------------------------


class FakeAgentPlan:
    def __init__(self, curiosity=0.6, ambition="knowledge", inventory=None):
        self.agent_id = "a1"
        self.curiosity = curiosity
        self.ambition = ambition
        self.inventory = (
            inventory if inventory is not None else {"redstone": 5, "stone": 10}
        )
        self.goal_stack = []


class TestRedstonePlanner:
    def test_plan_circuit(self):
        pattern = RedstonePattern(
            pattern_id="pat_1",
            input_desc="lever ON",
            output_desc="piston extends",
            components=["lever", "redstone_dust", "piston"],
            confidence=0.8,
        )
        agent = FakeAgentPlan()
        root = RedstonePlanner.plan_circuit(pattern, agent)
        assert root is not None
        assert root.name == "build_redstone_circuit"
        # Should have gather, place, and test subgoals
        assert len(root.subgoals) == 3

    def test_should_plan_redstone_true(self):
        learner = RedstoneLearner()
        learner.patterns["test"] = RedstonePattern(
            pattern_id="test",
            input_desc="a",
            output_desc="b",
            components=["lever"],
            confidence=0.5,
        )
        agent = FakeAgentPlan(curiosity=0.6, inventory={"redstone": 1})
        assert RedstonePlanner.should_plan_redstone(agent, learner) is True

    def test_should_plan_redstone_false_no_materials(self):
        learner = RedstoneLearner()
        learner.patterns["test"] = RedstonePattern(
            pattern_id="test",
            input_desc="a",
            output_desc="b",
            components=["lever"],
            confidence=0.5,
        )
        agent = FakeAgentPlan(curiosity=0.6, inventory={})
        assert RedstonePlanner.should_plan_redstone(agent, learner) is False

    def test_select_best_pattern(self):
        learner = RedstoneLearner()
        learner.patterns["p1"] = RedstonePattern(
            pattern_id="p1",
            input_desc="a",
            output_desc="b",
            components=["lever"],
            confidence=0.8,
            observed_count=5,
        )
        agent = FakeAgentPlan(inventory={"lever": 1, "stick": 5})
        best = RedstonePlanner.select_best_pattern(agent, learner)
        assert best is not None
        assert best.pattern_id == "p1"


# ---------------------------------------------------------------------------
# Phase 19: Transfer Learning v2
# ---------------------------------------------------------------------------


class FakeAgentTransfer:
    def __init__(self):
        self.agent_id = "a1"
        self.genetic_weights = {"hunger": 0.8, "social": 0.3}
        self.beliefs = {}
        self.rules = []
        self.mental_models = {}
        self.redstone_learner = RedstoneLearner()
        self.redstone_learner.patterns["test"] = RedstonePattern(
            pattern_id="test",
            input_desc="lever ON",
            output_desc="piston extends",
            components=["lever", "piston"],
            confidence=0.6,
            observed_count=3,
        )
        self.strategy_history = []
        self.plan_success_rate = 0.75
        self.inner_monologue = []


class FakeEngine:
    pass


class TestTransferV2:
    def test_extract_evolved_weights(self):
        agent = FakeAgentTransfer()
        cs = AgentCognitiveState.from_agent(agent, FakeEngine())
        assert cs.evolved_weights_snapshot is not None
        assert cs.evolved_weights_snapshot["hunger"] == 0.8

    def test_extract_redstone_patterns(self):
        agent = FakeAgentTransfer()
        cs = AgentCognitiveState.from_agent(agent, FakeEngine())
        assert len(cs.redstone_patterns_snapshot) > 0
        assert cs.redstone_patterns_snapshot[0]["pattern_id"] == "test"

    def test_apply_restores_weights(self):
        agent = FakeAgentTransfer()
        cs = AgentCognitiveState.from_agent(agent, FakeEngine())
        new_agent = FakeAgentTransfer()
        new_agent.genetic_weights = {"hunger": 0.5, "social": 0.5}
        cs.apply_to_agent(new_agent, FakeEngine())
        assert new_agent.genetic_weights["hunger"] == 0.8

    def test_apply_restores_redstone_patterns(self):
        agent = FakeAgentTransfer()
        cs = AgentCognitiveState.from_agent(agent, FakeEngine())
        new_agent = FakeAgentTransfer()
        new_agent.redstone_learner = RedstoneLearner()
        cs.apply_to_agent(new_agent, FakeEngine())
        assert len(new_agent.redstone_learner.patterns) > 0

    def test_apply_adds_transplant_monologue(self):
        agent = FakeAgentTransfer()
        cs = AgentCognitiveState.from_agent(agent, FakeEngine())
        new_agent = FakeAgentTransfer()
        new_agent.inner_monologue = []
        cs.apply_to_agent(new_agent, FakeEngine())
        assert any("another world" in m for m in new_agent.inner_monologue)

    def test_performance_snapshot(self):
        agent = FakeAgentTransfer()
        cs = AgentCognitiveState.from_agent(agent, FakeEngine())
        assert cs.performance_snapshot["plan_success_rate"] == 0.75
        assert cs.performance_snapshot["age"] == 0
