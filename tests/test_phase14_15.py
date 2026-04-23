from __future__ import annotations

import pytest
import random
import torch

from village_sim.cognition.evolutionary_memory import (
    EvolutionaryMemory,
    EvolvedStrategy,
)
from village_sim.cognition.evolutionary_pressure import FitnessSnapshot
from village_sim.cognition.voxel_perception import (
    VoxelCNN,
    VoxelPerception,
    VoxelPerceptionManager,
)
from village_sim.voxel import VoxelWorld, BlockType
from village_sim.world.models import GridPosition


# ---------------------------------------------------------------------------
# Phase 14: Evolutionary Memory
# ---------------------------------------------------------------------------


class FakeAgent:
    def __init__(self, agent_id, age=100, inventory=None):
        self.agent_id = agent_id
        self.age = age
        self.inventory = inventory or {"food": 10, "wood": 5}
        self.trust = {}
        self.artifacts = []
        self.discovered_macros = []
        self.genetic_weights = {
            "hunger": 0.5,
            "fatigue": 0.5,
            "social": 0.5,
            "calm": 0.5,
        }
        self.active_strategies = []


class TestEvolutionaryMemory:
    def test_archive_high_fitness_strategy(self):
        em = EvolutionaryMemory(random.Random(42))
        snap = FitnessSnapshot(
            agent_id="a1",
            survival_ticks=100,
            resources_gathered=50,
            structures_built=2,
            tools_crafted=1,
        )
        agents = [FakeAgent("a1", inventory={"food": 60})]
        archived = em.archive_generation({"a1": snap}, agents)
        assert len(archived) > 0
        assert len(em.hall_of_fame) > 0

    def test_low_fitness_not_archived(self):
        em = EvolutionaryMemory(random.Random(42))
        snap = FitnessSnapshot(
            agent_id="a1",
            survival_ticks=10,
            resources_gathered=2,
        )
        agents = [FakeAgent("a1")]
        archived = em.archive_generation({"a1": snap}, agents)
        assert len(archived) == 0
        assert len(em.hall_of_fame) == 0

    def test_reinforce_existing_strategy(self):
        em = EvolutionaryMemory(random.Random(42))
        snap1 = FitnessSnapshot(
            agent_id="a1",
            survival_ticks=100,
            resources_gathered=50,
            structures_built=2,
        )
        agents = [FakeAgent("a1", inventory={"food": 60})]
        em.archive_generation({"a1": snap1}, agents)

        snap2 = FitnessSnapshot(
            agent_id="a2",
            survival_ticks=120,
            resources_gathered=55,
            structures_built=2,
        )
        agents2 = [FakeAgent("a2", inventory={"food": 65})]
        archived = em.archive_generation({"a2": snap2}, agents2)
        # Should reinforce, not create new
        assert any("Reinforced" in a for a in archived)
        assert len(em.hall_of_fame) == 1

    def test_hall_of_fame_size_limit(self):
        em = EvolutionaryMemory(random.Random(42))
        em.HALL_OF_FAME_SIZE = 3
        for i in range(5):
            snap = FitnessSnapshot(
                agent_id=f"a{i}",
                survival_ticks=100 + i * 10,
                resources_gathered=50,
                structures_built=2,
                tools_crafted=i,
            )
            agents = [FakeAgent(f"a{i}", inventory={"food": 60})]
            em.archive_generation({f"a{i}": snap}, agents)
        assert len(em.hall_of_fame) <= 3

    def test_suggest_strategy_low_fitness(self):
        em = EvolutionaryMemory(random.Random(42))
        snap = FitnessSnapshot(
            agent_id="a1",
            survival_ticks=100,
            resources_gathered=50,
            structures_built=2,
        )
        agents = [FakeAgent("a1", inventory={"food": 60})]
        em.archive_generation({"a1": snap}, agents)

        suggestions = em.suggest_strategy(current_fitness=10.0)
        assert len(suggestions) > 0

    def test_apply_strategy_adjusts_weights(self):
        em = EvolutionaryMemory(random.Random(42))
        agent = FakeAgent("a1")
        strategy = EvolvedStrategy(
            strategy_id="gather_socialize",
            description="gather then socialize",
            components=["gather", "socialize"],
            avg_fitness=100.0,
            generation=1,
        )
        success = em.apply_strategy_to_agent(agent, strategy)
        assert success is True
        assert agent.genetic_weights["hunger"] > 0.5
        assert agent.genetic_weights["social"] > 0.5
        assert "gather_socialize" in agent.active_strategies

    def test_confidence_decay(self):
        em = EvolutionaryMemory(random.Random(42))
        snap = FitnessSnapshot(
            agent_id="a1",
            survival_ticks=100,
            resources_gathered=50,
            structures_built=2,
        )
        agents = [FakeAgent("a1", inventory={"food": 60})]
        em.archive_generation({"a1": snap}, agents)
        initial_conf = em.hall_of_fame[0].confidence

        # Archive a few more generations without reinforcing
        for _ in range(10):
            em.archive_generation({}, [])

        assert em.hall_of_fame[0].confidence < initial_conf

    def test_state_dict_roundtrip(self):
        em = EvolutionaryMemory(random.Random(42))
        snap = FitnessSnapshot(
            agent_id="a1",
            survival_ticks=100,
            resources_gathered=50,
            structures_built=2,
        )
        agents = [FakeAgent("a1", inventory={"food": 60})]
        em.archive_generation({"a1": snap}, agents)

        state = em.state_dict()
        em2 = EvolutionaryMemory(random.Random(99))
        em2.load_state_dict(state)
        assert len(em2.hall_of_fame) == len(em.hall_of_fame)


# ---------------------------------------------------------------------------
# Phase 15: 3D CNN Perception
# ---------------------------------------------------------------------------


class TestVoxelCNN:
    def test_forward_shape(self):
        cnn = VoxelCNN(volume_size=8, output_dim=64, seed=1)
        batch = torch.zeros(2, 8, 8, 8, dtype=torch.long)
        out = cnn(batch)
        assert out.shape == (2, 64)

    def test_embedding_lookup(self):
        cnn = VoxelCNN(volume_size=8, output_dim=64, seed=1)
        # Different block types should give different initial embeddings
        vol1 = torch.zeros(1, 8, 8, 8, dtype=torch.long)
        vol2 = torch.ones(1, 8, 8, 8, dtype=torch.long)
        out1 = cnn(vol1)
        out2 = cnn(vol2)
        assert not torch.allclose(out1, out2)

    def test_single_batch(self):
        cnn = VoxelCNN(volume_size=8, output_dim=32, seed=2)
        vol = torch.randint(0, 10, (1, 8, 8, 8))
        out = cnn(vol)
        assert out.shape == (1, 32)


class TestVoxelPerception:
    def test_extract_volume_shape(self):
        vworld = VoxelWorld(seed=1)
        vp = VoxelPerception(vworld, volume_size=8, output_dim=64)
        vol = vp._extract_volume(GridPosition(0, 5, 0))
        assert vol.shape == (8, 8, 8)

    def test_perceive_returns_feature_vector(self):
        vworld = VoxelWorld(seed=1)
        vp = VoxelPerception(vworld, volume_size=8, output_dim=64)
        features = vp.perceive(GridPosition(0, 5, 0))
        assert features.shape == (64,)
        assert features.dtype == torch.float32

    def test_different_positions_different_features(self):
        vworld = VoxelWorld(seed=1)
        vworld.set_block(5, 5, 5, BlockType.STONE)
        vp = VoxelPerception(vworld, volume_size=8, output_dim=64)
        f1 = vp.perceive(GridPosition(0, 5, 0))
        f2 = vp.perceive(GridPosition(5, 5, 5))
        assert not torch.allclose(f1, f2)

    def test_state_dict_roundtrip(self):
        vworld = VoxelWorld(seed=1)
        vp = VoxelPerception(vworld, volume_size=8, output_dim=64)
        state = vp.state_dict()
        vp2 = VoxelPerception(vworld, volume_size=8, output_dim=64)
        vp2.load_state_dict(state)
        assert vp2.volume_size == vp.volume_size


class TestVoxelPerceptionManager:
    def test_get_or_create(self):
        mgr = VoxelPerceptionManager()
        vworld = VoxelWorld(seed=1)
        vp = mgr.get_or_create("a1", vworld)
        assert vp is not None
        vp2 = mgr.get_or_create("a1", vworld)
        assert vp2 is vp

    def test_remove(self):
        mgr = VoxelPerceptionManager()
        vworld = VoxelWorld(seed=1)
        mgr.get_or_create("a1", vworld)
        mgr.remove("a1")
        assert mgr.get("a1") is None
