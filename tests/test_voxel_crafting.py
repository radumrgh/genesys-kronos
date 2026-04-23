from __future__ import annotations

import pytest

from village_sim.voxel import BlockType, VoxelPos, VoxelWorld, FirstPersonPerception
from village_sim.crafting import RecipeDatabase, ToolInventionEngine, CraftingRecipe


# ---------------------------------------------------------------------------
# Voxel World
# ---------------------------------------------------------------------------


class TestVoxelWorld:
    def test_creation(self):
        world = VoxelWorld(seed=42)
        assert world.seed == 42

    def test_get_set_block(self):
        world = VoxelWorld(seed=1)
        world.set_block(0, 50, 0, BlockType.STONE)
        assert world.get_block(0, 50, 0) == BlockType.STONE
        assert world.get_block(0, 51, 0) == BlockType.AIR

    def test_is_solid(self):
        world = VoxelWorld(seed=1)
        world.set_block(1, 1, 1, BlockType.DIRT)
        assert world.is_solid(1, 1, 1) is True
        assert world.is_solid(1, 100, 1) is False

    def test_raycast_hits_block(self):
        world = VoxelWorld(seed=1)
        world.set_block(0, 5, 0, BlockType.STONE)
        result = world.raycast((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), max_distance=20.0)
        assert result is not None
        hit_pos, normal = result
        assert hit_pos.y >= 0

    def test_raycast_miss(self):
        world = VoxelWorld(seed=1)
        result = world.raycast((0.0, 100.0, 0.0), (0.0, 1.0, 0.0), max_distance=5.0)
        assert result is None

    def test_get_local_blocks(self):
        world = VoxelWorld(seed=1)
        blocks = world.get_local_blocks(VoxelPos(0, 5, 0), radius=1)
        assert len(blocks) == 27  # 3x3x3


class TestVoxelPos:
    def test_add(self):
        a = VoxelPos(1, 2, 3)
        b = VoxelPos(4, 5, 6)
        c = a + b
        assert c == VoxelPos(5, 7, 9)

    def test_neighbors(self):
        pos = VoxelPos(0, 0, 0)
        n = pos.neighbors()
        assert len(n) == 6


class TestFirstPersonPerception:
    def test_perceive_shape(self):
        world = VoxelWorld(seed=1)
        fp = FirstPersonPerception("a1")
        features = fp.perceive(world, (0.0, 10.0, 0.0), yaw=0.0, pitch=0.0)
        assert features.shape == (32,)


# ---------------------------------------------------------------------------
# Crafting System
# ---------------------------------------------------------------------------


class TestRecipeDatabase:
    def test_has_recipes(self):
        db = RecipeDatabase()
        assert len(db.recipes) >= 100

    def test_can_craft_true(self):
        db = RecipeDatabase()
        db.recipes[0].discovered = True
        inv = {"wood": 10, "stick": 10}
        assert db.can_craft(db.recipes[0], inv) is True

    def test_can_craft_false(self):
        db = RecipeDatabase()
        db.recipes[0].discovered = True
        inv = {"wood": 0}
        assert db.can_craft(db.recipes[0], inv) is False

    def test_craft_consumes_inputs(self):
        db = RecipeDatabase()
        db.recipes[0].discovered = True
        inv = {"wood": 10, "stick": 10}
        success = db.craft(db.recipes[0], inv)
        assert success is True
        assert inv.get("wood", 0) < 10

    def test_get_by_output(self):
        db = RecipeDatabase()
        recipes = db.get_by_output("stick")
        assert len(recipes) > 0

    def test_get_by_input(self):
        db = RecipeDatabase()
        recipes = db.get_by_input("wood")
        assert len(recipes) > 0


class TestToolInventionEngine:
    def test_discovery_rate_zero(self):
        db = RecipeDatabase()
        engine = ToolInventionEngine(db)
        assert engine.get_discovery_rate() == 0.0

    def test_try_combine_may_discover(self):
        db = RecipeDatabase()
        # Mark one recipe as undiscovered but valid
        for r in db.recipes:
            r.discovered = False
        engine = ToolInventionEngine(db, rng=__import__("random").Random(42))
        inv = {"wood": 5, "stick": 5}
        result = engine.try_combine("wood", "stick", inv)
        # May or may not discover based on rng
        assert result is None or isinstance(result, CraftingRecipe)

    def test_suggest_experiment(self):
        db = RecipeDatabase()
        engine = ToolInventionEngine(db)
        inv = {"wood": 5, "stone": 3, "iron_ingot": 2}
        pair = engine.suggest_experiment(inv)
        assert pair is not None
        assert len(pair) == 2

    def test_discovery_rate_after_discover(self):
        db = RecipeDatabase()
        engine = ToolInventionEngine(db)
        for r in db.recipes:
            r.discovered = False
        # Manually discover one
        db.recipes[0].discovered = True
        assert engine.get_discovery_rate() == 1.0 / len(db.recipes)
