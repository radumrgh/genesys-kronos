from __future__ import annotations

import pytest

from village_sim.world.models import GridPosition, WorldState
from village_sim.world.physics import PhysicsBody, ContinuousMovement
from village_sim.world.grid import SpatialGrid
from village_sim.voxel import VoxelWorld, BlockType


class TestGridPosition3D:
    def test_default_z_is_zero(self):
        pos = GridPosition(1, 2)
        assert pos.z == 0

    def test_distance_3d(self):
        a = GridPosition(0, 0, 0)
        b = GridPosition(1, 2, 3)
        assert a.distance_to(b) == 6

    def test_clamp_3d(self):
        pos = GridPosition(10, 10, 10)
        clamped = pos.clamp(5, 5, 5)
        assert clamped == GridPosition(4, 4, 4)

    def test_step_toward_3d(self):
        pos = GridPosition(0, 0, 0)
        target = GridPosition(2, 1, 3)
        step = pos.step_toward(target, 10, 10, 10)
        assert step.distance_to(target) < pos.distance_to(target)

    def test_serialization_omits_zero_z(self):
        pos = GridPosition(1, 2)
        d = pos.to_dict()
        assert "z" not in d

    def test_deserialization_missing_z(self):
        pos = GridPosition.from_dict({"x": 1, "y": 2})
        assert pos.z == 0


class TestSpatialGrid3D:
    def test_add_and_query_2d_backward_compat(self):
        grid = SpatialGrid[str]()
        grid.add(GridPosition(1, 2), "a")
        results = grid.query_radius(GridPosition(1, 2), 1)
        assert "a" in results

    def test_query_radius_3d(self):
        grid = SpatialGrid[str]()
        grid.add(GridPosition(0, 0, 0), "origin")
        grid.add(GridPosition(0, 0, 2), "above")
        grid.add(GridPosition(0, 0, 5), "far")
        results = grid.query_radius(GridPosition(0, 0, 0), 3)
        assert "origin" in results
        assert "above" in results
        assert "far" not in results


class TestPhysicsBody3D:
    def test_gravity_pulls_down(self):
        body = PhysicsBody(x=0, y=0, z=10)
        body.vz = 0
        body.step(dt=1.0, world_width=40, world_height=40, world_depth=16)
        assert body.z < 10  # gravity pulled it down

    def test_ground_collision(self):
        body = PhysicsBody(x=0, y=0, z=0.5)
        body.vz = -2.0
        body.step(dt=1.0, world_width=40, world_height=40, world_depth=16)
        assert body.z == PhysicsBody.GROUND_LEVEL

    def test_3d_force(self):
        body = PhysicsBody()
        body.apply_force(1.0, 0.0, 2.0)
        assert body.ax == 1.0
        assert body.az == 2.0

    def test_serialization_roundtrip(self):
        body = PhysicsBody(1.0, 2.0, 3.0)
        body.vx = 0.5
        body.vz = -0.5
        d = body.to_dict()
        restored = PhysicsBody.from_dict(d)
        assert restored.x == 1.0
        assert restored.z == 3.0
        assert restored.vz == -0.5

    def test_backward_compat_from_dict_no_z(self):
        body = PhysicsBody.from_dict({"x": 1.0, "y": 2.0, "vx": 0.1, "vy": 0.2})
        assert body.z == 0.0
        assert body.vz == 0.0


class TestContinuousMovement3D:
    def test_jump_impulse(self):
        class FakeAgent:
            name = "Test"
            position = GridPosition(0, 0, 0)
            physics_body = None
            last_action = ""

            def update_needs(self, energy_delta, fatigue_delta):
                pass

        agent = FakeAgent()
        result = ContinuousMovement.apply_action(
            agent,
            0.0,
            0.0,
            force_z=1.0,
            world_width=40,
            world_height=40,
            world_depth=16,
        )
        assert agent.physics_body is not None
        assert agent.physics_body.vz > 0
        assert "move" in result

    def test_horizontal_move_3d(self):
        class FakeAgent:
            name = "Test"
            position = GridPosition(0, 0, 0)
            physics_body = None
            last_action = ""

            def update_needs(self, energy_delta, fatigue_delta):
                pass

        agent = FakeAgent()
        ContinuousMovement.apply_action(
            agent, 1.0, 0.0, world_width=40, world_height=40, world_depth=16
        )
        assert agent.physics_body.x > 0


class TestWorldStateVoxelHelpers:
    def test_block_at_returns_none_without_voxel_world(self):
        world = WorldState(
            width=10, height=10, tick=0, day_length=24, locations={}, resource_levels={}
        )
        assert world.block_at(GridPosition(0, 0, 0)) is None

    def test_harvest_block(self):
        vworld = VoxelWorld(seed=1)
        vworld.set_block(0, 5, 0, BlockType.WOOD)
        world = WorldState(
            width=64,
            height=64,
            tick=0,
            day_length=24,
            locations={},
            resource_levels={},
            voxel_world=vworld,
        )
        item = world.harvest_block(GridPosition(0, 5, 0))
        assert item == "wood"
        assert vworld.get_block(0, 5, 0) == BlockType.AIR

    def test_harvest_non_harvestable(self):
        vworld = VoxelWorld(seed=1)
        vworld.set_block(0, 5, 0, BlockType.AIR)
        world = WorldState(
            width=64,
            height=64,
            tick=0,
            day_length=24,
            locations={},
            resource_levels={},
            voxel_world=vworld,
        )
        assert world.harvest_block(GridPosition(0, 5, 0)) is None

    def test_is_solid(self):
        vworld = VoxelWorld(seed=1)
        vworld.set_block(0, 5, 0, BlockType.STONE)
        world = WorldState(
            width=64,
            height=64,
            tick=0,
            day_length=24,
            locations={},
            resource_levels={},
            voxel_world=vworld,
        )
        assert world.is_solid(GridPosition(0, 5, 0)) is True
        assert world.is_solid(GridPosition(0, 100, 0)) is False
