from __future__ import annotations

import pytest

from village_sim.world.models import GridPosition, WorldState
from village_sim.world.physics import PhysicsBody
from village_sim.voxel import VoxelWorld, BlockType
from village_sim.cognition.voxel_embodiment import VoxelEmbodiment, _block_category
from village_sim.cognition.tool_affordances import AgentEquipment
from village_sim.cognition.mobility import MobilityEngine, ElytraEquipment
from village_sim.cognition.redstone_engine import RedstoneEngine, AutomationSystem


# ---------------------------------------------------------------------------
# Phase 10: True Embodiment
# ---------------------------------------------------------------------------


class TestVoxelEmbodiment:
    def test_spawn_on_terrain(self):
        vworld = VoxelWorld(seed=1)
        world = WorldState(
            width=64,
            height=64,
            tick=0,
            day_length=24,
            locations={},
            resource_levels={},
            voxel_world=vworld,
        )
        emb = VoxelEmbodiment(world)
        pos = emb.spawn_on_terrain(0, 0)
        # Should be above the solid ground
        assert pos.y >= 1
        # Position should be empty (AIR)
        assert vworld.get_block(pos.x, pos.y, pos.z) == BlockType.AIR
        # Block below should be solid
        assert vworld.is_solid(pos.x, pos.y - 1, pos.z)

    def test_harvest_at_dirt(self):
        vworld = VoxelWorld(seed=1)
        world = WorldState(
            width=64,
            height=64,
            tick=0,
            day_length=24,
            locations={},
            resource_levels={},
            voxel_world=vworld,
        )
        emb = VoxelEmbodiment(world)
        pos = GridPosition(0, 5, 0)  # Usually dirt in default terrain
        item, cost = emb.harvest_at(pos)
        assert item is not None
        assert vworld.get_block(pos.x, pos.y, pos.z) == BlockType.AIR

    def test_harvest_at_air_returns_none(self):
        vworld = VoxelWorld(seed=1)
        world = WorldState(
            width=64,
            height=64,
            tick=0,
            day_length=24,
            locations={},
            resource_levels={},
            voxel_world=vworld,
        )
        emb = VoxelEmbodiment(world)
        pos = GridPosition(0, 50, 0)
        item, cost = emb.harvest_at(pos)
        assert item is None

    def test_harvest_with_pickaxe_multiplier(self):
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
        emb = VoxelEmbodiment(world)
        eq = AgentEquipment("a1")
        eq.equip("main_hand", "iron_pickaxe")
        item, cost = emb.harvest_at(GridPosition(0, 5, 0), eq)
        assert item == "stone"
        # Cost should be lower with better tool
        assert cost < 1.0

    def test_place_block(self):
        vworld = VoxelWorld(seed=1)
        world = WorldState(
            width=64,
            height=64,
            tick=0,
            day_length=24,
            locations={},
            resource_levels={},
            voxel_world=vworld,
        )
        emb = VoxelEmbodiment(world)
        inv = {"wood": 5}
        success = emb.place_block(GridPosition(0, 50, 0), BlockType.WOOD, inv)
        assert success is True
        assert vworld.get_block(0, 50, 0) == BlockType.WOOD
        assert inv["wood"] == 4

    def test_place_block_no_inventory(self):
        vworld = VoxelWorld(seed=1)
        world = WorldState(
            width=64,
            height=64,
            tick=0,
            day_length=24,
            locations={},
            resource_levels={},
            voxel_world=vworld,
        )
        emb = VoxelEmbodiment(world)
        inv = {}
        success = emb.place_block(GridPosition(0, 50, 0), BlockType.WOOD, inv)
        assert success is False

    def test_place_block_occupied(self):
        vworld = VoxelWorld(seed=1)
        vworld.set_block(0, 50, 0, BlockType.STONE)
        world = WorldState(
            width=64,
            height=64,
            tick=0,
            day_length=24,
            locations={},
            resource_levels={},
            voxel_world=vworld,
        )
        emb = VoxelEmbodiment(world)
        inv = {"wood": 5}
        success = emb.place_block(GridPosition(0, 50, 0), BlockType.WOOD, inv)
        assert success is False

    def test_is_footing_solid(self):
        vworld = VoxelWorld(seed=1)
        world = WorldState(
            width=64,
            height=64,
            tick=0,
            day_length=24,
            locations={},
            resource_levels={},
            voxel_world=vworld,
        )
        emb = VoxelEmbodiment(world)
        # On terrain, there should be solid ground below
        pos = emb.spawn_on_terrain(0, 0)
        assert emb.is_footing_solid(pos)

    def test_block_category(self):
        assert _block_category(BlockType.STONE) == "stone"
        assert _block_category(BlockType.WOOD) == "wood"
        assert _block_category(BlockType.DIRT) == "dirt"
        assert _block_category(BlockType.LEAVES) == "leaves"


# ---------------------------------------------------------------------------
# Phase 10.5: Advanced Mobility
# ---------------------------------------------------------------------------


class TestMobilityEngine:
    def test_swimming_buoyancy(self):
        vworld = VoxelWorld(seed=1)
        vworld.set_block(0, 5, 0, BlockType.WATER)
        vworld.set_block(0, 6, 0, BlockType.WATER)
        engine = MobilityEngine(vworld)
        body = PhysicsBody(x=0, y=5.5, z=0)
        body.vz = -1.0  # Falling
        engine.update_physics(body, 0, 0, 0, 40, 40, 16)
        # Buoyancy should counteract gravity
        assert body.vz > -1.0

    def test_climbing_adjacent_to_ladder(self):
        vworld = VoxelWorld(seed=1)
        vworld.set_block(1, 5, 0, BlockType.LADDER)
        engine = MobilityEngine(vworld)
        body = PhysicsBody(x=0, y=5, z=0)
        body.vz = 0.0
        engine.update_physics(body, 0, 0, 1.0, 40, 40, 16)
        # Climbing with positive force_z should set upward velocity
        assert body.vz > 0

    def test_elytra_glide(self):
        engine = MobilityEngine(None)
        body = PhysicsBody(x=0, y=10, z=0)
        body.vz = -2.0
        body.vx = 1.0
        engine.update_physics(
            body, 0, 0, 0, 40, 40, 16, has_elytra=True, elytra_deployed=True
        )
        # Glide gravity should be much less than normal
        assert body.vz > -2.0 + engine.ELYTRA_GLIDE_GRAVITY * 2

    def test_can_deploy_elytra_when_falling(self):
        engine = MobilityEngine(None)
        body = PhysicsBody(x=0, y=10, z=5.0)
        body.vz = -1.0
        assert engine.can_deploy_elytra(body)

    def test_cannot_deploy_elytra_on_ground(self):
        engine = MobilityEngine(None)
        body = PhysicsBody(x=0, y=0, z=0)
        body.vz = 0.0
        assert not engine.can_deploy_elytra(body)


class TestElytraEquipment:
    def test_equip(self):
        el = ElytraEquipment()
        el.equip()
        assert el.has_elytra
        assert el.durability == el.max_durability

    def test_durability_depletion(self):
        el = ElytraEquipment()
        el.equip()
        el.deployed = True
        # Use until one tick before breaking
        for _ in range(el.max_durability - 1):
            broke = el.tick()
            assert not broke
        # Final tick breaks it
        assert el.tick()
        assert not el.has_elytra

    def test_state_dict(self):
        el = ElytraEquipment()
        el.equip()
        el.deployed = True
        state = el.state_dict()
        el2 = ElytraEquipment()
        el2.load_state_dict(state)
        assert el2.has_elytra
        assert el2.deployed


# ---------------------------------------------------------------------------
# Phase 11: Redstone Logic
# ---------------------------------------------------------------------------


class TestRedstoneEngine:
    def test_torch_inverts(self):
        vworld = VoxelWorld(seed=1)
        engine = RedstoneEngine(vworld)
        # Place a torch - should be ON when no input
        pos = GridPosition(0, 5, 0)
        vworld.set_block(pos.x, pos.y, pos.z, BlockType.REDSTONE_TORCH)
        engine.tick()
        assert engine.get_power(pos) == engine.MAX_POWER

    def test_dust_conducts_with_decay(self):
        vworld = VoxelWorld(seed=1)
        engine = RedstoneEngine(vworld)
        # Place a lever (source) adjacent to dust
        src = GridPosition(0, 5, 0)
        dst = GridPosition(1, 5, 0)
        vworld.set_block(src.x, src.y, src.z, BlockType.LEVER)
        vworld.set_block(dst.x, dst.y, dst.z, BlockType.REDSTONE_DUST)
        # Tick twice: first to establish source power, second to propagate
        engine.tick()
        engine.tick()
        # Source has max power
        assert engine.get_power(src) == engine.MAX_POWER
        # Dust should have max-1 after propagation
        assert engine.get_power(dst) == engine.MAX_POWER - 1

    def test_observer_fires_on_neighbor_change(self):
        vworld = VoxelWorld(seed=1)
        engine = RedstoneEngine(vworld)
        obs = GridPosition(0, 5, 0)
        neighbor = GridPosition(1, 5, 0)
        vworld.set_block(obs.x, obs.y, obs.z, BlockType.OBSERVER)
        vworld.set_block(neighbor.x, neighbor.y, neighbor.z, BlockType.REDSTONE_DUST)
        # First tick establishes baseline
        engine.tick()
        # Manually set neighbor power to simulate a change
        engine.set_power(neighbor, 15)
        # Second tick: observer should detect the change in _prev_power vs _power
        engine.tick()
        # The observer should fire because neighbor power changed
        assert engine.get_power(obs) == engine.MAX_POWER

    def test_clear(self):
        vworld = VoxelWorld(seed=1)
        engine = RedstoneEngine(vworld)
        engine.set_power(GridPosition(0, 0, 0), 10)
        engine.clear()
        assert engine.get_power(GridPosition(0, 0, 0)) == 0


class TestAutomationSystem:
    def test_hopper_transfer(self):
        vworld = VoxelWorld(seed=1)
        redstone = RedstoneEngine(vworld)
        auto = AutomationSystem(vworld, redstone)

        hopper_pos = GridPosition(0, 5, 0)
        chest_pos = GridPosition(0, 4, 0)
        vworld.set_block(hopper_pos.x, hopper_pos.y, hopper_pos.z, BlockType.HOPPER)

        auto.register_inventory(hopper_pos, {"wood": 5})
        auto.register_inventory(chest_pos, {})

        logs = auto.tick_hoppers()
        assert len(logs) > 0
        assert auto.get_inventory(chest_pos).get("wood", 0) == 1

    def test_hopper_locked_when_powered(self):
        vworld = VoxelWorld(seed=1)
        redstone = RedstoneEngine(vworld)
        auto = AutomationSystem(vworld, redstone)

        hopper_pos = GridPosition(0, 5, 0)
        vworld.set_block(hopper_pos.x, hopper_pos.y, hopper_pos.z, BlockType.HOPPER)
        auto.register_inventory(hopper_pos, {"wood": 5})

        # Power the hopper
        redstone.set_power(hopper_pos, 15)
        logs = auto.tick_hoppers()
        assert len(logs) == 0  # No transfer because locked

    def test_dispenser_fires(self):
        vworld = VoxelWorld(seed=1)
        redstone = RedstoneEngine(vworld)
        auto = AutomationSystem(vworld, redstone)

        disp_pos = GridPosition(0, 5, 0)
        vworld.set_block(disp_pos.x, disp_pos.y, disp_pos.z, BlockType.DISPENSER)
        auto.register_inventory(disp_pos, {"arrow": 3})

        # Power the dispenser
        redstone.set_power(disp_pos, 15)
        logs = auto.tick_dispensers()
        assert len(logs) > 0
        assert auto.get_inventory(disp_pos).get("arrow", 0) == 2
