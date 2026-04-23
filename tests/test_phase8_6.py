from __future__ import annotations

import pytest

from village_sim.cognition.tool_affordances import (
    TOOL_PROPERTIES,
    AgentEquipment,
    EquipmentManager,
)
from village_sim.world.building import (
    STRUCTURE_BLUEPRINTS,
    BuildingEngine,
    PlacementValidator,
    BuiltStructure,
)
from village_sim.world.models import GridPosition
from village_sim.voxel import VoxelWorld, BlockType


# ---------------------------------------------------------------------------
# Tool Affordances
# ---------------------------------------------------------------------------


class TestAgentEquipment:
    def test_equip_pickaxe(self):
        eq = AgentEquipment("a1")
        assert eq.equip("main_hand", "iron_pickaxe") is True
        assert eq.main_hand == "iron_pickaxe"

    def test_equip_invalid_item(self):
        eq = AgentEquipment("a1")
        assert eq.equip("main_hand", "invalid_tool") is False

    def test_harvest_multiplier_effective(self):
        eq = AgentEquipment("a1")
        eq.equip("main_hand", "iron_pickaxe")
        assert eq.harvest_multiplier("stone") == 4.0

    def test_harvest_multiplier_ineffective(self):
        eq = AgentEquipment("a1")
        eq.equip("main_hand", "iron_pickaxe")
        assert eq.harvest_multiplier("wood") == 1.0

    def test_armor_equip_and_defense(self):
        eq = AgentEquipment("a1")
        eq.equip("helmet", "iron_helmet")
        eq.equip("chestplate", "iron_chestplate")
        assert eq.total_defense() == 8.0

    def test_durability_depletion(self):
        eq = AgentEquipment("a1")
        eq.equip("main_hand", "wood_pickaxe")
        max_dur = TOOL_PROPERTIES["wood_pickaxe"]["durability"]
        # Use until one durability remains
        for _ in range(max_dur - 1):
            result = eq.use_main_hand()
            assert result is None
        # Last use breaks it
        result = eq.use_main_hand()
        assert result == "wood_pickaxe"
        assert eq.main_hand is None

    def test_state_dict_roundtrip(self):
        eq = AgentEquipment("a1")
        eq.equip("main_hand", "stone_axe")
        eq.equip("helmet", "leather_helmet")
        state = eq.state_dict()
        eq2 = AgentEquipment("a1")
        eq2.load_state_dict(state)
        assert eq2.main_hand == "stone_axe"
        assert eq2.armor["helmet"] == "leather_helmet"


class TestEquipmentManager:
    def test_get_or_create(self):
        mgr = EquipmentManager()
        eq = mgr.get_or_create("a1")
        eq.equip("main_hand", "diamond_sword")
        eq2 = mgr.get_or_create("a1")
        assert eq2.main_hand == "diamond_sword"

    def test_remove(self):
        mgr = EquipmentManager()
        mgr.get_or_create("a1")
        mgr.remove("a1")
        assert "a1" not in mgr._equipments


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


class TestBuildingEngine:
    def test_detect_house(self):
        vworld = VoxelWorld(seed=1)
        # Build a simple house shape
        for x in range(3):
            for y in range(3):
                for z in range(3):
                    vworld.set_block(x, 5 + y, z, BlockType.WOOD)
        engine = BuildingEngine()
        structures = engine.detect_structures(
            vworld, "a1", GridPosition(1, 6, 1), radius=5
        )
        assert len(structures) > 0
        assert any(s.structure_type == "house" for s in structures)

    def test_effects_at_position(self):
        engine = BuildingEngine()
        engine.structures.append(
            BuiltStructure(
                structure_type="house",
                owner_id="a1",
                blocks={GridPosition(0, 0, 0)},
                center=GridPosition(0, 0, 0),
                effects={"fatigue_recovery": 0.5},
            )
        )
        effects = engine.effects_at(GridPosition(0, 0, 0))
        assert effects["fatigue_recovery"] == 0.5

    def test_no_effects_outside(self):
        engine = BuildingEngine()
        engine.structures.append(
            BuiltStructure(
                structure_type="house",
                owner_id="a1",
                blocks={GridPosition(0, 0, 0)},
                center=GridPosition(0, 0, 0),
                effects={"fatigue_recovery": 0.5},
            )
        )
        effects = engine.effects_at(GridPosition(10, 10, 10))
        assert effects == {}

    def test_structure_at(self):
        engine = BuildingEngine()
        s = BuiltStructure(
            structure_type="farm",
            owner_id="a1",
            blocks={GridPosition(1, 2, 3)},
            center=GridPosition(1, 2, 3),
        )
        engine.structures.append(s)
        found = engine.structure_at(GridPosition(1, 2, 3))
        assert found is not None
        assert found.structure_type == "farm"


class TestPlacementValidator:
    def test_can_place_within_reach(self):
        vworld = VoxelWorld(seed=1)
        val = PlacementValidator(vworld)
        inv = {"wood": 5}
        # Place far above terrain to avoid collision with existing blocks
        assert val.can_place(
            GridPosition(0, 50, 0),
            BlockType.WOOD,
            GridPosition(0, 49, 0),
            inv,
        )

    def test_cannot_place_too_far(self):
        vworld = VoxelWorld(seed=1)
        val = PlacementValidator(vworld)
        inv = {"wood": 5}
        assert not val.can_place(
            GridPosition(10, 10, 10),
            BlockType.WOOD,
            GridPosition(0, 5, 0),
            inv,
        )

    def test_place_consumes_inventory(self):
        vworld = VoxelWorld(seed=1)
        val = PlacementValidator(vworld)
        inv = {"wood": 5}
        success = val.place(
            GridPosition(0, 50, 0),
            BlockType.WOOD,
            GridPosition(0, 49, 0),
            inv,
        )
        assert success is True
        assert inv["wood"] == 4
        assert vworld.get_block(0, 50, 0) == BlockType.WOOD
