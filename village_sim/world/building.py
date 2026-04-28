from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from village_sim.world.models import GridPosition
from village_sim.voxel import BlockType, VoxelWorld


@dataclass
class StructureBlueprint:
    """Blueprint for a buildable structure."""

    name: str
    min_blocks: int
    required_block_types: List[BlockType]
    optional_block_types: List[BlockType] = field(default_factory=list)
    max_volume: int = 1000


# Structure definitions
STRUCTURE_BLUEPRINTS = {
    "house": StructureBlueprint(
        name="house",
        min_blocks=20,
        required_block_types=[BlockType.WOOD, BlockType.STONE, BlockType.BRICK],
        optional_block_types=[BlockType.DOOR, BlockType.GLASS],
    ),
    "farm": StructureBlueprint(
        name="farm",
        min_blocks=10,
        required_block_types=[BlockType.DIRT, BlockType.GRASS],
        optional_block_types=[BlockType.WATER, BlockType.WOOD],
    ),
    "furnace_room": StructureBlueprint(
        name="furnace_room",
        min_blocks=8,
        required_block_types=[BlockType.STONE, BlockType.FURNACE],
    ),
    "crafting_room": StructureBlueprint(
        name="crafting_room",
        min_blocks=8,
        required_block_types=[BlockType.WOOD, BlockType.CRAFTING_TABLE],
    ),
    "tower": StructureBlueprint(
        name="tower",
        min_blocks=30,
        required_block_types=[BlockType.STONE, BlockType.BRICK],
        optional_block_types=[BlockType.TORCH],
    ),
}


@dataclass
class BuiltStructure:
    """An instance of a built structure in the world."""

    structure_type: str
    owner_id: str
    blocks: Set[GridPosition] = field(default_factory=set)
    center: GridPosition = field(default_factory=lambda: GridPosition(0, 0, 0))
    effects: Dict[str, float] = field(default_factory=dict)

    def contains(self, position: GridPosition) -> bool:
        return position in self.blocks

    def volume(self) -> int:
        return len(self.blocks)


class BuildingEngine:
    """Engine that detects and manages built structures in the voxel world."""

    def __init__(self):
        self.structures: List[BuiltStructure] = []
        self._agent_structures: Dict[str, List[BuiltStructure]] = {}

    def detect_structures(
        self,
        voxel_world: VoxelWorld,
        owner_id: str,
        search_center: GridPosition,
        radius: int = 10,
    ) -> List[BuiltStructure]:
        """Scan an area for connected blocks that match known structure types."""
        found = []
        # Simple detection: count block types in a region
        local_blocks = voxel_world.get_local_blocks(search_center, radius=radius)

        for blueprint in STRUCTURE_BLUEPRINTS.values():
            matching = self._match_blueprint(local_blocks, blueprint, owner_id)
            if matching:
                found.extend(matching)

        # Register found structures
        for s in found:
            self._register(s)

        return found

    def _match_blueprint(
        self,
        local_blocks: List[Tuple[GridPosition, BlockType]],
        blueprint: StructureBlueprint,
        owner_id: str,
    ) -> List[BuiltStructure]:
        """Check if local blocks match a blueprint."""
        # Count required blocks
        required_count = 0
        positions: Set[GridPosition] = set()

        for pos, block in local_blocks:
            if isinstance(pos, tuple):
                pos = GridPosition(*pos)
            if block in blueprint.required_block_types:
                required_count += 1
                positions.add(pos)

        if required_count < blueprint.min_blocks:
            return []

        # Compute center
        if positions:
            cx = round(sum(p.x for p in positions) / len(positions))
            cy = round(sum(p.y for p in positions) / len(positions))
            cz = round(sum(p.z for p in positions) / len(positions))
            center = GridPosition(cx, cy, cz)
        else:
            center = GridPosition(0, 0, 0)

        structure = BuiltStructure(
            structure_type=blueprint.name,
            owner_id=owner_id,
            blocks=positions,
            center=center,
            effects=self._structure_effects(blueprint.name),
        )
        return [structure]

    def _structure_effects(self, structure_type: str) -> Dict[str, float]:
        """Return the gameplay effects of a structure type."""
        effects = {
            "house": {
                "fatigue_recovery": 0.5,  # 50% faster fatigue recovery when inside
                "fear_reduction": 0.3,
            },
            "farm": {
                "food_generation": 0.02,  # food per tick when near
            },
            "furnace_room": {
                "smelting_speed": 2.0,
            },
            "crafting_room": {
                "crafting_bonus": 1.2,  # 20% more output
            },
            "tower": {
                "vision_range": 2.0,  # see further
            },
        }
        return effects.get(structure_type, {})

    def _register(self, structure: BuiltStructure) -> None:
        self.structures.append(structure)
        self._agent_structures.setdefault(structure.owner_id, []).append(structure)

    def structures_for(self, agent_id: str) -> List[BuiltStructure]:
        return list(self._agent_structures.get(agent_id, []))

    def structure_at(self, position: GridPosition) -> Optional[BuiltStructure]:
        for s in self.structures:
            if s.contains(position):
                return s
        return None

    def effects_at(self, position: GridPosition) -> Dict[str, float]:
        """Return combined effects of all structures containing this position."""
        combined: Dict[str, float] = {}
        for s in self.structures:
            if s.contains(position):
                for key, value in s.effects.items():
                    combined[key] = combined.get(key, 0.0) + value
        return combined

    def clear(self) -> None:
        self.structures.clear()
        self._agent_structures.clear()


class PlacementValidator:
    """Validates whether an agent can place a block at a given position."""

    def __init__(self, voxel_world: VoxelWorld):
        self.voxel_world = voxel_world

    def can_place(
        self,
        position: GridPosition,
        block: BlockType,
        agent_position: GridPosition,
        inventory: Dict[str, int],
    ) -> bool:
        """Check if placement is valid."""
        # Must be within reach (Manhattan distance <= 2)
        if position.distance_to(agent_position) > 2:
            return False
        # Must place on empty space or replace non-solid
        existing = self.voxel_world.get_block(position.x, position.y, position.z)
        if existing != BlockType.AIR and self.voxel_world.is_solid(
            position.x, position.y, position.z
        ):
            return False
        # Must have block in inventory
        block_name = block.name.lower()
        if inventory.get(block_name, 0) < 1:
            return False
        return True

    def place(
        self,
        position: GridPosition,
        block: BlockType,
        agent_position: GridPosition,
        inventory: Dict[str, int],
    ) -> bool:
        """Place a block if valid. Returns True on success."""
        if not self.can_place(position, block, agent_position, inventory):
            return False
        self.voxel_world.set_block(position.x, position.y, position.z, block)
        block_name = block.name.lower()
        inventory[block_name] = inventory.get(block_name, 0) - 1
        if inventory[block_name] <= 0:
            del inventory[block_name]
        return True


__all__ = [
    "StructureBlueprint",
    "STRUCTURE_BLUEPRINTS",
    "BuiltStructure",
    "BuildingEngine",
    "PlacementValidator",
]
