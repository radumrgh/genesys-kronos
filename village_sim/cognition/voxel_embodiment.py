from __future__ import annotations

from typing import Any, Dict, Optional

from village_sim.world.models import GridPosition, WorldState
from village_sim.voxel import VoxelWorld, BlockType, BLOCK_PROPERTIES
from village_sim.cognition.tool_affordances import AgentEquipment


class VoxelEmbodiment:
    """Connects agents to the voxel world for true 3D embodiment.

    Handles spawning on terrain surface, harvesting blocks with tool
    multipliers, and placing blocks from inventory.
    """

    def __init__(self, world_state: WorldState):
        self.world_state = world_state

    @property
    def voxel_world(self) -> Optional[VoxelWorld]:
        return self.world_state.voxel_world

    def spawn_on_terrain(self, x: int, z: int) -> GridPosition:
        """Find the highest solid block at (x, z) and return position on top."""
        vw = self.voxel_world
        if vw is None:
            return GridPosition(x, 0, z)
        # Search downward from a reasonable height
        for y in range(32, -1, -1):
            block = vw.get_block(x, y, z)
            if block != BlockType.AIR and BLOCK_PROPERTIES.get(block, {}).get(
                "solid", False
            ):
                return GridPosition(x, y + 1, z)
        return GridPosition(x, 0, z)

    def harvest_at(
        self,
        position: GridPosition,
        equipment: Optional[AgentEquipment] = None,
    ) -> tuple[Optional[str], float]:
        """Harvest the block at position. Returns (item_name, time_cost).

        Tool multipliers from AgentEquipment affect harvest speed.
        """
        vw = self.voxel_world
        if vw is None:
            return None, 0.0

        block = vw.get_block(position.x, position.y, position.z)
        if block is None or block == BlockType.AIR:
            return None, 0.0

        props = BLOCK_PROPERTIES.get(block, {})
        if not props.get("harvestable", False):
            return None, 0.0

        # Map block to item
        block_to_item = {
            BlockType.DIRT: "dirt",
            BlockType.STONE: "stone",
            BlockType.GRASS: "dirt",
            BlockType.WOOD: "wood",
            BlockType.LEAVES: "leaves",
            BlockType.SAND: "sand",
            BlockType.ORE_COAL: "coal",
            BlockType.ORE_IRON: "iron_ore",
            BlockType.CRAFTING_TABLE: "crafting_table",
            BlockType.FURNACE: "furnace",
            BlockType.TORCH: "torch",
            BlockType.GLASS: "glass",
            BlockType.BRICK: "brick",
            BlockType.WOOL: "wool",
            BlockType.CACTUS: "cactus",
            BlockType.LADDER: "ladder",
            BlockType.VINE: "vine",
            BlockType.REDSTONE_DUST: "redstone",
        }
        item = block_to_item.get(block)
        if item is None:
            return None, 0.0

        # Determine block category for tool multiplier
        category = _block_category(block)
        multiplier = 1.0
        if equipment is not None:
            multiplier = equipment.harvest_multiplier(category)
            # Consume tool durability
            equipment.use_main_hand()

        # Replace with AIR
        vw.set_block(position.x, position.y, position.z, BlockType.AIR)

        # Time cost is inverse of multiplier
        time_cost = 1.0 / max(0.1, multiplier)
        return item, time_cost

    def place_block(
        self,
        position: GridPosition,
        block: BlockType,
        inventory: Dict[str, int],
    ) -> bool:
        """Place a block if the position is AIR and agent has material."""
        vw = self.voxel_world
        if vw is None:
            return False

        existing = vw.get_block(position.x, position.y, position.z)
        if existing != BlockType.AIR:
            return False

        # Check inventory
        item_name = block.name.lower()
        if inventory.get(item_name, 0) < 1:
            return False

        vw.set_block(position.x, position.y, position.z, block)
        inventory[item_name] = inventory.get(item_name, 0) - 1
        if inventory[item_name] <= 0:
            del inventory[item_name]
        return True

    def get_surface_block(self, x: int, z: int) -> int:
        """Return y-coordinate of the highest solid block at (x, z)."""
        vw = self.voxel_world
        if vw is None:
            return 0
        for y in range(32, -1, -1):
            block = vw.get_block(x, y, z)
            if block != BlockType.AIR and BLOCK_PROPERTIES.get(block, {}).get(
                "solid", False
            ):
                return y
        return 0

    def is_footing_solid(self, position: GridPosition) -> bool:
        """Check if the block directly below is solid."""
        vw = self.voxel_world
        if vw is None:
            return True
        below = GridPosition(position.x, position.y - 1, position.z)
        block = vw.get_block(below.x, below.y, below.z)
        if block is None:
            return True
        return BLOCK_PROPERTIES.get(block, {}).get("solid", False)


def _block_category(block: BlockType) -> str:
    """Map block type to category for tool effectiveness."""
    if block in (
        BlockType.STONE,
        BlockType.ORE_COAL,
        BlockType.ORE_IRON,
        BlockType.FURNACE,
        BlockType.BRICK,
    ):
        return "stone"
    if block in (BlockType.WOOD, BlockType.CRAFTING_TABLE, BlockType.LADDER):
        return "wood"
    if block in (BlockType.DIRT, BlockType.GRASS, BlockType.SAND):
        return "dirt"
    if block == BlockType.LEAVES:
        return "leaves"
    return "hand"


__all__ = ["VoxelEmbodiment"]
