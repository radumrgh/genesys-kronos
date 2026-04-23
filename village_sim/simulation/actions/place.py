from __future__ import annotations

from typing import TYPE_CHECKING

from village_sim.world.models import GridPosition
from village_sim.voxel import BlockType

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition import ActionProposal
    from village_sim.simulation.action_handler import ActionHandler


def handle_place(
    handler: ActionHandler, agent: AgentState, decision: ActionProposal
) -> str:
    """Place a voxel block from inventory at the agent's position or adjacent."""
    if handler.world.voxel_world is None:
        return f"{agent.name:<5} place       -> failure        | no voxel world"

    # Determine what to place from decision metadata
    block_name = decision.metadata.get("block", "wood")
    block_map = {
        "wood": BlockType.WOOD,
        "stone": BlockType.STONE,
        "dirt": BlockType.DIRT,
        "glass": BlockType.GLASS,
        "brick": BlockType.BRICK,
        "torch": BlockType.TORCH,
        "ladder": BlockType.LADDER,
        "redstone": BlockType.REDSTONE_DUST,
        "crafting_table": BlockType.CRAFTING_TABLE,
        "furnace": BlockType.FURNACE,
    }
    block = block_map.get(block_name, BlockType.WOOD)

    # Place at agent's current position (or one block in front)
    pos = agent.position
    from village_sim.cognition.voxel_embodiment import VoxelEmbodiment

    vox = VoxelEmbodiment(handler.world)
    success = vox.place_block(pos, block, agent.inventory)

    if success:
        agent.last_action = "place"
        return (
            f"{agent.name:<5} place       -> {block_name:<14} | "
            f"at ({pos.x},{pos.y},{pos.z})"
        )
    else:
        return (
            f"{agent.name:<5} place       -> failure        | "
            f"cannot place {block_name} at ({pos.x},{pos.y},{pos.z})"
        )
