from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

import torch
import torch.nn as nn


class BlockType(Enum):
    AIR = auto()
    DIRT = auto()
    STONE = auto()
    GRASS = auto()
    WOOD = auto()
    LEAVES = auto()
    WATER = auto()
    SAND = auto()
    ORE_COAL = auto()
    ORE_IRON = auto()
    CRAFTING_TABLE = auto()
    FURNACE = auto()
    TORCH = auto()
    DOOR = auto()
    GLASS = auto()
    BRICK = auto()
    WOOL = auto()
    CACTUS = auto()
    FLOWER = auto()
    TALL_GRASS = auto()
    # Mobility blocks
    LADDER = auto()
    VINE = auto()
    # Redstone / automation
    REDSTONE_DUST = auto()
    REDSTONE_TORCH = auto()
    REPEATER = auto()
    COMPARATOR = auto()
    OBSERVER = auto()
    PISTON = auto()
    DISPENSER = auto()
    HOPPER = auto()
    LEVER = auto()
    BUTTON = auto()
    PRESSURE_PLATE = auto()


BLOCK_PROPERTIES = {
    BlockType.AIR: {
        "solid": False,
        "harvestable": False,
        "color": (0.0, 0.0, 0.0, 0.0),
    },
    BlockType.DIRT: {
        "solid": True,
        "harvestable": True,
        "color": (0.55, 0.27, 0.07, 1.0),
        "tool": "shovel",
    },
    BlockType.STONE: {
        "solid": True,
        "harvestable": True,
        "color": (0.5, 0.5, 0.5, 1.0),
        "tool": "pickaxe",
    },
    BlockType.GRASS: {
        "solid": True,
        "harvestable": True,
        "color": (0.3, 0.7, 0.2, 1.0),
        "tool": "shovel",
    },
    BlockType.WOOD: {
        "solid": True,
        "harvestable": True,
        "color": (0.6, 0.4, 0.2, 1.0),
        "tool": "axe",
    },
    BlockType.LEAVES: {
        "solid": False,
        "harvestable": True,
        "color": (0.2, 0.6, 0.1, 0.8),
        "tool": "hand",
    },
    BlockType.WATER: {
        "solid": False,
        "harvestable": False,
        "color": (0.2, 0.4, 0.9, 0.6),
    },
    BlockType.SAND: {
        "solid": True,
        "harvestable": True,
        "color": (0.9, 0.85, 0.5, 1.0),
        "tool": "shovel",
    },
    BlockType.ORE_COAL: {
        "solid": True,
        "harvestable": True,
        "color": (0.1, 0.1, 0.1, 1.0),
        "tool": "pickaxe",
    },
    BlockType.ORE_IRON: {
        "solid": True,
        "harvestable": True,
        "color": (0.7, 0.5, 0.4, 1.0),
        "tool": "pickaxe",
    },
    BlockType.CRAFTING_TABLE: {
        "solid": True,
        "harvestable": True,
        "color": (0.7, 0.5, 0.3, 1.0),
        "tool": "axe",
    },
    BlockType.FURNACE: {
        "solid": True,
        "harvestable": True,
        "color": (0.4, 0.4, 0.4, 1.0),
        "tool": "pickaxe",
    },
    BlockType.TORCH: {
        "solid": False,
        "harvestable": True,
        "color": (1.0, 0.9, 0.3, 0.9),
    },
    BlockType.DOOR: {
        "solid": True,
        "harvestable": True,
        "color": (0.6, 0.35, 0.15, 1.0),
        "tool": "axe",
    },
    BlockType.GLASS: {
        "solid": True,
        "harvestable": True,
        "color": (0.7, 0.85, 0.9, 0.4),
    },
    BlockType.BRICK: {
        "solid": True,
        "harvestable": True,
        "color": (0.65, 0.15, 0.1, 1.0),
        "tool": "pickaxe",
    },
    BlockType.WOOL: {
        "solid": True,
        "harvestable": True,
        "color": (0.9, 0.9, 0.95, 1.0),
        "tool": "shears",
    },
    BlockType.CACTUS: {
        "solid": True,
        "harvestable": True,
        "color": (0.2, 0.6, 0.2, 1.0),
        "tool": "hand",
    },
    BlockType.FLOWER: {
        "solid": False,
        "harvestable": True,
        "color": (0.9, 0.2, 0.7, 0.9),
    },
    BlockType.TALL_GRASS: {
        "solid": False,
        "harvestable": True,
        "color": (0.4, 0.7, 0.2, 0.7),
    },
    # Mobility
    BlockType.LADDER: {
        "solid": False,
        "harvestable": True,
        "color": (0.6, 0.4, 0.2, 1.0),
        "tool": "axe",
        "climbable": True,
    },
    BlockType.VINE: {
        "solid": False,
        "harvestable": True,
        "color": (0.2, 0.6, 0.1, 0.8),
        "tool": "shears",
        "climbable": True,
    },
    # Redstone
    BlockType.REDSTONE_DUST: {
        "solid": False,
        "harvestable": True,
        "color": (0.8, 0.1, 0.1, 0.9),
        "conducts_redstone": True,
    },
    BlockType.REDSTONE_TORCH: {
        "solid": False,
        "harvestable": True,
        "color": (0.9, 0.3, 0.1, 1.0),
        "redstone_source": True,
        "redstone_inverted": True,
    },
    BlockType.REPEATER: {
        "solid": True,
        "harvestable": True,
        "color": (0.6, 0.5, 0.4, 1.0),
        "redstone_delay": True,
    },
    BlockType.COMPARATOR: {
        "solid": True,
        "harvestable": True,
        "color": (0.5, 0.4, 0.3, 1.0),
        "redstone_compare": True,
    },
    BlockType.OBSERVER: {
        "solid": True,
        "harvestable": True,
        "color": (0.4, 0.4, 0.4, 1.0),
        "redstone_observer": True,
    },
    BlockType.PISTON: {
        "solid": True,
        "harvestable": True,
        "color": (0.5, 0.5, 0.5, 1.0),
        "tool": "pickaxe",
        "redstone_actuator": True,
    },
    BlockType.DISPENSER: {
        "solid": True,
        "harvestable": True,
        "color": (0.4, 0.4, 0.4, 1.0),
        "tool": "pickaxe",
        "redstone_actuator": True,
    },
    BlockType.HOPPER: {
        "solid": True,
        "harvestable": True,
        "color": (0.3, 0.3, 0.3, 1.0),
        "tool": "pickaxe",
        "redstone_hopper": True,
    },
    BlockType.LEVER: {
        "solid": False,
        "harvestable": True,
        "color": (0.6, 0.5, 0.3, 1.0),
        "redstone_source": True,
    },
    BlockType.BUTTON: {
        "solid": False,
        "harvestable": True,
        "color": (0.5, 0.5, 0.5, 1.0),
        "redstone_source": True,
        "redstone_pulse": True,
    },
    BlockType.PRESSURE_PLATE: {
        "solid": False,
        "harvestable": True,
        "color": (0.5, 0.4, 0.2, 1.0),
        "redstone_source": True,
        "redstone_pulse": True,
    },
}


@dataclass(frozen=True)
class VoxelPos:
    x: int
    y: int
    z: int

    def __add__(self, other):
        return VoxelPos(self.x + other.x, self.y + other.y, self.z + other.z)

    def neighbors(self):
        return [
            VoxelPos(self.x + 1, self.y, self.z),
            VoxelPos(self.x - 1, self.y, self.z),
            VoxelPos(self.x, self.y + 1, self.z),
            VoxelPos(self.x, self.y - 1, self.z),
            VoxelPos(self.x, self.y, self.z + 1),
            VoxelPos(self.x, self.y, self.z - 1),
        ]


class VoxelChunk:
    SIZE = 16

    def __init__(self, cx, cy, cz):
        self.cx = cx
        self.cy = cy
        self.cz = cz
        self.blocks = [BlockType.AIR] * (self.SIZE**3)
        self._modified = False

    def _idx(self, lx, ly, lz):
        return (ly * self.SIZE + lz) * self.SIZE + lx

    def get(self, lx, ly, lz):
        if not (0 <= lx < self.SIZE and 0 <= ly < self.SIZE and 0 <= lz < self.SIZE):
            return BlockType.AIR
        return self.blocks[self._idx(lx, ly, lz)]

    def set(self, lx, ly, lz, block):
        if 0 <= lx < self.SIZE and 0 <= ly < self.SIZE and 0 <= lz < self.SIZE:
            self.blocks[self._idx(lx, ly, lz)] = block
            self._modified = True


class VoxelWorld:
    def __init__(self, seed=42):
        self.seed = seed
        self.chunks = {}
        self.tick = 0
        self._generate_terrain()

    def _get_chunk(self, x, y, z):
        cx, cy, cz = x // VoxelChunk.SIZE, y // VoxelChunk.SIZE, z // VoxelChunk.SIZE
        key = (cx, cy, cz)
        if key not in self.chunks:
            self.chunks[key] = VoxelChunk(cx, cy, cz)
        return self.chunks[key]

    def get_block(self, x, y, z):
        chunk = self._get_chunk(x, y, z)
        return chunk.get(x % VoxelChunk.SIZE, y % VoxelChunk.SIZE, z % VoxelChunk.SIZE)

    def set_block(self, x, y, z, block):
        chunk = self._get_chunk(x, y, z)
        chunk.set(x % VoxelChunk.SIZE, y % VoxelChunk.SIZE, z % VoxelChunk.SIZE, block)

    def is_solid(self, x, y, z):
        block = self.get_block(x, y, z)
        return BLOCK_PROPERTIES[block]["solid"]

    def _generate_terrain(self):
        import random

        rng = random.Random(self.seed)
        world_size = 4
        chunk_size = VoxelChunk.SIZE

        for cx in range(-world_size, world_size):
            for cz in range(-world_size, world_size):
                base_height = 8 + rng.randint(-2, 2)
                for lx in range(chunk_size):
                    for lz in range(chunk_size):
                        x = cx * chunk_size + lx
                        z = cz * chunk_size + lz
                        for y in range(base_height):
                            if y == base_height - 1:
                                self.set_block(x, y, z, BlockType.GRASS)
                            elif y > base_height - 4:
                                self.set_block(x, y, z, BlockType.DIRT)
                            else:
                                self.set_block(x, y, z, BlockType.STONE)
                        if rng.random() < 0.05 and base_height > 5:
                            tree_x, tree_z = x, z
                            tree_base = base_height
                            for ty in range(tree_base, tree_base + 4):
                                self.set_block(tree_x, ty, tree_z, BlockType.WOOD)
                            self.set_block(
                                tree_x, tree_base + 4, tree_z, BlockType.LEAVES
                            )
                            self.set_block(
                                tree_x + 1, tree_base + 3, tree_z, BlockType.LEAVES
                            )
                            self.set_block(
                                tree_x - 1, tree_base + 3, tree_z, BlockType.LEAVES
                            )
                            self.set_block(
                                tree_x, tree_base + 3, tree_z + 1, BlockType.LEAVES
                            )
                            self.set_block(
                                tree_x, tree_base + 3, tree_z - 1, BlockType.LEAVES
                            )

    def raycast(self, origin, direction, max_distance=20.0):
        import math

        ox, oy, oz = origin
        dx, dy, dz = direction
        length = (dx * dx + dy * dy + dz * dz) ** 0.5
        if length == 0:
            return None
        dx, dy, dz = dx / length, dy / length, dz / length

        step = 0.1
        dist = 0.0
        prev_pos = VoxelPos(int(ox), int(oy), int(oz))

        while dist < max_distance:
            dist += step
            px = int(ox + dx * dist)
            py = int(oy + dy * dist)
            pz = int(oz + dz * dist)
            pos = VoxelPos(px, py, pz)

            if self.is_solid(px, py, pz):
                return pos, VoxelPos(px - prev_pos.x, py - prev_pos.y, pz - prev_pos.z)
            prev_pos = pos

        return None

    def get_local_blocks(self, center, radius=3):
        result = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    pos = VoxelPos(center.x + dx, center.y + dy, center.z + dz)
                    result.append((pos, self.get_block(pos.x, pos.y, pos.z)))
        return result


class FirstPersonPerception:
    RAYS_H = 8
    RAYS_V = 6
    FOV = 90.0

    def __init__(self, agent_id, seed=42):
        self.agent_id = agent_id
        self._encoder = nn.Sequential(
            nn.Linear(self.RAYS_H * self.RAYS_V * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
        )

    def perceive(self, world, position, yaw=0.0, pitch=0.0):
        import math

        features = []
        yaw_rad = math.radians(yaw)
        pitch_rad = math.radians(pitch)

        for i in range(self.RAYS_H):
            for j in range(self.RAYS_V):
                h_angle = yaw_rad + math.radians(
                    (i - self.RAYS_H / 2) * (self.FOV / self.RAYS_H)
                )
                v_angle = pitch_rad + math.radians(
                    (j - self.RAYS_V / 2) * (self.FOV / self.RAYS_V)
                )

                dx = math.cos(v_angle) * math.cos(h_angle)
                dy = math.sin(v_angle)
                dz = math.cos(v_angle) * math.sin(h_angle)

                result = world.raycast(position, (dx, dy, dz), max_distance=20.0)

                if result:
                    hit_pos, normal = result
                    block = world.get_block(hit_pos.x, hit_pos.y, hit_pos.z)
                    color = BLOCK_PROPERTIES[block]["color"]
                    dist = math.sqrt(
                        (hit_pos.x - position[0]) ** 2
                        + (hit_pos.y - position[1]) ** 2
                        + (hit_pos.z - position[2]) ** 2
                    )
                    features.extend([color[0], color[1], color[2], 1.0 - dist / 20.0])
                else:
                    features.extend([0.0, 0.0, 0.0, 0.0])

        vec = torch.tensor(features, dtype=torch.float32)
        with torch.no_grad():
            return self._encoder(vec)


__all__ = [
    "BlockType",
    "BLOCK_PROPERTIES",
    "VoxelPos",
    "VoxelChunk",
    "VoxelWorld",
    "FirstPersonPerception",
]
