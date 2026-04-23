from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from village_sim.voxel import VoxelWorld, BlockType, BLOCK_PROPERTIES
from village_sim.world.models import GridPosition


# Embedding table for block types (learned or fixed)
# We'll use a simple learned embedding for each block type
_BLOCK_TYPE_COUNT = len(BlockType)
_BLOCK_EMBEDDING_DIM = 4


class VoxelCNN(nn.Module):
    """3D Convolutional Neural Network for voxel perception.

    Processes a local 3D volume of blocks (e.g., 8³) and produces
    a compact feature vector representing the agent's 3D surroundings.

    Architecture:
    - Input: (batch, channels, D, H, W) where channels = block embedding dim
    - Conv3D(32) + ReLU + MaxPool3D(2)
    - Conv3D(64) + ReLU + MaxPool3D(2)
    - Flatten + Linear(128) + ReLU
    - Linear(output_dim)
    """

    def __init__(
        self,
        volume_size: int = 8,
        output_dim: int = 64,
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)

        self.volume_size = volume_size
        self.output_dim = output_dim

        # Block type embedding (learnable)
        self.block_embedding = nn.Embedding(_BLOCK_TYPE_COUNT, _BLOCK_EMBEDDING_DIM)

        # 3D CNN layers
        self.conv1 = nn.Conv3d(_BLOCK_EMBEDDING_DIM, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool3d(2)

        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool3d(2)

        # Compute flattened size after conv + pool
        # After 2 pools of 2x, volume_size / 4
        flattened_size = 64 * (volume_size // 4) ** 3

        self.fc1 = nn.Linear(flattened_size, 128)
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, voxel_volume: torch.Tensor) -> torch.Tensor:
        """
        Args:
            voxel_volume: (batch, D, H, W) with integer block type indices
        Returns:
            (batch, output_dim) feature vector
        """
        # Embed block types: (batch, D, H, W) -> (batch, D, H, W, emb_dim)
        x = self.block_embedding(voxel_volume)
        # Permute to (batch, emb_dim, D, H, W)
        x = x.permute(0, 4, 1, 2, 3)

        # Conv + Pool
        x = F.relu(self.conv1(x))
        x = self.pool1(x)

        x = F.relu(self.conv2(x))
        x = self.pool2(x)

        # Flatten
        x = x.reshape(x.size(0), -1)

        # FC layers
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


class VoxelPerception:
    """High-level voxel perception system.

    Extracts a local 3D volume around an agent, runs it through VoxelCNN,
    and returns a feature vector for decision-making.
    """

    def __init__(
        self,
        voxel_world: VoxelWorld,
        volume_size: int = 8,
        output_dim: int = 64,
        seed: int = 42,
    ):
        self.voxel_world = voxel_world
        self.volume_size = volume_size
        self.half_size = volume_size // 2
        self.cnn = VoxelCNN(volume_size=volume_size, output_dim=output_dim, seed=seed)
        self.cnn.eval()

    def perceive(self, position: GridPosition) -> torch.Tensor:
        """Extract and process a local 3D volume around position.

        Returns a (output_dim,) feature tensor.
        """
        volume = self._extract_volume(position)
        with torch.no_grad():
            features = self.cnn(volume.unsqueeze(0))
        return features.squeeze(0)

    def _extract_volume(self, center: GridPosition) -> torch.Tensor:
        """Extract a D×H×W volume of block type indices around center."""
        hs = self.half_size
        volume = torch.zeros(
            self.volume_size,
            self.volume_size,
            self.volume_size,
            dtype=torch.long,
        )

        for dx in range(-hs, hs):
            for dy in range(-hs, hs):
                for dz in range(-hs, hs):
                    x = center.x + dx
                    y = center.y + dy
                    z = center.z + dz
                    block = self.voxel_world.get_block(x, y, z)
                    if block is None:
                        block = BlockType.AIR
                    # Map BlockType enum to integer index
                    idx = block.value - 1  # Enum values start at 1
                    vol_x = dx + hs
                    vol_y = dy + hs
                    vol_z = dz + hs
                    volume[vol_x, vol_y, vol_z] = idx

        return volume

    def state_dict(self) -> dict[str, Any]:
        return {
            "cnn": self.cnn.state_dict(),
            "volume_size": self.volume_size,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cnn.load_state_dict(state["cnn"])
        self.volume_size = state.get("volume_size", self.volume_size)


class VoxelPerceptionManager:
    """Manages per-agent VoxelPerception instances."""

    def __init__(self):
        self._perceptions: Dict[str, VoxelPerception] = {}

    def get_or_create(
        self,
        agent_id: str,
        voxel_world: VoxelWorld,
        volume_size: int = 8,
        output_dim: int = 64,
        seed: int = 42,
    ) -> VoxelPerception:
        if agent_id not in self._perceptions:
            self._perceptions[agent_id] = VoxelPerception(
                voxel_world=voxel_world,
                volume_size=volume_size,
                output_dim=output_dim,
                seed=seed,
            )
        return self._perceptions[agent_id]

    def get(self, agent_id: str) -> Optional[VoxelPerception]:
        return self._perceptions.get(agent_id)

    def remove(self, agent_id: str) -> None:
        self._perceptions.pop(agent_id, None)

    def state_dict(self) -> Dict[str, Any]:
        return {aid: p.state_dict() for aid, p in self._perceptions.items()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        # Best-effort: can't reconstruct without voxel_world reference
        pass


__all__ = [
    "VoxelCNN",
    "VoxelPerception",
    "VoxelPerceptionManager",
]
