from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from village_sim.cognition.voxel_perception import VoxelCNN


class PredictionHead(nn.Module):
    """Predicts the next voxel volume from current features."""

    def __init__(
        self, feature_dim: int = 64, volume_size: int = 8, num_block_types: int = 32
    ):
        super().__init__()
        self.volume_size = volume_size
        self.num_block_types = num_block_types
        # Deconvolution to reconstruct volume
        self.fc = nn.Linear(feature_dim, 64)
        self.deconv1 = nn.ConvTranspose3d(1, 16, kernel_size=4, stride=2, padding=1)
        self.deconv2 = nn.ConvTranspose3d(
            16, num_block_types, kernel_size=4, stride=2, padding=1
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (batch, feature_dim)
        Returns:
            (batch, num_block_types, D, H, W) logits
        """
        x = F.relu(self.fc(features))
        x = x.view(x.size(0), 1, 4, 4, 4)
        x = F.relu(self.deconv1(x))
        x = self.deconv2(x)
        # Interpolate to exact volume size
        if x.shape[2:] != (self.volume_size, self.volume_size, self.volume_size):
            x = F.interpolate(
                x,
                size=(self.volume_size, self.volume_size, self.volume_size),
                mode="trilinear",
                align_corners=False,
            )
        return x


class ValueHead(nn.Module):
    """Estimates the value of a state for RL."""

    def __init__(self, feature_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(feature_dim, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(features))
        return self.fc2(x)


class AdaptiveVoxelCNN(nn.Module):
    """VoxelCNN with three heads: features, prediction, value."""

    def __init__(
        self,
        volume_size: int = 8,
        feature_dim: int = 64,
        num_block_types: int = 32,
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.volume_size = volume_size
        self.feature_dim = feature_dim

        # Shared backbone
        self.backbone = VoxelCNN(
            volume_size=volume_size,
            output_dim=feature_dim,
            seed=seed,
        )

        self.prediction_head = PredictionHead(feature_dim, volume_size, num_block_types)
        self.value_head = ValueHead(feature_dim)

    def forward_features(self, voxel_volume: torch.Tensor) -> torch.Tensor:
        """Extract features only."""
        return self.backbone(voxel_volume)

    def forward_prediction(self, voxel_volume: torch.Tensor) -> torch.Tensor:
        """Predict next volume."""
        features = self.forward_features(voxel_volume)
        return self.prediction_head(features)

    def forward_value(self, voxel_volume: torch.Tensor) -> torch.Tensor:
        """Estimate state value."""
        features = self.forward_features(voxel_volume)
        return self.value_head(features)

    def forward(self, voxel_volume: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Full forward pass."""
        features = self.forward_features(voxel_volume)
        return {
            "features": features,
            "prediction": self.prediction_head(features),
            "value": self.value_head(features),
        }


class PerceptionExperienceBuffer:
    """Ring buffer for voxel perception transitions."""

    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.buffer: deque = deque(maxlen=capacity)

    def push(
        self,
        voxel_volume: torch.Tensor,
        action: str,
        next_voxel_volume: torch.Tensor,
        reward: float,
        done: bool,
    ) -> None:
        self.buffer.append(
            (
                voxel_volume.detach().clone(),
                action,
                next_voxel_volume.detach().clone(),
                reward,
                done,
            )
        )

    def sample(self, batch_size: int = 32) -> Optional[Dict[str, Any]]:
        if len(self.buffer) < batch_size:
            return None
        indices = torch.randperm(len(self.buffer))[:batch_size]
        batch = [self.buffer[i] for i in indices.tolist()]

        voxels = torch.stack([b[0] for b in batch])
        actions = [b[1] for b in batch]
        next_voxels = torch.stack([b[2] for b in batch])
        rewards = torch.tensor([b[3] for b in batch], dtype=torch.float32)
        dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)

        return {
            "voxels": voxels,
            "actions": actions,
            "next_voxels": next_voxels,
            "rewards": rewards,
            "dones": dones,
        }

    def __len__(self) -> int:
        return len(self.buffer)

    def state_dict(self) -> dict:
        return {"capacity": self.capacity, "size": len(self.buffer)}

    def load_state_dict(self, state: dict) -> None:
        # Buffer contents are not persisted across sessions
        self.buffer.clear()


class OnlinePerceptionTrainer:
    """Trains AdaptiveVoxelCNN online with 3 losses:
    - Self-supervised prediction (next volume)
    - RL value prediction (TD error)
    - Contrastive (temporal coherence)
    """

    def __init__(
        self,
        model: AdaptiveVoxelCNN,
        lr: float = 1e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
    ):
        self.model = model
        # Create target model with identical architecture
        self.target_model = AdaptiveVoxelCNN(
            volume_size=model.volume_size,
            feature_dim=model.feature_dim,
            num_block_types=model.prediction_head.num_block_types,
            seed=42,
        )
        self.target_model.load_state_dict(model.state_dict())
        self.target_model.eval()

        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma
        self.tau = tau

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Run one SGD step on a batch. Returns loss dict."""
        voxels = batch["voxels"]
        next_voxels = batch["next_voxels"]
        rewards = batch["rewards"]
        dones = batch["dones"]

        # Forward pass
        out = self.model(voxels)
        pred_logits = out["prediction"]
        values = out["value"].squeeze(-1)

        with torch.no_grad():
            target_out = self.target_model(next_voxels)
            target_values = target_out["value"].squeeze(-1)

        # Loss 1: Self-supervised prediction (cross-entropy on block types)
        # Flatten spatial dims for cross-entropy
        pred_logits_flat = pred_logits.permute(0, 2, 3, 4, 1).reshape(
            -1, pred_logits.size(1)
        )
        target_flat = next_voxels.reshape(-1)
        prediction_loss = F.cross_entropy(pred_logits_flat, target_flat)

        # Loss 2: RL value (TD error)
        td_target = rewards + self.gamma * target_values * (1 - dones)
        value_loss = F.mse_loss(values, td_target)

        # Loss 3: Contrastive (temporal coherence)
        # Features of consecutive states should be similar
        features = out["features"]
        next_features = target_out["features"].detach()
        contrastive_loss = F.mse_loss(features, next_features)

        total_loss = prediction_loss + value_loss + 0.1 * contrastive_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        # Soft update target network
        self._soft_update_target()

        return {
            "prediction_loss": prediction_loss.item(),
            "value_loss": value_loss.item(),
            "contrastive_loss": contrastive_loss.item(),
            "total_loss": total_loss.item(),
        }

    def _soft_update_target(self) -> None:
        for param, target_param in zip(
            self.model.parameters(), self.target_model.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

    def state_dict(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "target_model": self.target_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.target_model.load_state_dict(state["target_model"])
        self.optimizer.load_state_dict(state["optimizer"])


__all__ = [
    "AdaptiveVoxelCNN",
    "PredictionHead",
    "ValueHead",
    "PerceptionExperienceBuffer",
    "OnlinePerceptionTrainer",
]
