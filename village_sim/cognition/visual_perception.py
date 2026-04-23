from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from village_sim.world.models import GridPosition, WorldState

# Terrain color map (RGB, 0-1) for rendering
TERRAIN_COLORS: dict[str, tuple[float, float, float]] = {
    "house": (0.6, 0.4, 0.2),
    "well": (0.2, 0.5, 0.8),
    "tavern": (0.8, 0.6, 0.2),
    "field": (0.4, 0.7, 0.3),
    "forest": (0.1, 0.5, 0.1),
    "quarry": (0.5, 0.5, 0.5),
    "meadow": (0.5, 0.8, 0.4),
    "archive": (0.7, 0.5, 0.3),
    "shrine": (0.9, 0.8, 0.5),
    "unknown": (0.3, 0.3, 0.3),
}

AGENT_COLOR_SELF = (1.0, 0.0, 0.0)
AGENT_COLOR_OTHER = (0.0, 0.0, 1.0)
STIMULUS_COLOR = (1.0, 1.0, 0.0)


class VisualRenderer:
    """Renders the world as a pixel tensor suitable for CNN consumption.

    Output: (channels, height, width) float32 tensor with values in [0, 1].
    Channels: [terrain_r, terrain_g, terrain_b, agents, stimuli, resources]
    """

    def __init__(self, world_width: int, world_height: int) -> None:
        self.world_width = world_width
        self.world_height = world_height

    def render(
        self,
        world: WorldState,
        viewer_agent_id: str | None = None,
        viewer_position: GridPosition | None = None,
    ) -> torch.Tensor:
        """Render the full world to a 6-channel image tensor.

        Args:
            world: the world state to render
            viewer_agent_id: if set, the viewer agent is highlighted
            viewer_position: position of the viewer agent
        """
        h, w = self.world_height, self.world_width
        # 6 channels: RGB terrain, agents, stimuli, resources
        img = torch.zeros(6, h, w, dtype=torch.float32)

        # Channel 0-2: terrain RGB
        for loc in world.locations.values():
            color = TERRAIN_COLORS.get(loc.kind.value, TERRAIN_COLORS["unknown"])
            for cell in loc.cells:
                if 0 <= cell.x < w and 0 <= cell.y < h:
                    img[0, cell.y, cell.x] = color[0]
                    img[1, cell.y, cell.x] = color[1]
                    img[2, cell.y, cell.x] = color[2]

        # Channel 3: agents (will be filled by render_agents)
        # Channel 4: stimuli
        for stim in world.active_stimuli:
            px, py = stim.position.x, stim.position.y
            if 0 <= px < w and 0 <= py < h:
                img[4, py, px] = min(1.0, stim.intensity)

        # Channel 5: resources (normalized)
        for loc_key, level in world.resource_levels.items():
            area = world.locations.get(loc_key)
            if area is None:
                continue
            val = min(1.0, level / 2.5)
            for cell in area.cells:
                if 0 <= cell.x < w and 0 <= cell.y < h:
                    img[5, cell.y, cell.x] = val

        return img

    def render_local_view(
        self,
        world: WorldState,
        center: GridPosition,
        size: int = 11,
        agents: list[Any] | None = None,
    ) -> torch.Tensor:
        """Render a size×size local view centered on an agent.

        Returns a 6-channel tensor of shape (6, size, size).
        """
        full = self.render(world)
        half = size // 2
        y0 = max(0, center.y - half)
        y1 = min(self.world_height, center.y + half + 1)
        x0 = max(0, center.x - half)
        x1 = min(self.world_width, center.x + half + 1)

        crop = full[:, y0:y1, x0:x1]

        # Pad if near edge
        pad_top = half - (center.y - y0)
        pad_bottom = half - (y1 - center.y - 1)
        pad_left = half - (center.x - x0)
        pad_right = half - (x1 - center.x - 1)

        if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
            crop = torch.nn.functional.pad(
                crop,
                (pad_left, pad_right, pad_top, pad_bottom),
                mode="constant",
                value=0.0,
            )

        # Overlay agents into channel 3
        if agents:
            for agent in agents:
                if not getattr(agent, "is_alive", True):
                    continue
                ax, ay = agent.position.x, agent.position.y
                # Relative to center
                rx = ax - center.x + half
                ry = ay - center.y + half
                if 0 <= rx < size and 0 <= ry < size:
                    if getattr(agent, "agent_id", None) == getattr(
                        agents[0] if agents else None, "agent_id", None
                    ):
                        crop[3, ry, rx] = 1.0  # self
                    else:
                        crop[3, ry, rx] = 0.6  # other

        return crop


class _VisualEncoder(nn.Module):
    """Small CNN that encodes a local visual patch to a feature vector."""

    def __init__(
        self, in_channels: int = 6, hidden: int = 32, out_dim: int = 64
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden, hidden * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden * 2, out_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VisualPerception:
    """Per-agent visual perception system using a CNN on rendered world views.

    Replaces (or augments) the symbolic SensoryField with a learned visual
    encoding that is trained end-to-end via the agent's experience.
    """

    def __init__(self, agent_id: str, view_size: int = 11, seed: int = 42) -> None:
        self.agent_id = agent_id
        self.view_size = view_size
        torch.manual_seed(seed)
        self.encoder = _VisualEncoder(in_channels=6, out_dim=64)
        self.optimizer = torch.optim.Adam(self.encoder.parameters(), lr=1e-3)
        self._step_count = 0

    def encode_view(
        self,
        world: WorldState,
        position: GridPosition,
        agents: list[Any] | None = None,
    ) -> torch.Tensor:
        """Render local view and return 64-dim feature vector."""
        renderer = VisualRenderer(world.width, world.height)
        view = renderer.render_local_view(
            world, position, size=self.view_size, agents=agents
        )
        # Add batch dimension
        view_batch = view.unsqueeze(0)
        self.encoder.eval()
        with torch.no_grad():
            features = self.encoder(view_batch).squeeze(0)
        return features

    def train_step(
        self,
        world: WorldState,
        position: GridPosition,
        target_outcome: torch.Tensor,
        agents: list[Any] | None = None,
    ) -> float | None:
        """Train the visual encoder to predict a target outcome from the view.

        target_outcome: tensor of shape (out_dim,) representing the observed
        consequence of being in this visual state.
        """
        renderer = VisualRenderer(world.width, world.height)
        view = renderer.render_local_view(
            world, position, size=self.view_size, agents=agents
        )
        view_batch = view.unsqueeze(0)

        self.encoder.train()
        pred = self.encoder(view_batch).squeeze(0)
        loss = nn.functional.mse_loss(pred, target_outcome)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._step_count += 1
        return float(loss.item())

    def state_dict(self) -> dict[str, Any]:
        return {
            "encoder": self.encoder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": self._step_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.encoder.load_state_dict(state["encoder"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._step_count = state.get("step_count", 0)


class VisualPerceptionManager:
    """Owns per-agent VisualPerception instances."""

    def __init__(self) -> None:
        self._perceptions: dict[str, VisualPerception] = {}

    def get_or_create(self, agent_id: str, seed: int = 42) -> VisualPerception:
        if agent_id not in self._perceptions:
            self._perceptions[agent_id] = VisualPerception(agent_id, seed=seed)
        return self._perceptions[agent_id]

    def get(self, agent_id: str) -> VisualPerception | None:
        return self._perceptions.get(agent_id)

    def remove(self, agent_id: str) -> None:
        self._perceptions.pop(agent_id, None)
