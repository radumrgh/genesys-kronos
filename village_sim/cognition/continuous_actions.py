from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


class ContinuousActionSpace:
    """Continuous action space for agents using force vectors.

    Instead of discrete action types (move, eat, rest, ...), the agent
    outputs a continuous 2D force vector (fx, fy) plus an action selector
    that blends between:
    - locomotion (apply force and integrate physics)
    - interact (gather, eat, talk) at current position
    - rest (stop and recover)

    This is the Phase 6 upgrade that replaces the discrete action handler
    for agents with `use_continuous_movement = True`.
    """

    ACTION_DIM = 5  # [fx, fy, fz, interact_gate, rest_gate]

    def __init__(self, agent_id: str, seed: int = 42) -> None:
        self.agent_id = agent_id
        torch.manual_seed(seed)
        # Policy that maps state -> continuous action
        self.policy = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.ACTION_DIM),
            nn.Tanh(),  # outputs in [-1, 1]
        )
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=1e-3)
        self._step_count = 0

    def choose_action(self, state_vec: torch.Tensor) -> dict[str, Any]:
        """Given a state vector, return a continuous action dict.

        Returns:
            {
                "force_x": float,
                "force_y": float,
                "force_z": float,
                "interact": float,  # 0-1 probability
                "rest": float,       # 0-1 probability
            }
        """
        self.policy.eval()
        with torch.no_grad():
            action = self.policy(state_vec).numpy()

        fx, fy, fz, interact_gate, rest_gate = action

        # Normalize 3D force vector
        mag = math.sqrt(fx * fx + fy * fy + fz * fz)
        if mag > 1.0:
            fx /= mag
            fy /= mag
            fz /= mag

        return {
            "force_x": float(fx),
            "force_y": float(fy),
            "force_z": float(fz),
            "interact": _sigmoid(interact_gate),
            "rest": _sigmoid(rest_gate),
        }

    def train_step(
        self,
        state_vec: torch.Tensor,
        action_taken: torch.Tensor,
        reward: float,
    ) -> float:
        """Simple policy-gradient update."""
        self.policy.train()
        pred = self.policy(state_vec)
        # Maximize reward by minimizing negative log-likelihood
        loss = -reward * nn.functional.mse_loss(pred, action_taken)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._step_count += 1
        return float(loss.item())

    def state_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": self._step_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.policy.load_state_dict(state["policy"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._step_count = state.get("step_count", 0)


class ContinuousActionManager:
    def __init__(self) -> None:
        self._spaces: dict[str, ContinuousActionSpace] = {}

    def get_or_create(self, agent_id: str, seed: int = 42) -> ContinuousActionSpace:
        if agent_id not in self._spaces:
            self._spaces[agent_id] = ContinuousActionSpace(agent_id, seed=seed)
        return self._spaces[agent_id]

    def get(self, agent_id: str) -> ContinuousActionSpace | None:
        return self._spaces.get(agent_id)

    def remove(self, agent_id: str) -> None:
        self._spaces.pop(agent_id, None)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))
