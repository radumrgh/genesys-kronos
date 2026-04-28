from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

from village_sim.simulation.constants import _clamp

ACTION_TYPES = [
    "move",
    "eat",
    "rest",
    "talk",
    "investigate",
    "gather",
    "trade",
    "reproduce",
    "write",
    "read",
    "tax",
    "enforce",
    "welfare",
    "craft",
    "build",
    "experiment",
    "rest_action",
]

LOCATION_TYPES = [
    "house",
    "well",
    "tavern",
    "field",
    "forest",
    "quarry",
    "meadow",
    "archive",
    "shrine",
    "unknown",
]

STATE_FEATURES = [
    "hunger",
    "fatigue",
    "energy",
    "health",
    "fear",
    "calm",
    "curiosity",
    "age_norm",
    "is_night",
]

PREDICTED_DELTAS = [
    "delta_hunger",
    "delta_energy",
    "delta_fatigue",
    "delta_health",
    "delta_fear",
    "delta_calm",
    "delta_curiosity",
]


class _ForwardMLP(nn.Module):
    """Small MLP for predicting next-state deltas."""

    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, len(PREDICTED_DELTAS)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuralForwardModel:
    """Per-agent neural forward model trained online.

    Predicts state deltas given (state, action, location) for the most
    relevant biological variables.  Kept lightweight so it runs inside the
    simulation loop without GPU requirements.
    """

    LEARNING_RATE = 1e-3
    BATCH_SIZE = 32
    WARMUP_STEPS = 10
    MAX_REPLAY = 512
    PREDICTION_DECAY = 0.99

    def __init__(self, agent_id: str, seed: int = 42) -> None:
        self.agent_id = agent_id
        self._rng_seed = seed
        torch.manual_seed(seed)

        self._action_to_idx = {a: i for i, a in enumerate(ACTION_TYPES)}
        self._loc_to_idx = {loc: i for i, loc in enumerate(LOCATION_TYPES)}
        self._input_dim = len(STATE_FEATURES) + len(ACTION_TYPES) + len(LOCATION_TYPES)

        self.model = _ForwardMLP(self._input_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.LEARNING_RATE)
        self.criterion = nn.MSELoss()

        self._replay_buffer: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._step_count = 0
        self._running_loss: float | None = None
        self._last_prediction_error = 0.0

    def _encode_state(
        self,
        state: dict[str, float],
        action_type: str,
        location: str,
    ) -> torch.Tensor:
        """Build a feature vector from state, action, and location."""
        action_onehot = [0.0] * len(ACTION_TYPES)
        action_idx = self._action_to_idx.get(
            action_type, self._action_to_idx.get("rest", 0)
        )
        action_onehot[action_idx] = 1.0

        loc_onehot = [0.0] * len(LOCATION_TYPES)
        loc_idx = self._loc_to_idx.get(location, len(LOCATION_TYPES) - 1)
        loc_onehot[loc_idx] = 1.0

        features = [
            state.get("hunger", 0.0),
            state.get("fatigue", 0.0),
            state.get("energy", 0.0),
            state.get("health", 0.0),
            state.get("fear", 0.0),
            state.get("calm", 0.0),
            state.get("curiosity", 0.0),
            _clamp(state.get("age", 0) / 1000.0),
            float(state.get("is_night", False)),
        ]

        vec = features + action_onehot + loc_onehot
        return torch.tensor(vec, dtype=torch.float32)

    def _compute_deltas(
        self, before: dict[str, float], after: dict[str, float]
    ) -> torch.Tensor:
        """Compute target delta vector."""
        return torch.tensor(
            [
                after["hunger"] - before["hunger"],
                after["energy"] - before["energy"],
                after["fatigue"] - before["fatigue"],
                after["health"] - before["health"],
                after["fear"] - before["fear"],
                after["calm"] - before["calm"],
                after["curiosity"] - before["curiosity"],
            ],
            dtype=torch.float32,
        )

    def predict(
        self,
        state: dict[str, float],
        action_type: str,
        location: str,
    ) -> dict[str, float]:
        """Predict next-state deltas.  Returns a dict keyed by delta names."""
        self.model.eval()
        with torch.no_grad():
            x = self._encode_state(state, action_type, location).unsqueeze(0)
            y = self.model(x).squeeze(0)
        return {name: float(y[i]) for i, name in enumerate(PREDICTED_DELTAS)}

    def record_experience(
        self,
        before: dict[str, float],
        after: dict[str, float],
        action_type: str,
        location: str,
    ) -> None:
        """Store a transition for later training."""
        x = self._encode_state(before, action_type, location)
        y = self._compute_deltas(before, after)
        self._replay_buffer.append((x, y))
        if len(self._replay_buffer) > self.MAX_REPLAY:
            self._replay_buffer.pop(0)

    def train_step(self) -> float | None:
        """Run one mini-batch gradient step.  Returns loss or None if not warm."""
        if len(self._replay_buffer) < self.WARMUP_STEPS:
            return None

        self.model.train()

        # Sample a mini-batch uniformly
        n = min(self.BATCH_SIZE, len(self._replay_buffer))
        # Deterministic sampling for reproducibility in tests
        batch = self._replay_buffer[-n:]

        xs = torch.stack([b[0] for b in batch])
        ys = torch.stack([b[1] for b in batch])

        self.optimizer.zero_grad()
        pred = self.model(xs)
        loss = self.criterion(pred, ys)
        loss.backward()
        self.optimizer.step()

        loss_val = float(loss.item())
        if self._running_loss is None:
            self._running_loss = loss_val
        else:
            self._running_loss = (
                self._running_loss * self.PREDICTION_DECAY
                + loss_val * (1 - self.PREDICTION_DECAY)
            )

        self._step_count += 1
        self._last_prediction_error = loss_val
        return loss_val

    @property
    def is_warm(self) -> bool:
        return len(self._replay_buffer) >= self.WARMUP_STEPS

    @property
    def running_loss(self) -> float | None:
        return self._running_loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": self._step_count,
            "running_loss": self._running_loss,
            "replay_size": len(self._replay_buffer),
            "seed": self._rng_seed,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._step_count = state.get("step_count", 0)
        self._running_loss = state.get("running_loss", None)
        self._rng_seed = state.get("seed", self._rng_seed)


class ForwardModelManager:
    """Central manager that owns per-agent NeuralForwardModels."""

    def __init__(self) -> None:
        self._models: dict[str, NeuralForwardModel] = {}

    def get_or_create(self, agent_id: str, seed: int = 42) -> NeuralForwardModel:
        if agent_id not in self._models:
            self._models[agent_id] = NeuralForwardModel(agent_id, seed=seed)
        return self._models[agent_id]

    def get(self, agent_id: str) -> NeuralForwardModel | None:
        return self._models.get(agent_id)

    def remove(self, agent_id: str) -> None:
        self._models.pop(agent_id, None)

    def train_all(self) -> dict[str, float | None]:
        """Run a training step for every agent.  Returns agent_id -> loss mapping."""
        return {aid: model.train_step() for aid, model in self._models.items()}

    def state_dict(self) -> dict[str, dict[str, Any]]:
        return {aid: m.state_dict() for aid, m in self._models.items()}

    def load_state_dict(self, state: dict[str, dict[str, Any]]) -> None:
        for aid, sub in state.items():
            model = self.get_or_create(aid, seed=sub.get("seed", 42))
            model.load_state_dict(sub)
