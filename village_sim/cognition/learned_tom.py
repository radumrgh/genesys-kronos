from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim


class _ToMNetwork(nn.Module):
    """Small MLP predicting another agent's action distribution."""

    def __init__(self, input_dim: int = 12, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 4),  # [cooperate, compete, ignore, deceive]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ToMPredictor:
    """Phase 39: Learned Theory of Mind.

    Trains online to predict what another agent will do based on
    relationship state and context.
    """

    LR = 1e-3
    WARMUP = 5

    def __init__(self, agent_id: str, seed: int = 42) -> None:
        self.agent_id = agent_id
        with torch.random.fork_rng(devices=[]):  # leave the process's stream alone
            torch.manual_seed(seed)
            self.model = _ToMNetwork()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.LR)
        self.criterion = nn.CrossEntropyLoss()
        self._history: list[tuple[torch.Tensor, int]] = []
        self._steps = 0

    @staticmethod
    def _encode(
        my_state: dict[str, float],
        other_state: dict[str, float],
        relationship: dict[str, float],
        context: dict[str, Any],
    ) -> torch.Tensor:
        vec = [
            my_state.get("energy", 0.5),
            my_state.get("hunger", 0.5),
            my_state.get("fear", 0.1),
            other_state.get("energy", 0.5),
            other_state.get("hunger", 0.5),
            other_state.get("fear", 0.1),
            relationship.get("trust", 0.5),
            relationship.get("familiarity", 0.0),
            relationship.get("resentment", 0.0),
            relationship.get("attachment", 0.0),
            1.0 if context.get("is_night", False) else 0.0,
            context.get("resource_scarcity", 0.5),
        ]
        return torch.tensor(vec, dtype=torch.float32)

    def predict(
        self,
        my_state: dict[str, float],
        other_state: dict[str, float],
        relationship: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Return action probability distribution for the other agent."""
        self.model.eval()
        with torch.no_grad():
            x = self._encode(my_state, other_state, relationship, context).unsqueeze(0)
            logits = self.model(x).squeeze(0)
            probs = torch.softmax(logits, dim=0)
        labels = ["cooperate", "compete", "ignore", "deceive"]
        return {labels[i]: float(probs[i]) for i in range(4)}

    def record(
        self,
        my_state: dict[str, float],
        other_state: dict[str, float],
        relationship: dict[str, float],
        context: dict[str, Any],
        actual_action_label: int,
    ) -> None:
        """Record one interaction outcome for training."""
        x = self._encode(my_state, other_state, relationship, context)
        self._history.append((x, actual_action_label))
        if len(self._history) > 256:
            self._history.pop(0)

    def train_step(self) -> float | None:
        if len(self._history) < self.WARMUP:
            return None
        self.model.train()
        batch = self._history[-min(16, len(self._history)) :]
        xs = torch.stack([b[0] for b in batch])
        ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
        self.optimizer.zero_grad()
        logits = self.model(xs)
        loss = self.criterion(logits, ys)
        loss.backward()
        self.optimizer.step()
        self._steps += 1
        return float(loss.item())

    @property
    def is_warm(self) -> bool:
        return len(self._history) >= self.WARMUP

    @property
    def surprise_threshold(self) -> float:
        """Prediction error threshold that triggers a surprise signal."""
        return 0.6

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps": self._steps,
            "history_size": len(self._history),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._steps = state.get("steps", 0)
        # Restore warmth by padding history so is_warm reflects saved state
        history_size = state.get("history_size", 0)
        while len(self._history) < history_size:
            self._history.append((torch.zeros(self.model.net[0].in_features), 0))


class ToMManager:
    """Owns per-target ToMPredictors for one agent."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        self._predictors: dict[str, ToMPredictor] = {}

    def forget(self, target_id: str) -> None:
        """Drop the network of an agent that nobody can meet again."""
        self._predictors.pop(target_id, None)

    def get_or_create(self, target_id: str, seed: int = 42) -> ToMPredictor:
        if target_id not in self._predictors:
            self._predictors[target_id] = ToMPredictor(self.agent_id, seed=seed)
        return self._predictors[target_id]

    def get(self, target_id: str) -> ToMPredictor | None:
        return self._predictors.get(target_id)

    def train_all(self) -> dict[str, float | None]:
        return {tid: p.train_step() for tid, p in self._predictors.items()}

    def state_dict(self) -> dict[str, dict[str, Any]]:
        return {tid: p.state_dict() for tid, p in self._predictors.items()}

    def load_state_dict(self, state: dict[str, dict[str, Any]]) -> None:
        for tid, sub in state.items():
            p = self.get_or_create(tid)
            p.load_state_dict(sub)
