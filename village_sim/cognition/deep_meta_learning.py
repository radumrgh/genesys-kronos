from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim


class _ContextEmbeddingNet(nn.Module):
    """Small MLP that maps world context to a modulation vector.

    Input: [is_night, population_alive, avg_hunger, avg_energy, resource_field, resource_forest]
    Output: 7 modulation weights (one per genetic trait)
    """

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 7),
            nn.Sigmoid(),  # output in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepMetaLearner:
    """Learns to modulate genetic weights from world context.

    Instead of the old SGD classifier that just nudged weights,
    this network learns a context embedding and produces a
    modulation vector that is applied to the agent's genetic_weights.
    """

    LEARNING_RATE = 1e-3
    WARMUP = 10
    BATCH_SIZE = 16
    MAX_BUFFER = 256

    def __init__(self, agent_id: str, seed: int = 42) -> None:
        self.agent_id = agent_id
        torch.manual_seed(seed)
        self.net = _ContextEmbeddingNet()
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.LEARNING_RATE)
        self.criterion = nn.MSELoss()
        self._buffer: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._step_count = 0

    @staticmethod
    def encode_context(
        is_night: bool,
        alive_count: int,
        avg_hunger: float,
        avg_energy: float,
        resource_field: float,
        resource_forest: float,
    ) -> torch.Tensor:
        return torch.tensor(
            [
                float(is_night),
                alive_count / 20.0,  # normalize
                avg_hunger,
                avg_energy,
                resource_field / 2.0,
                resource_forest / 2.5,
            ],
            dtype=torch.float32,
        )

    def predict_modulation(
        self,
        is_night: bool,
        alive_count: int,
        avg_hunger: float,
        avg_energy: float,
        resource_field: float,
        resource_forest: float,
    ) -> dict[str, float]:
        """Returns a dict of trait -> modulation factor in [0, 1]."""
        self.net.eval()
        with torch.no_grad():
            ctx = self.encode_context(
                is_night,
                alive_count,
                avg_hunger,
                avg_energy,
                resource_field,
                resource_forest,
            )
            mods = self.net(ctx.unsqueeze(0)).squeeze(0)
        traits = [
            "hunger",
            "fatigue",
            "fear",
            "curiosity",
            "social",
            "altruism",
            "calm",
        ]
        return {trait: float(mods[i]) for i, trait in enumerate(traits)}

    def record(
        self,
        context_vec: torch.Tensor,
        target_modulation: torch.Tensor,
    ) -> None:
        """Store a (context, observed_best_modulation) pair."""
        self._buffer.append((context_vec, target_modulation))
        if len(self._buffer) > self.MAX_BUFFER:
            self._buffer.pop(0)

    def train_step(self) -> float | None:
        if len(self._buffer) < self.WARMUP:
            return None
        self.net.train()
        n = min(self.BATCH_SIZE, len(self._buffer))
        batch = self._buffer[-n:]
        xs = torch.stack([b[0] for b in batch])
        ys = torch.stack([b[1] for b in batch])
        pred = self.net(xs)
        loss = self.criterion(pred, ys)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._step_count += 1
        return float(loss.item())

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": self._step_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.net.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._step_count = state.get("step_count", 0)


class DeepMetaLearningManager:
    def __init__(self) -> None:
        self._learners: dict[str, DeepMetaLearner] = {}

    def get_or_create(self, agent_id: str, seed: int = 42) -> DeepMetaLearner:
        if agent_id not in self._learners:
            self._learners[agent_id] = DeepMetaLearner(agent_id, seed=seed)
        return self._learners[agent_id]

    def get(self, agent_id: str) -> DeepMetaLearner | None:
        return self._learners.get(agent_id)

    def remove(self, agent_id: str) -> None:
        self._learners.pop(agent_id, None)

    def train_all(self) -> dict[str, float | None]:
        return {aid: learner.train_step() for aid, learner in self._learners.items()}
