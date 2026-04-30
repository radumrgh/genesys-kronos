from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

# Variables we model causally
STATE_VARIABLES = ["hunger", "fatigue", "energy", "health", "fear", "calm", "curiosity"]
NUM_VARS = len(STATE_VARIABLES)


class _CausalGNN(nn.Module):
    """Graph Neural Network that learns causal edges between state variables.

    Each variable is a node.  The adjacency matrix is learned as a soft
    attention mask.  Message passing predicts the next-state delta of
    each variable from the current state of all variables.
    """

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        # Node embeddings (just identity for now)
        self.node_emb = nn.Embedding(NUM_VARS, hidden)

        # Attention-based adjacency (soft causal structure)
        self.attention = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

        # Message function
        self.message = nn.Sequential(
            nn.Linear(hidden + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )

        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, state_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (predicted_deltas, adjacency_matrix)."""
        # state_vec: shape (NUM_VARS,) — current values of each variable
        node_ids = torch.arange(NUM_VARS, dtype=torch.long)
        h = self.node_emb(node_ids)  # (NUM_VARS, hidden)

        # Vectorized soft adjacency computation
        h_i = h.unsqueeze(1).expand(NUM_VARS, NUM_VARS, -1)  # (N, N, hidden)
        h_j = h.unsqueeze(0).expand(NUM_VARS, NUM_VARS, -1)  # (N, N, hidden)
        pairs = torch.cat([h_i, h_j], dim=-1)  # (N, N, hidden*2)
        adj = self.attention(pairs).squeeze(-1)  # (N, N)

        # Zero diagonal (no self-causation)
        mask = torch.eye(NUM_VARS)
        adj = adj * (1 - mask)

        # Vectorized message passing
        sv = state_vec.unsqueeze(1)  # (N, 1)
        msg_input = torch.cat([h, sv], dim=-1)  # (N, hidden+1)
        messages = self.message(msg_input)  # (N, hidden)

        # Weighted aggregation: adj @ messages  -> (N, hidden)
        aggregated = torch.matmul(adj, messages)
        combined = h + aggregated
        deltas = self.predictor(combined).squeeze(1)  # (NUM_VARS,)
        return deltas, adj


class NeuralCausalDiscovery:
    """Learns a causal graph over state variables from observed transitions.

    The adjacency matrix produced by the GNN represents the strength of
    causal influence between variables.  High values indicate likely
    direct causal links.
    """

    LEARNING_RATE = 1e-3
    WARMUP = 15
    BATCH_SIZE = 16
    MAX_BUFFER = 256
    SPARSITY_PENALTY = 0.01

    def __init__(self, agent_id: str, seed: int = 42) -> None:
        self.agent_id = agent_id
        torch.manual_seed(seed)
        self.gnn = _CausalGNN()
        self.optimizer = optim.Adam(self.gnn.parameters(), lr=self.LEARNING_RATE)
        self.criterion = nn.MSELoss()
        self._buffer: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._step_count = 0
        self._last_adj: torch.Tensor | None = None

    def record_transition(
        self,
        state_before: torch.Tensor,
        state_delta: torch.Tensor,
    ) -> None:
        """Store a (state, delta) pair."""
        self._buffer.append((state_before, state_delta))
        if len(self._buffer) > self.MAX_BUFFER:
            self._buffer.pop(0)

    def train_step(self) -> float | None:
        if len(self._buffer) < self.WARMUP:
            return None
        self.gnn.train()
        n = min(self.BATCH_SIZE, len(self._buffer))
        batch = self._buffer[-n:]
        states = torch.stack([b[0] for b in batch])
        targets = torch.stack([b[1] for b in batch])

        loss_sum = 0.0
        adj_sum = torch.zeros(NUM_VARS, NUM_VARS)
        for s, t in zip(states, targets):
            pred, adj = self.gnn(s)
            loss = self.criterion(pred, t)
            # Sparsity penalty on adjacency
            loss += self.SPARSITY_PENALTY * adj.sum()
            loss_sum += loss.item()
            adj_sum += adj.detach()

        total_loss = torch.tensor(0.0, requires_grad=True)
        for s, t in zip(states, targets):
            pred, adj = self.gnn(s)
            loss_i = self.criterion(pred, t)
            loss_i = loss_i + self.SPARSITY_PENALTY * adj.sum()
            total_loss = total_loss + loss_i

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        self._step_count += 1
        self._last_adj = adj_sum / n
        return float(total_loss.item()) / n

    def get_causal_graph(self) -> dict[tuple[str, str], float] | None:
        """Return the learned causal edges as (cause, effect) -> strength."""
        if self._last_adj is None:
            return None
        graph: dict[tuple[str, str], float] = {}
        for i in range(NUM_VARS):
            for j in range(NUM_VARS):
                if i == j:
                    continue
                strength = float(self._last_adj[i, j])
                if strength > 0.1:
                    graph[(STATE_VARIABLES[j], STATE_VARIABLES[i])] = strength
        return graph

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.gnn.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": self._step_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.gnn.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._step_count = state.get("step_count", 0)


class NeuralCausalManager:
    def __init__(self) -> None:
        self._engines: dict[str, NeuralCausalDiscovery] = {}

    def get_or_create(self, agent_id: str, seed: int = 42) -> NeuralCausalDiscovery:
        if agent_id not in self._engines:
            self._engines[agent_id] = NeuralCausalDiscovery(agent_id, seed=seed)
        return self._engines[agent_id]

    def get(self, agent_id: str) -> NeuralCausalDiscovery | None:
        return self._engines.get(agent_id)

    def train_all(self) -> dict[str, float | None]:
        return {aid: e.train_step() for aid, e in self._engines.items()}
