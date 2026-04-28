from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

from village_sim.cognition.forward_model import NeuralForwardModel
from village_sim.cognition.perception import SensoryField

STATE_DIM = 124
HIDDEN_DIM = 128
ACTION_DIM = 8
GAMMA = 0.95

ACTION_INDEX: dict[str, int] = {
    "move": 0,
    "eat": 1,
    "rest": 2,
    "gather": 3,
    "talk": 4,
    "investigate": 5,
    "trade": 6,
    "socialize": 7,
}

INDEX_ACTION: dict[int, str] = {v: k for k, v in ACTION_INDEX.items()}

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


class _PolicyNet(nn.Module):
    def __init__(
        self, input_dim: int = STATE_DIM, hidden_dim: int = HIDDEN_DIM
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, ACTION_DIM),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=-1)


class _ValueNet(nn.Module):
    def __init__(
        self, input_dim: int = STATE_DIM, hidden_dim: int = HIDDEN_DIM
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StateEncoder:
    """Encodes an agent's full cognitive state into a fixed-length vector."""

    @staticmethod
    def encode(
        agent,
        context,
        sensory_field: SensoryField | None = None,
    ) -> torch.Tensor:
        features: list[float] = []

        # Biological (7)
        features.extend(
            [
                agent.hunger,
                agent.fatigue,
                agent.energy,
                agent.health,
                agent.fear,
                agent.calm,
                agent.curiosity,
            ]
        )

        # Social aggregates (3)
        avg_trust = sum(agent.trust.values()) / len(agent.trust) if agent.trust else 0.5
        avg_attach = (
            sum(agent.attachment.values()) / len(agent.attachment)
            if agent.attachment
            else 0.0
        )
        avg_resent = (
            sum(agent.resentment.values()) / len(agent.resentment)
            if agent.resentment
            else 0.0
        )
        features.extend([avg_trust, avg_attach, avg_resent])

        # Sensory field (100)
        if sensory_field is not None:
            features.extend(sensory_field.flatten())
        else:
            features.extend([0.0] * 100)

        # Belief summary (4)
        safe_count = sum(1 for b in context.beliefs.values() if b.object == "safe")
        danger_count = sum(
            1 for b in context.beliefs.values() if b.object == "dangerous"
        )
        abundance_count = sum(
            1 for b in context.beliefs.values() if b.object == "abundance"
        )
        scarcity_count = sum(
            1 for b in context.beliefs.values() if b.object == "scarcity"
        )
        total = max(1, len(context.beliefs))
        features.extend(
            [
                safe_count / total,
                danger_count / total,
                abundance_count / total,
                scarcity_count / total,
            ]
        )

        # Location one-hot (10)
        loc = context.current_location or "unknown"
        loc_vec = [0.0] * len(LOCATION_TYPES)
        if loc in LOCATION_TYPES:
            loc_vec[LOCATION_TYPES.index(loc)] = 1.0
        else:
            loc_vec[-1] = 1.0
        features.extend(loc_vec)

        return torch.tensor(features, dtype=torch.float32)


class MBRLPlanner:
    """Model-Based RL planner using Actor-Critic + Imagination.

    Uses the Neural Forward Model (NFM) to simulate short trajectories
    for each action candidate, then selects the action with the best
    imagined return.  The policy and value networks are trained online
    from the agent's own experience.
    """

    IMAGINATION_HORIZON = 3
    TRAIN_INTERVAL = 20
    WARMUP_TRANSITIONS = 15
    MAX_TRAJECTORY = 128

    def __init__(
        self,
        agent_id: str,
        forward_model: NeuralForwardModel,
        seed: int = 42,
    ) -> None:
        self.agent_id = agent_id
        self.forward_model = forward_model
        torch.manual_seed(seed)

        self.policy = _PolicyNet()
        self.value = _ValueNet()
        self.policy_opt = optim.Adam(self.policy.parameters(), lr=1e-3)
        self.value_opt = optim.Adam(self.value.parameters(), lr=1e-3)

        self.trajectory: list[tuple[torch.Tensor, int, float]] = []
        self._step_count = 0
        self._last_loss: float | None = None

    # ------------------------------------------------------------------
    # Decision
    # ------------------------------------------------------------------

    def choose_action(
        self,
        agent,
        context,
        sensory_field: SensoryField | None = None,
    ) -> tuple[str, float]:
        """Returns (action_name, imagined_value)."""
        state_vec = StateEncoder.encode(agent, context, sensory_field)

        # If NFM is warm, use imagination to score each action
        if self.forward_model.is_warm:
            best_action = self._imagine_best_action(state_vec, agent, context)
        else:
            # Fall back to policy network sampling
            self.policy.eval()
            with torch.no_grad():
                probs = self.policy(state_vec)
            best_idx = int(torch.argmax(probs).item())
            best_action = INDEX_ACTION[best_idx]

        return best_action, 0.0

    def _imagine_best_action(
        self,
        state_vec: torch.Tensor,
        agent,
        context,
    ) -> str:
        """Simulate each action for a few steps and pick the best."""
        best_action = "move"
        best_score = -float("inf")
        is_night = getattr(context.world, "is_night", False)
        loc = context.current_location or "unknown"

        state_dict = {
            "hunger": agent.hunger,
            "fatigue": agent.fatigue,
            "energy": agent.energy,
            "health": agent.health,
            "fear": agent.fear,
            "calm": agent.calm,
            "curiosity": agent.curiosity,
            "age": agent.age,
            "is_night": is_night,
        }

        for action_name, idx in ACTION_INDEX.items():
            score = self._score_action(state_vec, state_dict, action_name, loc)
            if score > best_score:
                best_score = score
                best_action = action_name

        return best_action

    def _score_action(
        self,
        state_vec: torch.Tensor,
        state_dict: dict[str, Any],
        action_name: str,
        location: str,
    ) -> float:
        """Roll out imagination for one action and return expected return."""
        pred = self.forward_model.predict(state_dict, action_name, location)

        # Immediate reward from predicted deltas
        immediate = (
            -pred["delta_hunger"]
            - pred["delta_fatigue"]
            + pred["delta_energy"]
            - 0.5 * pred["delta_fear"]
            + 0.3 * pred["delta_calm"]
        )

        # Approximate next state by applying deltas to the feature vector
        next_vec = state_vec.clone()
        # Map: hunger=0, fatigue=1, energy=2, health=3, fear=4, calm=5, curiosity=6
        next_vec[0] = _clamp01(next_vec[0] + pred["delta_hunger"])
        next_vec[1] = _clamp01(next_vec[1] + pred["delta_fatigue"])
        next_vec[2] = _clamp01(next_vec[2] + pred["delta_energy"])
        next_vec[3] = _clamp01(next_vec[3] + pred["delta_health"])
        next_vec[4] = _clamp01(next_vec[4] + pred["delta_fear"])
        next_vec[5] = _clamp01(next_vec[5] + pred["delta_calm"])
        next_vec[6] = _clamp01(next_vec[6] + pred["delta_curiosity"])

        with torch.no_grad():
            future_value = self.value(next_vec).item()

        return immediate + GAMMA * future_value

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def record_transition(
        self,
        state_vec: torch.Tensor,
        action_name: str,
        reward: float,
    ) -> None:
        """Store a (state, action, reward) tuple for later training."""
        idx = ACTION_INDEX.get(action_name, 0)
        self.trajectory.append((state_vec, idx, reward))
        if len(self.trajectory) > self.MAX_TRAJECTORY:
            self.trajectory.pop(0)

    def train_step(self) -> float | None:
        """Actor-Critic update.  Returns total loss or None if not enough data."""
        if len(self.trajectory) < self.WARMUP_TRANSITIONS:
            return None

        # Compute discounted returns (Monte-Carlo)
        returns: list[float] = []
        R = 0.0
        for _, _, r in reversed(self.trajectory):
            R = r + GAMMA * R
            returns.insert(0, R)

        returns_t = torch.tensor(returns, dtype=torch.float32)
        returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        states = torch.stack([s for s, _, _ in self.trajectory])
        actions = torch.tensor([a for _, a, _ in self.trajectory], dtype=torch.long)

        # Policy loss
        self.policy.train()
        probs = self.policy(states)
        log_probs = torch.log(probs + 1e-8)
        selected_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        self.value.train()
        values = self.value(states).squeeze(1)
        advantages = returns_t - values.detach()

        policy_loss = -(selected_log_probs * advantages).mean()
        value_loss = nn.functional.mse_loss(values, returns_t)

        total_loss = policy_loss + value_loss

        self.policy_opt.zero_grad()
        self.value_opt.zero_grad()
        total_loss.backward()
        self.policy_opt.step()
        self.value_opt.step()

        self._step_count += 1
        self._last_loss = float(total_loss.item())
        self.trajectory.clear()
        return self._last_loss

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.state_dict(),
            "value": self.value.state_dict(),
            "policy_opt": self.policy_opt.state_dict(),
            "value_opt": self.value_opt.state_dict(),
            "step_count": self._step_count,
            "last_loss": self._last_loss,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.policy.load_state_dict(state["policy"])
        self.value.load_state_dict(state["value"])
        self.policy_opt.load_state_dict(state["policy_opt"])
        self.value_opt.load_state_dict(state["value_opt"])
        self._step_count = state.get("step_count", 0)
        self._last_loss = state.get("last_loss", None)


class MBRLManager:
    """Owns per-agent MBRLPlanner instances."""

    def __init__(self) -> None:
        self._planners: dict[str, MBRLPlanner] = {}

    def get_or_create(
        self,
        agent_id: str,
        forward_model: NeuralForwardModel,
        seed: int = 42,
    ) -> MBRLPlanner:
        if agent_id not in self._planners:
            self._planners[agent_id] = MBRLPlanner(agent_id, forward_model, seed=seed)
        return self._planners[agent_id]

    def get(self, agent_id: str) -> MBRLPlanner | None:
        return self._planners.get(agent_id)

    def remove(self, agent_id: str) -> None:
        self._planners.pop(agent_id, None)

    def train_all(self) -> dict[str, float | None]:
        return {aid: planner.train_step() for aid, planner in self._planners.items()}

    def state_dict(self) -> dict[str, dict[str, Any]]:
        return {aid: p.state_dict() for aid, p in self._planners.items()}

    def load_state_dict(self, state: dict[str, dict[str, Any]]) -> None:
        # Requires forward models to be re-linked externally
        for aid, sub in state.items():
            planner = self._planners.get(aid)
            if planner is not None:
                planner.load_state_dict(sub)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def compute_reward(
    state_before: dict[str, float],
    state_after: dict[str, float],
    agent_is_alive: bool,
) -> float:
    """Scalar reward signal for MBRL training.

    Positive for survival and wellbeing improvement,
    negative for suffering or death.
    """
    if not agent_is_alive:
        return -10.0

    delta_hunger = state_after["hunger"] - state_before["hunger"]
    delta_fatigue = state_after["fatigue"] - state_before["fatigue"]
    delta_energy = state_after["energy"] - state_before["energy"]
    delta_fear = state_after["fear"] - state_before["fear"]
    delta_calm = state_after["calm"] - state_before["calm"]
    delta_health = state_after["health"] - state_before["health"]

    reward = (
        -delta_hunger * 2.0
        - delta_fatigue * 1.5
        + delta_energy * 2.0
        - delta_fear * 1.0
        + delta_calm * 0.5
        + delta_health * 3.0
    )
    return reward
