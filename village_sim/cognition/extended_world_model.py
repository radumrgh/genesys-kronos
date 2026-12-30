from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

from village_sim.simulation.constants import _clamp

# Reuse action/location types from forward_model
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
    "pray",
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

BIO_FEATURES = [
    "hunger",
    "fatigue",
    "energy",
    "health",
    "fear",
    "calm",
    "curiosity",
]

SELF_DELTAS = [
    "delta_hunger",
    "delta_energy",
    "delta_fatigue",
    "delta_health",
    "delta_fear",
    "delta_calm",
    "delta_curiosity",
]

TERRAIN_DELTAS = [
    "delta_terrain_change_prob",
    "delta_build_progress",
    "delta_gather_progress",
]

AGENT_DELTAS = [
    "delta_nearby_action_entropy",
    "delta_avg_trust",
]

RESOURCE_DELTAS = [
    "delta_resource_level",
    "delta_scarcity_prob",
]

ALL_DELTAS = SELF_DELTAS + TERRAIN_DELTAS + AGENT_DELTAS + RESOURCE_DELTAS


class _SharedEncoder(nn.Module):
    """Shared feature encoder for all prediction heads."""

    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _PredictionHead(nn.Module):
    """Generic prediction head from shared representation."""

    def __init__(self, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class ExtendedWorldModel(nn.Module):
    """Neural world model with multiple prediction heads.

    Phase 36: Predicts not just self biological deltas, but also terrain
    changes, nearby agent behavior, and resource dynamics.

    Curriculum training:
        0: self_delta_head only (equivalent to old NFM)
        1: + terrain_delta_head
        2: + agent_delta_head
        3: + resource_delta_head
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, seed: int = 42) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):  # leave the process's stream alone
            torch.manual_seed(seed)
            self.encoder = _SharedEncoder(input_dim, hidden_dim)
            self.self_delta_head = _PredictionHead(hidden_dim, len(SELF_DELTAS))
            self.terrain_delta_head = _PredictionHead(hidden_dim, len(TERRAIN_DELTAS))
            self.agent_delta_head = _PredictionHead(hidden_dim, len(AGENT_DELTAS))
            self.resource_delta_head = _PredictionHead(hidden_dim, len(RESOURCE_DELTAS))

        self._curriculum_phase = 0
        self._phase_loss_thresholds = [0.05, 0.08, 0.10, 0.12]
        self._steps_in_phase = 0
        self._min_steps_per_phase = 20

    @property
    def curriculum_phase(self) -> int:
        return self._curriculum_phase

    def set_curriculum_phase(self, phase: int) -> None:
        self._curriculum_phase = max(0, min(3, phase))
        self._steps_in_phase = 0

    def maybe_advance_curriculum(self, head_losses: dict[str, float]) -> bool:
        """Auto-advance curriculum if current head converged.

        Returns True if advanced.
        """
        if self._curriculum_phase >= 3:
            return False

        self._steps_in_phase += 1
        if self._steps_in_phase < self._min_steps_per_phase:
            return False

        key = ["self", "terrain", "agent", "resource"][self._curriculum_phase]
        loss = head_losses.get(key, 999.0)
        threshold = self._phase_loss_thresholds[self._curriculum_phase]

        if loss < threshold:
            self._curriculum_phase += 1
            self._steps_in_phase = 0
            return True
        return False

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encoder(x)
        outputs = {"self": self.self_delta_head(h)}
        if self._curriculum_phase >= 1:
            outputs["terrain"] = self.terrain_delta_head(h)
        if self._curriculum_phase >= 2:
            outputs["agent"] = self.agent_delta_head(h)
        if self._curriculum_phase >= 3:
            outputs["resource"] = self.resource_delta_head(h)
        return outputs


class ExtendedWorldModelWrapper:
    """Trainable wrapper around ExtendedWorldModel with replay buffer.

    Backward-compatible with NeuralForwardModel interface for self deltas.
    """

    LEARNING_RATE = 1e-3
    BATCH_SIZE = 32
    WARMUP_STEPS = 10
    MAX_REPLAY = 512
    PREDICTION_DECAY = 0.99

    def __init__(self, agent_id: str, seed: int = 42) -> None:
        self.agent_id = agent_id
        self._rng_seed = seed

        self._action_to_idx = {a: i for i, a in enumerate(ACTION_TYPES)}
        self._loc_to_idx = {loc: i for i, loc in enumerate(LOCATION_TYPES)}

        # Phase 36: extended input features
        self._bio_dim = len(BIO_FEATURES)
        self._action_dim = len(ACTION_TYPES)
        self._loc_dim = len(LOCATION_TYPES)
        # Extended: terrain_type (onehot), resource_density, nearby_agent_count,
        # avg_nearby_trust, inventory_size
        self._extended_dim = 5
        self._input_dim = (
            self._bio_dim + self._action_dim + self._loc_dim + self._extended_dim
        )

        self.model = ExtendedWorldModel(self._input_dim, hidden_dim=128, seed=seed)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.LEARNING_RATE)
        self.criterion = nn.MSELoss()

        self._replay_buffer: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []
        self._step_count = 0
        self._running_loss: float | None = None
        self._last_prediction_error = 0.0
        self._head_losses: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def _encode_state(
        self,
        state: dict[str, float],
        action_type: str,
        location: str,
    ) -> torch.Tensor:
        """Build extended feature vector."""
        action_onehot = [0.0] * self._action_dim
        action_idx = self._action_to_idx.get(action_type, self._action_dim - 1)
        action_onehot[action_idx] = 1.0

        loc_onehot = [0.0] * self._loc_dim
        loc_idx = self._loc_to_idx.get(location, self._loc_dim - 1)
        loc_onehot[loc_idx] = 1.0

        bio_features = [
            state.get("hunger", 0.0),
            state.get("fatigue", 0.0),
            state.get("energy", 0.0),
            state.get("health", 0.0),
            state.get("fear", 0.0),
            state.get("calm", 0.0),
            state.get("curiosity", 0.0),
        ]

        # Phase 36: extended features (with graceful fallback)
        extended = [
            _clamp(state.get("terrain_type", 0.0) / 10.0),  # normalized terrain code
            _clamp(state.get("resource_density", 0.0)),  # 0-1
            _clamp(state.get("nearby_agent_count", 0.0) / 10.0),  # normalized
            _clamp(state.get("avg_nearby_trust", 0.5)),  # 0-1
            _clamp(state.get("inventory_size", 0.0) / 20.0),  # normalized
        ]

        vec = bio_features + action_onehot + loc_onehot + extended
        return torch.tensor(vec, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Targets
    # ------------------------------------------------------------------

    def _compute_targets(
        self, before: dict[str, float], after: dict[str, float]
    ) -> dict[str, torch.Tensor]:
        """Compute target deltas for all heads."""
        targets = {
            "self": torch.tensor(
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
            ),
            "terrain": torch.tensor(
                [
                    float(after.get("terrain_changed", False)),
                    after.get("build_progress_delta", 0.0),
                    after.get("gather_progress_delta", 0.0),
                ],
                dtype=torch.float32,
            ),
            "agent": torch.tensor(
                [
                    after.get("nearby_action_entropy_delta", 0.0),
                    after.get("avg_trust_delta", 0.0),
                ],
                dtype=torch.float32,
            ),
            "resource": torch.tensor(
                [
                    after.get("resource_level_delta", 0.0),
                    float(after.get("scarcity_triggered", False)),
                ],
                dtype=torch.float32,
            ),
        }
        return targets

    # ------------------------------------------------------------------
    # Prediction (backward-compatible)
    # ------------------------------------------------------------------

    def predict(
        self,
        state: dict[str, float],
        action_type: str,
        location: str,
    ) -> dict[str, float]:
        """Predict next-state deltas.

        Backward-compatible: always returns the 7 biological deltas.
        When curriculum allows, also returns terrain/agent/resource deltas.
        """
        self.model.eval()
        with torch.no_grad():
            x = self._encode_state(state, action_type, location).unsqueeze(0)
            outputs = self.model(x)

        result: dict[str, float] = {}
        # Self deltas (always present)
        self_pred = outputs["self"].squeeze(0)
        for i, name in enumerate(SELF_DELTAS):
            result[name] = float(self_pred[i])

        # Extended deltas (when curriculum permits)
        if "terrain" in outputs:
            terrain_pred = outputs["terrain"].squeeze(0)
            for i, name in enumerate(TERRAIN_DELTAS):
                result[name] = float(terrain_pred[i])
        if "agent" in outputs:
            agent_pred = outputs["agent"].squeeze(0)
            for i, name in enumerate(AGENT_DELTAS):
                result[name] = float(agent_pred[i])
        if "resource" in outputs:
            resource_pred = outputs["resource"].squeeze(0)
            for i, name in enumerate(RESOURCE_DELTAS):
                result[name] = float(resource_pred[i])

        return result

    # ------------------------------------------------------------------
    # Extended rollout with uncertainty accumulation
    # ------------------------------------------------------------------

    def imagine_rollout(
        self,
        state: dict[str, float],
        action_type: str,
        location: str,
        steps: int = 5,
    ) -> list[dict[str, Any]]:
        """Roll forward multiple steps, accumulating uncertainty.

        Returns a list of {predicted_state, uncertainty} dicts.
        """
        current_state = dict(state)
        rollout: list[dict[str, Any]] = []

        for step in range(steps):
            pred = self.predict(current_state, action_type, location)

            # Update biological state with predicted deltas
            for name in SELF_DELTAS:
                key = name.replace("delta_", "")
                if key in current_state:
                    current_state[key] = _clamp(current_state[key] + pred[name])

            # Uncertainty grows with step depth
            uncertainty = 0.05 * (step + 1)

            rollout.append(
                {
                    "step": step + 1,
                    "predicted_state": dict(current_state),
                    "predicted_deltas": dict(pred),
                    "uncertainty": uncertainty,
                }
            )

        return rollout

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def record_experience(
        self,
        before: dict[str, float],
        after: dict[str, float],
        action_type: str,
        location: str,
    ) -> None:
        """Store a transition for later training."""
        x = self._encode_state(before, action_type, location)
        y = self._compute_targets(before, after)
        self._replay_buffer.append((x, y))
        if len(self._replay_buffer) > self.MAX_REPLAY:
            self._replay_buffer.pop(0)

    def train_step(self) -> float | None:
        """Run one mini-batch gradient step. Returns total loss or None."""
        if len(self._replay_buffer) < self.WARMUP_STEPS:
            return None

        self.model.train()
        n = min(self.BATCH_SIZE, len(self._replay_buffer))
        batch = self._replay_buffer[-n:]

        xs = torch.stack([b[0] for b in batch])
        # Targets for all heads
        all_targets: dict[str, list[torch.Tensor]] = {
            "self": [],
            "terrain": [],
            "agent": [],
            "resource": [],
        }
        for _, y in batch:
            for key in all_targets:
                all_targets[key].append(y[key])

        target_tensors = {k: torch.stack(v) for k, v in all_targets.items()}

        self.optimizer.zero_grad()
        outputs = self.model(xs)

        loss = torch.tensor(0.0, requires_grad=True)
        head_losses: dict[str, float] = {}
        for key in ["self", "terrain", "agent", "resource"]:
            if key in outputs:
                hd_loss = self.criterion(outputs[key], target_tensors[key])
                loss = loss + hd_loss
                head_losses[key] = float(hd_loss.item())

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
        self._head_losses = head_losses

        # Auto-advance curriculum
        self.model.maybe_advance_curriculum(head_losses)

        return loss_val

    @property
    def is_warm(self) -> bool:
        return len(self._replay_buffer) >= self.WARMUP_STEPS

    @property
    def running_loss(self) -> float | None:
        return self._running_loss

    @property
    def head_losses(self) -> dict[str, float]:
        return dict(self._head_losses)

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": self._step_count,
            "running_loss": self._running_loss,
            "replay_size": len(self._replay_buffer),
            "seed": self._rng_seed,
            "curriculum_phase": self.model.curriculum_phase,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self._step_count = state.get("step_count", 0)
        self._running_loss = state.get("running_loss", None)
        self._rng_seed = state.get("seed", self._rng_seed)
        self.model.set_curriculum_phase(state.get("curriculum_phase", 0))


class ExtendedWorldModelManager:
    """Central manager that owns per-agent ExtendedWorldModels.

    Backward-compatible with ForwardModelManager interface.
    """

    def __init__(self) -> None:
        self._models: dict[str, ExtendedWorldModelWrapper] = {}

    def get_or_create(self, agent_id: str, seed: int = 42) -> ExtendedWorldModelWrapper:
        if agent_id not in self._models:
            self._models[agent_id] = ExtendedWorldModelWrapper(agent_id, seed=seed)
        return self._models[agent_id]

    def get(self, agent_id: str) -> ExtendedWorldModelWrapper | None:
        return self._models.get(agent_id)

    def remove(self, agent_id: str) -> None:
        self._models.pop(agent_id, None)

    def train_all(self) -> dict[str, float | None]:
        return {aid: model.train_step() for aid, model in self._models.items()}

    def state_dict(self) -> dict[str, dict[str, Any]]:
        return {aid: m.state_dict() for aid, m in self._models.items()}

    def load_state_dict(self, state: dict[str, dict[str, Any]]) -> None:
        for aid, sub in state.items():
            model = self.get_or_create(aid, seed=sub.get("seed", 42))
            model.load_state_dict(sub)
