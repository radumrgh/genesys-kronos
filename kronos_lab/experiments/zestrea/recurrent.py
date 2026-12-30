"""The control the inventor feared and never ran: a recurrent net meta-trained by gradient.

RL^2 style: one gated recurrent net is shared by all lives. Its activity is the
only thing that changes within a life; backpropagation through whole lives changes
its weights between generations. It meets exactly the lives the loom meets, in the
same order, and nobody tells it about revolutions. It may replay old lives, which
no loom can do.

``signal`` is what trains it:
- "reward": policy gradient on what the body felt (equal information);
- "predict": predict what the body will feel next (equal information, off-policy);
- "told": gradient of the true expected food (privileged, not available to a body).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from kronos_lab.experiments.zestrea.mechanism import EXPLORATION
from kronos_lab.experiments.zestrea.world import Ecology, Season


@dataclass(frozen=True)
class RecurrentSettings:
    hidden: int = 64
    rate: float = 3e-3
    signal: str = "predict"
    products: bool = True  # feed outcome x recent meals, the statistic a rule needs
    memory: int = 8  # generations kept for replay
    updates: int = 8  # gradient steps per generation
    batch: int = 64
    decay: float = 0.0  # weight decay, against loss of plasticity after a revolution


class Learner(nn.Module):
    """Reads (recent meals, outcome); holds an opinion about the garden; values a cue."""

    def __init__(self, ecology: Ecology, settings: RecurrentSettings) -> None:
        super().__init__()
        self.ecology, self.settings = ecology, settings
        width = ecology.cues * ecology.delays
        h = settings.hidden
        self.taste = nn.Linear(width, h)
        self.product = nn.Linear(width, h, bias=False) if settings.products else None
        self.outcome = nn.Linear(1, h)
        self.memory = nn.GRU(h, h, batch_first=True)
        self.opinion = nn.Linear(h, ecology.cues)
        self.bias = nn.Linear(h, 1)
        self.credit = nn.Parameter(torch.zeros(ecology.delays))
        nn.init.normal_(self.opinion.weight, std=0.05)
        nn.init.zeros_(self.opinion.bias)
        nn.init.zeros_(self.bias.weight)
        nn.init.zeros_(self.bias.bias)

    def value(self, state: torch.Tensor, cue: torch.Tensor) -> torch.Tensor:
        return (self.opinion(state) * cue).sum(-1) + self.bias(state)[..., 0]

    def drive(self, recent: torch.Tensor, felt: torch.Tensor) -> torch.Tensor:
        """``recent`` is (n, ticks, delays, cues), lag 0 first; ``felt`` is (n, ticks)."""
        flat = recent.flatten(2) / recent.shape[-1] ** 0.5
        drive = self.taste(flat) + self.outcome(felt[..., None])
        if self.product is not None:
            drive = drive + self.product(flat * felt[..., None])
        return torch.tanh(drive)

    def remember(self, state: torch.Tensor, recent: torch.Tensor, felt: torch.Tensor):
        """One tick of life."""
        return self.memory(self.drive(recent[:, None], felt[:, None]), state[None])[1][0]

    def replay(self, recents, cues, felts):
        """Values of every cue of recorded lives, each from the state just before it."""
        states = self.memory(self.drive(recents, felts))[0]
        before = nn.functional.pad(states[:, :-1], (0, 0, 1, 0))
        return self.value(before, cues)


class RecurrentCulture:
    def __init__(self, ecology: Ecology, settings: RecurrentSettings, seed: int) -> None:
        self.ecology, self.settings = ecology, settings
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.net = Learner(ecology, settings)
        self.optimiser = torch.optim.AdamW(
            self.net.parameters(), settings.rate, weight_decay=settings.decay)
        self.lives: deque[tuple[torch.Tensor, ...]] = deque(maxlen=settings.memory)
        self.rng = np.random.default_rng([seed, 11])

    def generation(self, season: Season) -> np.ndarray:
        eaten = self._live(season)
        for _ in range(self.settings.updates):
            self._update()
        return eaten

    def _live(self, season: Season) -> np.ndarray:
        eco, n, meals = self.ecology, season.lives, season.meals
        cues = torch.as_tensor(season.cues, dtype=torch.float32)
        plate = torch.zeros(n, meals + eco.delays, eco.cues)
        eaten, felts = np.zeros((n, meals)), torch.zeros(n, meals)
        recents = torch.zeros(n, meals, eco.delays, eco.cues)
        state = torch.zeros(n, self.settings.hidden)
        with torch.no_grad():
            for t in range(meals):
                wish = self.net.value(state, cues[:, t]).numpy()
                wish = wish + EXPLORATION * (1 - t / meals) * season.dither[:, t]
                eaten[:, t] = (wish > 0) if t >= eco.delays else 1.0
                bite = torch.as_tensor(eaten[:, t], dtype=torch.float32)
                plate[:, t + eco.delays] = cues[:, t] * bite[:, None]
                felts[:, t] = torch.as_tensor(season.outcome(t, eaten))
                recents[:, t] = plate[:, t + 1 : t + 1 + eco.delays].flip(1)
                state = self.net.remember(state, recents[:, t], felts[:, t])
        worth = torch.as_tensor(season.worth, dtype=torch.float32)
        bites = torch.as_tensor(eaten, dtype=torch.float32)
        self.lives.append((recents, cues, felts, bites, worth))
        return eaten

    def _update(self) -> None:
        # a policy gradient is only valid on lives lived by the present policy
        pool = list(self.lives)[-1:] if self.settings.signal == "reward" else list(self.lives)
        total = sum(len(part[0]) for part in pool)
        pick = self.rng.choice(total, min(self.settings.batch, total), replace=False)
        size = len(pool[0][0])
        parts = []
        for field in range(5):
            parts.append(torch.stack([pool[i // size][field][i % size] for i in pick]))
        recents, cues, felts, bites, worth = parts
        # a garden and its negative are equally likely, so mirrored lives are free data
        mirror = torch.as_tensor(self.rng.choice([-1.0, 1.0], len(pick)), dtype=torch.float32)
        if self.settings.signal == "reward":
            mirror = torch.ones_like(mirror)
        felts, worth = felts * mirror[:, None], worth * mirror[:, None]
        values = self.net.replay(recents, cues, felts)
        loss = getattr(self, f"_{self.settings.signal}_loss")(values, felts, bites, worth)
        self.optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.optimiser.step()

    def _predict_loss(self, values, felts, bites, worth):
        credit = torch.softmax(self.net.credit, 0)
        meal = bites * values
        guess = sum(
            credit[k] * nn.functional.pad(meal[:, : meal.shape[1] - k], (k, 0))
            for k in range(self.ecology.delays)
        )
        return ((felts - guess) ** 2).mean()

    def _reward_loss(self, values, felts, bites, worth):
        reach = self.ecology.delays
        padded = nn.functional.pad(felts, (0, reach))
        returns = sum(padded[:, k : k + felts.shape[1]] for k in range(reach))
        advantage = (returns - returns.mean(0)) / (returns.std() + 1e-6)
        logits = values / EXPLORATION
        log_probability = -nn.functional.binary_cross_entropy_with_logits(
            logits, bites, reduction="none")
        chosen = slice(reach, None)  # the first meals are eaten whatever the policy says
        return -(log_probability * advantage)[:, chosen].mean()

    def _told_loss(self, values, felts, bites, worth):
        return -(torch.sigmoid(values / EXPLORATION) * worth).mean()
