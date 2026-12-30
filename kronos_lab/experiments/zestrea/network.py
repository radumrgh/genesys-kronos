"""The dowry for a plastic network with one hidden layer, in a world with interactions.

Each layer has its own loom of (U_in, U_out, kappa) and is written by the same
steps as the linear loom. The hidden layer learns from a scalar error through a
fixed feedback sign per unit, with no backpropagation. Innate wiring is a constant
of the species, so that hidden unit j means the same in every body.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kronos_lab.experiments.zestrea.mechanism import EXPLORATION, TINY
from kronos_lab.experiments.zestrea.world import Ecology, Season, orthonormal


@dataclass(frozen=True)
class NetSettings:
    hidden: int = 64
    gain: float = 1.0  # size of the innate wiring
    step: float = 1.0
    hidden_step: float = 0.1  # plasticity of the hidden layer relative to the output layer
    heresy: float = 0.1
    writing: float = 3.0  # evidence has many directions here, so each gets a small share
    writing_when: float = 0.2
    rank_out: int = 4  # width of the plastic subspace among hidden units
    grown: bool = True  # a newborn grows its innate wiring through U_in
    balance: str = "white"  # what homeostasis does to hidden activity: none, centre or white


class LayerLoom:
    """U_in, U_out and kappa of one layer. A layer with one output has U_out = 1."""

    def __init__(self, inputs: int, rank_in: int, outputs: int, rank_out: int, delays: int,
                 rng: np.random.Generator) -> None:
        self.where_in = orthonormal(rng.standard_normal((inputs, rank_in)))
        self.where_out = orthonormal(rng.standard_normal((outputs, min(outputs, rank_out))))
        self.when = np.full(delays, delays**-0.5)
        self.written = False

    def write(self, evidence: np.ndarray, strength: float, strength_when: float) -> None:
        """``evidence`` is (delays, outputs, inputs), summed over one life."""
        self.written = True
        trace = np.tensordot(self.when, evidence, 1)
        trace = trace / (np.linalg.norm(trace) + TINY)
        seen = self.where_out.T @ evidence @ self.where_in
        energy = (seen**2).sum((1, 2))
        self.where_in = orthonormal(
            self.where_in + strength * trace.T @ (trace @ self.where_in))
        self.where_out = orthonormal(
            self.where_out + strength * trace @ (trace.T @ self.where_out))
        kernel = self.when + strength_when * energy / (np.linalg.norm(energy) + TINY)
        self.when = kernel / np.linalg.norm(kernel)


class Species:
    """What every body is born with, before any culture."""

    def __init__(self, ecology: Ecology, settings: NetSettings, rng: np.random.Generator) -> None:
        h = settings.hidden
        self.wiring = settings.gain * rng.standard_normal((h, ecology.cues)) / ecology.cues**0.5
        self.threshold = rng.uniform(-1.5, 1.5, h)
        self.feedback = rng.choice([-1.0, 1.0], h)
        self.dreams = rng.standard_normal((512, ecology.cues))  # spontaneous activity
        self.balance = settings.balance

    def homeostasis(self, wiring: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Resting level and mixing of the hidden units, set before birth without any meal.

        Our addition to the inventor's design. Cues are white but hidden activity is
        not, and the second moment of evidence only shows what matters if it is.
        """
        active = np.tanh(self.dreams @ wiring.T + self.threshold)
        h = len(self.threshold)
        if self.balance == "none":
            return np.zeros(h), np.eye(h)
        rest = active.mean(0)
        if self.balance == "centre":
            return rest, np.eye(h)
        values, vectors = np.linalg.eigh(np.cov(active.T))
        return rest, vectors * (values + 1e-3) ** -0.5 @ vectors.T


def metric(where: np.ndarray, heresy: float) -> np.ndarray:
    return (1 - heresy) * where @ where.T + heresy * np.eye(len(where))


class NetCulture:
    """``trust`` 0 gives a solitary plastic net with the same body."""

    def __init__(self, ecology: Ecology, settings: NetSettings, trust: float, seed: int) -> None:
        self.ecology, self.settings, self.trust = ecology, settings, trust
        rng = np.random.default_rng([seed, 13])
        self.species = Species(ecology, settings, rng)
        h = settings.hidden
        self.first = LayerLoom(ecology.cues, ecology.relevant, h, settings.rank_out,
                               ecology.delays, rng)
        self.second = LayerLoom(h, settings.rank_out, 1, 1, ecology.delays, rng)

    def read(self):
        """The two layers' plasticity metrics and kernels, and the wiring at birth."""
        eco, cfg, wiring = self.ecology, self.settings, self.species.wiring
        if not (self.trust and self.first.written):
            even = np.full(eco.delays, eco.delays**-0.5)
            return np.eye(eco.cues), np.eye(cfg.hidden), even, np.eye(cfg.hidden), even, wiring
        p_in = metric(self.first.where_in, cfg.heresy)
        p_out = metric(self.first.where_out, cfg.heresy)
        p_top = metric(self.second.where_in, cfg.heresy)
        if cfg.grown:  # same total drive of the hidden units as the innate wiring
            wiring = wiring @ p_in * (eco.cues / (p_in**2).sum()) ** 0.5
        return p_in, p_out, self.first.when, p_top, self.second.when, wiring

    def generation(self, season: Season) -> np.ndarray:
        eaten, raw_first, raw_second = self.live(season)
        if self.trust:
            for a, b in zip(raw_first, raw_second, strict=True):
                self.first.write(a, self.settings.writing, self.settings.writing_when)
                self.second.write(b, self.settings.writing_when, self.settings.writing_when)
        return eaten

    def live(self, season: Season):
        cfg, species = self.settings, self.species
        n, meals, cues = season.cues.shape
        delays, h = self.ecology.delays, cfg.hidden
        p_in, p_out, credit_in, p_top, credit_top, birth = self.read()
        rest, mixing = species.homeostasis(birth)
        wiring = np.repeat(birth[None], n, 0)
        output = np.zeros((n, h))
        eaten, felt = np.zeros((n, meals)), np.zeros((n, meals))
        hidden_log = np.zeros((n, meals + delays, h))
        slope_log = np.zeros((n, meals + delays, h))
        plate = np.zeros((n, meals + delays, cues))
        for t in range(meals):
            cue = season.cues[:, t]
            raw = np.tanh(np.matmul(wiring, cue[..., None])[..., 0] + species.threshold)
            active = (raw - rest) @ mixing
            wish = (output * active).sum(1) + EXPLORATION * (1 - t / meals) * season.dither[:, t]
            bite = (wish > 0).astype(float) if t >= delays else np.ones(n)
            eaten[:, t] = bite
            row = t + delays
            hidden_log[:, row] = active * bite[:, None]
            slope_log[:, row] = (1 - raw**2) * species.feedback * bite[:, None]
            plate[:, row] = cue * bite[:, None]
            felt[:, t] = season.outcome(t, eaten)
            window = slice(t + 1, t + 1 + delays)
            z = np.matmul(credit_top[None, None, ::-1], hidden_log[:, window])[:, 0]
            error = felt[:, t] - (output * z).sum(1)
            pz = z @ p_top
            gain = 1.0 + (z * pz).sum(1)
            output += cfg.step * pz * (error / gain)[:, None]
            blame = slope_log[:, window] * (credit_in[::-1, None])
            blame = (blame @ p_out) * (cfg.hidden_step * error / gain / h**0.5)[:, None, None]
            wiring += np.matmul(blame.transpose(0, 2, 1), plate[:, window] @ p_in)
        return eaten, *self.evidence(season, eaten, felt, plate, hidden_log)

    def evidence(self, season, eaten, felt, plate, hidden_log):
        """Raw evidence of each layer. As in the linear loom it is not filtered by any rule:

        the slopes are those of the innate wiring, so a loom can see that it is wrong.
        """
        n, meals, cues = season.cues.shape
        delays, h = self.ecology.delays, self.settings.hidden
        innate = np.tanh(season.cues @ self.species.wiring.T + self.species.threshold)
        slopes = (1 - innate**2) * self.species.feedback
        first, second = np.zeros((n, delays, h, cues)), np.zeros((n, delays, 1, h))
        for k in range(delays):
            later = felt[:, k:, None]
            stop = meals - k
            first[:, k] = np.matmul(
                (slopes[:, :stop] * later).transpose(0, 2, 1), plate[:, delays : delays + stop])
            second[:, k] = np.matmul(
                later.transpose(0, 2, 1), hidden_log[:, delays : delays + stop])
        return first, second


def interaction_gram(cues: np.ndarray, ecology: Ecology) -> np.ndarray:
    """Prior covariance of worth for a body that knows the family of gardens but no basis.

    The even part is the isotropic prior over traceless quadratic forms.
    """
    d = ecology.cues
    inner = np.matmul(cues, cues.transpose(0, 2, 1))
    size = np.einsum("ntt->nt", inner)
    even = inner**2 - size[:, :, None] * size[:, None, :] / d
    even = even / ((d + 2) * (d - 1))
    return (1 - ecology.interaction) * inner / d + ecology.interaction * even
