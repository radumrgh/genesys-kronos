"""The dowry: a learning rule that lives outside bodies and is written by the dead.

A loom says WHERE to be plastic (an orthonormal basis of cue space) and WHEN to
assign credit (a non-negative kernel over delays). It never holds a fact. A body
reads it at birth, learns its own garden with it, and at death writes one step
from the second moment of its raw evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kronos_lab.experiments.zestrea.world import Ecology, Season, orthonormal

TINY = 1e-9
EXPLORATION = 0.3


class Loom:
    """An object of the world. No agent owns it and no optimiser updates it."""

    def __init__(self, cues: int, rank: int, delays: int, rng: np.random.Generator) -> None:
        self.where = orthonormal(rng.standard_normal((cues, rank)))
        self.when = np.full(delays, delays**-0.5)
        self.written = False

    def write(self, evidence: np.ndarray, strength: float, signed: bool = False) -> None:
        """One death. ``evidence`` is (delays, cues): outcome times the meal of each lag."""
        self.written = True
        lag_energy = ((evidence @ self.where) ** 2).sum(1)
        trace = self.when @ evidence
        trace = trace / (np.linalg.norm(trace) + TINY)
        step = np.outer(trace, trace @ self.where)
        if signed:  # the inventor's first version: a tradition can turn into its negative
            lag_energy = evidence @ (self.where @ (trace @ self.where))
        self.where = orthonormal(self.where + strength * step)
        kernel = self.when + strength * lag_energy / (np.linalg.norm(lag_energy) + TINY)
        self.when = kernel / (np.linalg.norm(kernel) + TINY)


@dataclass(frozen=True)
class Rule:
    """What a newborn takes from a loom, bent by its genes. Fields may be per life."""

    where: np.ndarray  # (cues, rank) or (lives, cues, rank)
    when: np.ndarray  # (delays,) or (lives, delays)
    trust: float | np.ndarray
    heresy: float | np.ndarray
    step: float | np.ndarray


def neutral_rule(ecology: Ecology, step: float = 1.0) -> Rule:
    """No loom: plastic everywhere, credit spread evenly over all delays."""
    where = np.zeros((ecology.cues, ecology.relevant))
    return Rule(where, np.zeros(ecology.delays), 0.0, 0.0, step)


def lagged(series: np.ndarray, delays: int) -> np.ndarray:
    """(lives, meals, d) -> (lives, delays, meals, d), row s of lag k is series[s - k]."""
    n, meals = series.shape[:2]
    out = np.zeros((n, delays, *series.shape[1:]))
    for k in range(delays):
        out[:, k, k:] = series[:, : meals - k]
    return out


def live(
    season: Season,
    rule: Rule,
    birth: np.ndarray | None = None,
    want_weights: bool = False,
):
    """Whole lives in parallel. Returns eaten meals and raw evidence (lives, delays, cues)."""
    n, meals, cues = season.cues.shape
    delays = np.shape(rule.when)[-1]
    trust = np.broadcast_to(np.asarray(rule.trust, float), (n,))[:, None]
    heresy = np.broadcast_to(np.asarray(rule.heresy, float), (n,))[:, None]
    step = np.broadcast_to(np.asarray(rule.step, float), (n,))[:, None]
    where = np.broadcast_to(rule.where, (n, *np.shape(rule.where)[-2:]))
    # plasticity metric P = (1-g) I + g [(1-eps) U U' + eps I]
    inside, everywhere = trust * (1 - heresy), 1 - trust + trust * heresy
    credit = (1 - trust) * delays**-0.5 + trust * rule.when
    weights = np.zeros((n, cues)) if birth is None else birth.copy()
    eaten = np.zeros((n, meals))
    felt = np.zeros((n, meals))
    plate = np.zeros((n, meals + delays, cues))  # meals eaten, after `delays` empty rows
    for t in range(meals):
        cue = season.cues[:, t]
        wish = (weights * cue).sum(1) + EXPLORATION * (1 - t / meals) * season.dither[:, t]
        bite = (wish > 0).astype(float)
        if birth is None and t < delays:
            bite[:] = 1.0  # newborns taste everything first
        eaten[:, t] = bite
        plate[:, t + delays] = cue * bite[:, None]
        felt[:, t] = season.outcome(t, eaten)
        recent = plate[:, t + 1 : t + 1 + delays][:, ::-1]  # lag 0 first
        z = np.matmul(credit[:, None, :], recent)[:, 0]
        error = felt[:, t] - (weights * z).sum(1)
        within = np.matmul(where, np.matmul(z[:, None, :], where)[:, 0, :, None])[..., 0]
        pz = inside * within + everywhere * z
        weights += step * pz * (error / (1.0 + (z * pz).sum(1)))[:, None]
    evidence = np.empty((n, delays, cues))
    for k in range(delays):
        meal = plate[:, delays - k : delays - k + meals]
        evidence[:, k] = np.matmul(felt[:, None, :], meal)[:, 0]
    return (eaten, evidence, weights) if want_weights else (eaten, evidence)
