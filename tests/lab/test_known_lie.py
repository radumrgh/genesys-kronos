"""The Known Lie: worlds with known answers, and checks that ablations ablate."""

from __future__ import annotations

import math

import pytest
import torch

from kronos_lab.experiments.known_lie.controls import KalmanBank
from kronos_lab.experiments.known_lie.mechanism import Listener, readout_gain
from kronos_lab.experiments.known_lie.world import (
    ELDERS,
    LEARNERS,
    PRIVATE_GAIN,
    SIGHT_NOISE,
    SPREAD,
    Culture,
    Season,
    draw,
    live,
    season_kinds,
)

SILENT = Culture()


def _autocovariance(kinds, k: int, lags: int) -> list[float]:
    """Autocovariance of the elders' field for season kind k, from its spectrum."""
    g, phi = float(kinds.gain[k]), float(kinds.stick[k])
    a2, s2 = float(kinds.pull[k]) ** 2, float(kinds.noise[k]) ** 2
    w = torch.arange(4096, dtype=torch.float64) * 2 * math.pi / 4096
    pole = lambda c: 1 - 2 * c * torch.cos(w) + c * c  # noqa: E731
    spectrum = (a2 * (1 - phi**2) / pole(phi) + s2) / pole(g)
    return [float((spectrum * torch.cos(w * lag)).mean()) for lag in range(lags)]


def test_every_arm_gets_the_same_world_for_a_seed():
    first = draw("twin", [3, 4], villages=5, ticks=10, stream=7)
    again = draw("twin", [3, 4], villages=5, ticks=10, stream=7)
    alone = draw("twin", [4], villages=5, ticks=10, stream=7)
    for name in Season.__dataclass_fields__:
        a, b, c = (getattr(s, name) for s in (first, again, alone))
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b), name
            assert torch.equal(a[1:], c), name
    other = draw("twin", [3, 4], villages=5, ticks=10, stream=8)
    assert not torch.equal(first.private, other.private)


def test_twin_seasons_look_the_same_from_outside():
    kinds = season_kinds("twin")
    half = len(kinds.gain) // 2
    for k in range(0, half, 7):
        assert float(kinds.gain[k]) != float(kinds.gain[k + half])
        gullible, sticky = (_autocovariance(kinds, i, 6) for i in (k, k + half))
        assert gullible == pytest.approx(sticky, rel=1e-5)


def test_drum_readout_recovers_the_gain_of_both_twins():
    """Watching cannot separate these two villages. The returning lie must."""
    kinds = season_kinds("twin")
    half = len(kinds.gain) // 2
    k = 48
    season = draw("twin", [0], villages=128, ticks=1500, stream=1)
    season = season.with_kind([k] * 64 + [k + half] * 64)
    drum = Culture(sync="code", key="code", r=torch.ones(1, 1))

    class Mute:  # takes part in the drum, believes nothing
        def think(self, t, seen):
            zero = torch.zeros_like(seen.field)
            seen_fields.append(seen.field[..., 0])
            keys.append(seen.key[..., 0])
            return zero, zero

    seen_fields, keys = [], []
    live(season, Mute(), drum)
    estimate = readout_gain(torch.stack(seen_fields), torch.stack(keys))[0]
    estimate = [float(estimate[:64].mean()), float(estimate[64:].mean())]
    truth = [float(kinds.gain[k]), float(kinds.gain[k + half])]
    assert estimate == pytest.approx(truth, abs=0.06)
    assert truth[0] - truth[1] > 0.4


def test_filter_matches_direct_gaussian_conditioning():
    """With one possible season the filter must equal textbook conditioning."""
    kinds = season_kinds("twin").only(30)
    ticks = 5
    season = draw("twin", [0], villages=1, ticks=ticks, stream=2).with_kind([30])
    bank = KalmanBank(kinds, SILENT, blind_to_group=False)
    outputs, sights, privates = [], [], []

    class Spy:
        def think(self, t, seen):
            m, logvar = bank.think(t, seen)
            sights.append(seen.field[0, 0, 0].double())
            privates.append(seen.private[0, 0, 0].double())
            outputs.append((m[0, 0, 0].double(), logvar[0, 0, 0].double()))
            return torch.zeros_like(m), logvar  # keep the learners out of the field

    bank.assume_echo = 0.0
    live(season, Spy(), SILENT)
    g, phi = float(kinds.gain[0]), float(kinds.stick[0])
    a, s = 0.8 * float(kinds.pull[0]), 0.8 * float(kinds.noise[0])
    private = SPREAD**2 * (0.2**2 / LEARNERS + 0.8**2 / ELDERS)
    # Every variable as a row of weights on independent unit noises.
    burn, n = 400, 400 + ticks
    x = torch.zeros(3 * n + 2 * ticks, dtype=torch.float64)
    field, rows, target = torch.zeros_like(x), [], None
    for t in range(n):
        x = phi * x if t else x.clone()
        x[t] += math.sqrt(1 - phi**2) if t else 1.0
        if t >= burn:
            see, feel = field.clone(), PRIVATE_GAIN * x
            see[3 * n + t - burn] = SIGHT_NOISE
            feel[3 * n + ticks + t - burn] = 1.0
            rows += [see, feel]
            target = x.clone()
        field = g * field + a * x
        field[n + t] += s
        field[2 * n + t] += math.sqrt(private) if t >= burn else 0.0
    rows = torch.stack(rows)
    data = torch.stack([v for pair in zip(sights, privates, strict=True) for v in pair])
    weights = torch.linalg.solve(rows @ rows.T, rows @ target)
    mean = weights @ data
    var = target @ target - weights @ (rows @ target)
    assert float(outputs[-1][0]) == pytest.approx(float(mean), abs=2e-3)
    assert math.exp(float(outputs[-1][1])) == pytest.approx(
        float(var) + SPREAD**2, abs=2e-3
    )


def test_a_seed_does_not_depend_on_its_neighbours_in_a_block():
    drum = lambda net: Culture(sync="code", key="code", r=net.synchrony())  # noqa: E731
    results = []
    for seeds in ([5, 6], [6]):
        net = Listener(seeds, hidden=8)
        season = draw("twin", seeds, villages=6, ticks=16, stream=3)
        loss = -live(season, net, drum(net)).growth.mean((1, 2)).sum()
        loss.backward()
        results.append([p.grad[-1] for p in net.parameters()])
    for a, b in zip(*results, strict=True):
        assert torch.allclose(a, b, atol=1e-5)
