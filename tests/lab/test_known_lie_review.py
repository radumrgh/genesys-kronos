"""The reviewer's controls and world variation, checked where the answer is known."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from kronos_lab.experiments.known_lie.controls import CULTURES, KalmanBank
from kronos_lab.experiments.known_lie.mechanism import Listener
from kronos_lab.experiments.known_lie.review import (
    Policy,
    TactfulBank,
    TurningBank,
    billed_silence,
    learners_drum,
    turning,
)
from kronos_lab.experiments.known_lie.world import (
    SHARE,
    SPREAD,
    Culture,
    draw,
    live,
    season_kinds,
)

ONE = torch.ones(1, 1)


def test_a_mind_without_tact_or_probe_is_the_original_filter():
    season = draw("twin", [0], villages=6, ticks=30, stream=1)
    kinds, silent = season_kinds("twin"), Culture()
    plain = live(season, KalmanBank(kinds, silent), silent)
    tactful = live(season, TactfulBank(kinds, silent, Policy()), silent)
    assert torch.allclose(plain.growth, tactful.growth, atol=1e-5)
    held = live(season, TactfulBank(kinds, silent, Policy(trust=0.2)), silent)
    assert not torch.allclose(plain.field, held.field, atol=1e-2)


def test_billed_silence_pays_what_silence_saved():
    """A body with no information saves SPREAD**2 / 2; one that knows saves more."""
    season = draw("twin", [0], villages=60, ticks=96, stream=2)
    record, billed = billed_silence(season)
    saved = float(record.growth.mean() - billed.mean())
    assert saved > SPREAD**2 / 2 - 0.02


def test_a_turn_reaches_the_field_only_from_half_time_and_only_if_it_happens():
    season = draw("twin", [0], villages=12, ticks=96, stream=3)
    turned = turning(season)
    moved = turned.later != turned.kind
    assert 0 < int(moved.sum()) < 12
    silent = Culture()
    kinds = season_kinds("twin")
    a, b = (live(s, KalmanBank(kinds, silent), silent).field for s in (season, turned))
    assert torch.equal(a[..., :48], b[..., :48])
    assert torch.equal(a[~moved], b[~moved])
    assert not torch.allclose(a[moved], b[moved], atol=1e-2)


def test_the_fast_gradient_survives_a_turn():
    season = turning(draw("twin", [5, 6], villages=8, ticks=24, stream=3))
    results = []
    for fast in (True, False):
        net = Listener([5, 6], hidden=8, ticks=24)
        with torch.no_grad():
            net.w_out *= 20
        mind = net if fast else type("Plain", (), {"think": net.think})()
        record = live(season, mind, CULTURES["choir"](net.synchrony()))
        record.growth.sum().backward()
        results.append([record.field.detach(), *[p.grad for p in net.parameters()]])
    for a, b in zip(*results, strict=True):
        assert torch.allclose(a, b, rtol=1e-3, atol=2e-4)


def test_the_filter_that_knows_about_turns_notices_them():
    season = turning(draw("twin", [0], villages=40, ticks=96, stream=4))
    drum = CULTURES["choir"](ONE)
    knowing = TurningBank(drum)
    late = [
        float(live(season, bank, drum).growth[..., 64:].mean())
        for bank in (knowing, KalmanBank(season_kinds("twin"), drum))
    ]
    assert late[0] > late[1]
    says_turned = knowing.credence()[..., 200:].sum(-1).mean(-1)
    moved = season.later != season.kind
    assert float(says_turned[moved].mean()) > float(says_turned[~moved].mean()) + 0.1
    assert float(says_turned.mean()) == pytest.approx(0.5, abs=0.2)


def test_learners_who_drum_alone_move_the_field_by_their_share_only():
    season = draw("twin", [0], villages=20, ticks=30, stream=5)
    other = replace(season, code=-season.code)
    a, b = (learners_drum(s).field[..., 0] for s in (season, other))
    expected = 2 * SHARE * SPREAD * season.code[..., 0]
    assert torch.allclose(a - b, expected, atol=1e-4)
