"""python -m kronos_lab.experiments.known_lie.review_run policies|turn|ranges

The independent review's comparisons. Tuning uses seeds 0 to 7, results seeds from
5000. Results are added to review.json and never touch result.json.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch

from kronos_lab.core import Claim, judge
from kronos_lab.experiments.known_lie import RATES, controls, mechanism, world
from kronos_lab.experiments.known_lie.controls import CULTURES, KalmanBank
from kronos_lab.experiments.known_lie.review import (
    Policy,
    TactfulBank,
    TurningBank,
    billed_silence,
    learners_drum,
    turning,
)
from kronos_lab.experiments.known_lie.world import Season, SeasonKinds, draw, live

LOG = Path(__file__).with_name("review.json")
ONE = torch.ones(1, 1)
Growth = dict[str, list[float]]

POLICIES = [Policy()]
POLICIES += [Policy(trust=x) for x in (0.8, 0.9, 0.95, 1.05, 1.1, 1.2)]
POLICIES += [Policy(tact=x) for x in (-0.4, -0.2, -0.1, 0.1, 0.2, 0.4, 0.8)]
POLICIES += [
    Policy(probe=x, probe_until=n) for x in (0.1, 0.2, 0.4, 0.8) for n in (8, 16, 32)
]


def _per_seed(growth: torch.Tensor) -> list[float]:
    return growth.mean((1, 2)).tolist()


def compare(growth: Growth, pairs: list[tuple[str, str]]) -> dict[str, list[float]]:
    out = {}
    for a, b in pairs:
        v = judge(Claim("", "growth", a, b, 0.0), growth)
        out[f"{a} - {b}"] = [round(x, 4) for x in (v.gain, v.ci_low, v.ci_high)]
    return out


def policies() -> dict:
    """The best policy for an exact mind, with and without a drum, same budget."""
    kinds = world.season_kinds("twin")

    def play(arm: str, policy: Policy, season: Season) -> list[float]:
        culture = CULTURES[arm](ONE)
        bank = TactfulBank(kinds, culture, policy)
        return _per_seed(live(season, bank, culture).growth)

    tune = draw("twin", range(8), 96, 96, 6)
    scores = {arm: [sum(play(arm, p, tune)) / 8 for p in POLICIES] for arm in ARMS}
    best = {arm: POLICIES[s.index(max(s))] for arm, s in scores.items()}
    names = ("none", "choir", "tuned none", "tuned choir", "learners' drum", "billed")
    growth: Growth = {name: [] for name in names}
    for first in (5000, 5008):
        season = draw("twin", range(first, first + 8), 256, 96, 5)
        for arm in ARMS:
            growth[arm] += play(arm, Policy(), season)
            growth["tuned " + arm] += play(arm, best[arm], season)
        growth["learners' drum"] += _per_seed(learners_drum(season).growth)
        growth["billed"] += _per_seed(billed_silence(season)[1])
    pairs = [("choir", "none"), ("tuned choir", "tuned none"), ("choir", "billed")]
    pairs += [("billed", "none"), ("learners' drum", "none")]
    return {
        "tuning": {
            arm: [[asdict(p), round(x, 4)] for p, x in zip(POLICIES, s, strict=True)]
            for arm, s in scores.items()
        },
        "growth": growth,
        "gains": compare(growth, pairs),
    }


ARMS = ("none", "choir")


def turn() -> dict:
    """Half the villages turn into their twin at half time. Networks train on that."""
    seeds = range(5000, 5008)
    mechanism.draw = lambda *a, **k: turning(draw(*a, **k))
    season = turning(draw("twin", seeds, 256, 96, 5))
    growth: Growth = {}
    drum = {}
    for arm in ("none", "choir", "deaf", "quiet"):
        culture = CULTURES[arm](ONE)
        record = live(season, TurningBank(culture), culture)
        growth["exact_" + arm] = _per_seed(record.growth)
    for arm in ("choir", "none", "deaf"):
        plan = mechanism.Schooling(rate=RATES[arm])
        culture_of = _culture_of(arm)
        net = mechanism.train("twin", seeds, culture_of, plan)
        with torch.no_grad():
            growth[arm] = _per_seed(live(season, net, culture_of(net)).growth)
            drum[arm] = [round(x, 2) for x in net.synchrony().mean(0).tolist()]
    pairs = [("choir", "none"), ("choir", "deaf"), ("choir", "exact_none")]
    pairs += [("exact_choir", "exact_none"), ("exact_choir", "exact_quiet")]
    return {"growth": growth, "synchrony": drum, "gains": compare(growth, pairs)}


def _culture_of(arm: str) -> Callable:
    return lambda net: CULTURES[arm](net.synchrony())


def ranges() -> dict:
    """The natural world under other constants: is its lack of room an accident?"""
    usual = {"SHARE": 0.2, "SPREAD": 0.5, "PRIVATE_GAIN": 0.15}
    all_kinds = world.season_kinds("natural")
    extreme = (all_kinds.gain < 0.2) | (all_kinds.gain > 0.75)
    every = torch.ones_like(extreme)
    cases = {
        "as built": ({}, every),
        "learners weigh 50%": ({"SHARE": 0.5}, every),
        "learners weigh 80%": ({"SHARE": 0.8}, every),
        "louder bodies, 0.8": ({"SPREAD": 0.8}, every),
        "quieter bodies, 0.25": ({"SPREAD": 0.25}, every),
        "no private hint": ({"PRIVATE_GAIN": 0.0}, every),
        "private hint 0.5": ({"PRIVATE_GAIN": 0.5}, every),
        "weak herd": ({}, all_kinds.pull < 0.9),
        "strong herd": ({}, all_kinds.pull > 0.9),
        "extreme gains": ({}, extreme),
        "extreme gains, learners 50%": ({"SHARE": 0.5}, extreme),
    }
    out = {}
    original = world.season_kinds
    try:
        for name, (change, keep) in cases.items():
            for constant, value in {**usual, **change}.items():
                setattr(world, constant, value)
                setattr(controls, constant, value)
            columns = (getattr(all_kinds, f)[keep] for f in world._KIND_FIELDS)
            kinds = SeasonKinds(*columns)
            world.season_kinds = lambda _world, kinds=kinds: kinds
            season = draw("natural", range(5000, 5008), 128, 96, 5)
            growth = {}
            for arm in ("none", "choir", "oracle", "quiet"):
                culture = CULTURES[arm](ONE)
                record = live(season, KalmanBank(kinds, culture), culture)
                growth[arm] = _per_seed(record.growth)
            pairs = [("oracle", "none"), ("choir", "none"), ("choir", "quiet")]
            out[name] = compare(growth, pairs)
            print(name, out[name], flush=True)
    finally:
        world.season_kinds = original
        for constant, value in usual.items():
            setattr(world, constant, value)
            setattr(controls, constant, value)
    return out


def main(part: str) -> None:
    torch.set_num_threads(1)
    result = {"policies": policies, "turn": turn, "ranges": ranges}[part]()
    log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else {}
    log[part] = result
    LOG.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
    print(part, result.get("gains"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
