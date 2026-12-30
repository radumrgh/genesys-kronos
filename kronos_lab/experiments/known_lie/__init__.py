"""The Known Lie: can a group tell evidence from its own echo?"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache

import torch

from kronos_lab.core import HELD_OUT_SEED, Claim, Experiment
from kronos_lab.experiments.known_lie.controls import CULTURES, EXACT_ARMS
from kronos_lab.experiments.known_lie.mechanism import Schooling, train
from kronos_lab.experiments.known_lie.world import Record, Season, draw, live
from kronos_lab.experiments.known_lie.world import season_kinds as _season_kinds

TEST_STREAM = 5
RATES = {arm: 8e-3 for arm in CULTURES}
PLANS = {"full": Schooling(), "smoke": Schooling(steps=2, villages=2, ticks=48)}
TEST_VILLAGES = {"full": 256, "smoke": 12}
BLOCK = {"full": 16, "smoke": 2}


def schooling(arm: str, scale: str) -> Schooling:
    plan = replace(PLANS[scale], rate=RATES[arm])
    if arm == "big":
        plan = replace(plan, hidden=51, steps=4 * plan.steps)
    return plan


def measure(record: Record, season: Season) -> list[dict[str, float]]:
    """One set of metrics per seed."""
    out = []
    for i, kind in enumerate(season.kind):
        growth = record.growth[i]
        metrics = {"growth": growth.mean(), "late": growth[:, 48:].mean()}
        if season.world == "twin":
            gullible = kind < len(_season_kinds("twin").gain) // 2
            metrics["gullible"] = growth[gullible].mean()
            metrics["sticky"] = growth[~gullible].mean()
        out.append({name: float(value) for name, value in metrics.items()})
    return out


@lru_cache(maxsize=None)
def _block(arm: str, first: int, scale: str) -> tuple[Mapping[str, float], ...]:
    """Metrics for a block of seeds that are trained side by side, independently."""
    torch.set_num_threads(1)
    seeds = range(first, first + BLOCK[scale])
    world = EXACT_ARMS[arm][0] if arm in EXACT_ARMS else "twin"
    if arm in CULTURES:
        plan = schooling(arm, scale)
        mind = train(world, seeds, lambda net: CULTURES[arm](net.synchrony()), plan)
        r = mind.synchrony().detach()
        culture = CULTURES[arm](r)
    else:
        _, bank, culture, blind = EXACT_ARMS[arm]
        mind = bank(_season_kinds(world), culture, blind)
    season = draw(world, seeds, TEST_VILLAGES[scale], 96, TEST_STREAM)
    with torch.no_grad():
        record = live(season, mind, culture)
    metrics = measure(record, season)
    for i, row in enumerate(metrics):
        if arm in ("choir", "deaf", "quiet"):
            row["r"] = float(r[i].mean())
        if arm == "choir":
            row["traitor"] = float(record.traitor[i].mean())
    return tuple(metrics)


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    offset = (seed - HELD_OUT_SEED) % BLOCK[scale]

    def result(name: str) -> dict[str, float]:
        return dict(_block(name, seed - offset, scale)[offset])

    metrics = result(arm)
    if arm == "choir":
        choir = metrics["growth"]
        none, deaf, oracle, big = (
            result(name)["growth"] for name in ("none", "deaf", "oracle", "big")
        )
        floor = max(none, deaf)
        metrics["gap_margin"] = (choir - floor) - 0.2 * (oracle - floor)
        metrics["size_margin"] = (choir - big) - 0.2 * (choir - none)
    return metrics


CLAIMS = (
    Claim("twin world has room: oracle beats none", "growth", "oracle", "none", 0.03),
    Claim(
        "natural world has room: oracle beats none",
        "growth",
        "natural_oracle",
        "natural_none",
        0.03,
    ),
    Claim("the drum beats private noise", "growth", "choir", "none", 0.0),
    Claim("a working key beats a wrong key", "growth", "choir", "deaf", 0.0),
    Claim("the drum closes a fifth of the gap", "gap_margin", "choir", None, 0.0),
    Claim("the ritual is kept when it works", "r", "choir", None, 0.5),
    Claim("the ritual dies when it does not", "r", "deaf", None, 0.2, False),
    Claim("size and training do not replace it", "size_margin", "choir", None, 0.0),
    Claim("it beats outcomes told 1% of the time", "growth", "choir", "outcome_1", 0.0),
    Claim("it beats an exact filter without drum", "growth", "choir", "exact_none", 0.0),
    Claim("it beats silencing the same noise", "growth", "choir", "quiet", 0.0),
)

EXPERIMENT = Experiment(
    key="known_lie",
    title="The Known Lie",
    question="Can a group tell evidence from its own echo?",
    arms=(*CULTURES, *EXACT_ARMS),
    claims=CLAIMS,
    run=run,
)
