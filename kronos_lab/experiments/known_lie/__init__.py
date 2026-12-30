"""The Known Lie: can a group tell evidence from its own echo?

Two tiers of arms, compared only within a tier unless that favours the opponent.
Learned arms (choir, none, deaf) show what a village can learn from energy alone.
Exact arms use a Bayes filter that knows how seasons are made, and show what a
drum, a truth or silence is worth to a mind that wastes nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache

import torch

from kronos_lab.core import HELD_OUT_SEED, Claim, Experiment
from kronos_lab.experiments.known_lie.controls import (
    CULTURES,
    EXACT_ARMS,
    LEARNED_ARMS,
)
from kronos_lab.experiments.known_lie.mechanism import Listener, Schooling, train
from kronos_lab.experiments.known_lie.world import (
    Record,
    Season,
    draw,
    live,
    season_kinds,
)

TEST_STREAM = 5
RATES = {"choir": 3.2e-2, "none": 3.2e-2, "deaf": 3.2e-2}  # see docs/lab/known_lie.md
PLANS = {"full": Schooling(), "smoke": Schooling(steps=2, villages=2, ticks=48)}
TEST_VILLAGES = {"full": 256, "smoke": 12}
BLOCK = {"full": 16, "smoke": 2}


def learn(arm: str, seeds: range, plan: Schooling) -> Listener:
    return train("twin", seeds, lambda net: CULTURES[arm](net.synchrony()), plan)


def measure(record: Record, season: Season) -> list[dict[str, float]]:
    """One set of metrics per seed."""
    out = []
    for i, kind in enumerate(season.kind):
        growth = record.growth[i]
        metrics = {"growth": growth.mean(), "late": growth[:, 48:].mean()}
        if season.world == "twin":
            gullible = kind < len(season_kinds("twin").gain) // 2
            metrics["gullible"] = growth[gullible].mean()
            metrics["sticky"] = growth[~gullible].mean()
        out.append({name: float(value) for name, value in metrics.items()})
    return out


@lru_cache(maxsize=None)
def _block(arm: str, first: int, scale: str) -> tuple[Mapping[str, float], ...]:
    """Metrics for a block of seeds that are trained side by side, independently."""
    torch.set_num_threads(1)
    seeds = range(first, first + BLOCK[scale])
    if arm in LEARNED_ARMS:
        world = "twin"
        mind = learn(arm, seeds, replace(PLANS[scale], rate=RATES[arm]))
        r = mind.synchrony().detach()
        culture = CULTURES[arm](r)
    else:
        world, bank, culture, blind = EXACT_ARMS[arm]
        mind = bank(season_kinds(world), culture, blind)
    season = draw(world, seeds, TEST_VILLAGES[scale], 96, TEST_STREAM)
    with torch.no_grad():
        record = live(season, mind, culture)
    metrics = measure(record, season)
    for i, row in enumerate(metrics):
        if arm in ("choir", "deaf"):
            row["r"] = float(r[i].mean())
        if arm in ("choir", "exact_choir"):
            row["traitor"] = float(record.traitor[i].mean())
    return tuple(metrics)


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    offset = (seed - HELD_OUT_SEED) % BLOCK[scale]

    def growth(name: str) -> float:
        return _block(name, seed - offset, scale)[offset]["growth"]

    metrics = dict(_block(arm, seed - offset, scale)[offset])
    if arm == "choir":
        choir, none = metrics["growth"], growth("none")
        floor = max(none, growth("deaf"))
        gap = growth("exact_oracle") - growth("exact_none")
        metrics["gap_margin"] = (choir - floor) - 0.2 * gap
        # The exact filter stands in for any network without a drum, of any size.
        metrics["size_margin"] = (choir - growth("exact_none")) - 0.2 * (choir - none)
    return metrics


CLAIMS = (
    Claim("twin world has room", "growth", "exact_oracle", "exact_none", 0.03),
    Claim("natural world has room", "growth", "natural_oracle", "natural_none", 0.03),
    Claim("the drum beats private noise", "growth", "choir", "none", 0.0),
    Claim("a working key beats a wrong key", "growth", "choir", "deaf", 0.0),
    Claim("the drum closes a fifth of the gap", "gap_margin", "choir", None, 0.0),
    Claim("the ritual is kept when it works", "r", "choir", None, 0.5),
    Claim("the ritual dies when it does not", "r", "deaf", None, 0.2, False),
    Claim("no drumless mind replaces it", "size_margin", "choir", None, 0.0),
    Claim(
        "it beats outcomes told 1% of the time",
        "growth",
        "exact_choir",
        "exact_outcome_1",
        0.0,
    ),
    Claim("one body alone cannot do it", "growth", "exact_choir", "exact_solo", 0.0),
    Claim("it beats silencing the noise", "growth", "exact_choir", "exact_quiet", 0.0),
)

EXPERIMENT = Experiment(
    key="known_lie",
    title="The Known Lie",
    question="Can a group tell evidence from its own echo?",
    arms=(*LEARNED_ARMS, *EXACT_ARMS),
    claims=CLAIMS,
    run=run,
)
