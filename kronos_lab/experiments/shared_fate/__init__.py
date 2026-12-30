"""Shared-Fate Mind: a self is an erasure code over cells that die together."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from kronos_lab.core import Claim, Experiment

from .controls import Copying, Forgetful, PerfectCode, Rule, Specialists, StorageRule
from .mechanism import MAX_PARTNERS, Policy, Village
from .world import REGIMES, Regime, make_world

# Written by tuning.py from seeds below 1000, then frozen with the claims.
_MEMORY = Path(__file__).with_name("memory.json")
MEMORY = json.loads(_MEMORY.read_text()) if _MEMORY.exists() else {"configs": {}, "thetas": {}}

# What each arm that uses the shared rule may see and do.
SHARED_RULE = {
    "full": {"max_partners": MAX_PARTNERS},
    "copy": {"max_partners": 1},
    "blind": {"max_partners": MAX_PARTNERS, "sees_fate": False},
    "inside": {"max_partners": MAX_PARTNERS, "reach": "inside"},
    "outside": {"max_partners": MAX_PARTNERS, "reach": "outside", "sees_fate": False},
}
# These remove one part of the full mechanism and keep all it learned.
CUTS = {
    "no_value": {"sees_value": False},
    "no_council": {"council": False},
    "no_sleep": {"sleep": False},
}
HAND_WRITTEN = {"specialists": (Specialists, Copying), "storage_rule": (StorageRule, Rule)}
VILLAGE_ARMS = (*SHARED_RULE, *CUTS, *HAND_WRITTEN)
BOUNDS = {"no_memory": Forgetful, "perfect_code": PerfectCode}
SMOKE = {
    "target": {"gens": 30},
    "shifting": {"gens": 80, "redraw": 40},
    "roomy": {"gens": 20},
}


def build(arm: str, regime: Regime, seed: int) -> Village:
    """The village of one arm. The seed also picks one of the trained predictors."""
    world = make_world(regime, seed)
    if arm in BOUNDS:
        return BOUNDS[arm](world)
    teacher = "full" if arm in CUTS else arm
    config = MEMORY["configs"].get(teacher, {})
    if arm in HAND_WRITTEN:
        village, settings = HAND_WRITTEN[arm]
        return village(world, settings(**config))
    thetas = MEMORY["thetas"].get(teacher)
    learned = {"theta": tuple(thetas[seed % len(thetas)])} if thetas else {}
    return Village(world, Policy(**SHARED_RULE[teacher], **CUTS.get(arm, {}), **config, **learned))


def run(arm: str, seed: int, scale: str) -> Mapping[str, float]:
    metrics = {}
    for name, regime in REGIMES.items():
        if scale == "smoke":
            regime = replace(regime, **SMOKE[name])
        lived = build(arm, regime, seed).run()
        if name == "roomy":
            metrics["net_roomy"] = lived["net"]
            continue
        for key in ("net", "recall", "messages", "headless", "circle_size"):
            metrics[f"{key}_{name}"] = lived[key]
        if "mate_mixing" in lived:
            metrics["mate_mixing"] = lived["mate_mixing"]
    return metrics


CLAIMS: tuple[Claim, ...] = ()

EXPERIMENT = Experiment(
    key="shared_fate",
    title="Shared-Fate Mind: a self is an erasure code over cells that die together",
    question="Can a village keep knowledge that no head holds, and act on it?",
    arms=(*VILLAGE_ARMS, *BOUNDS),
    claims=CLAIMS,
    run=run,
    full_seeds=20,
)
