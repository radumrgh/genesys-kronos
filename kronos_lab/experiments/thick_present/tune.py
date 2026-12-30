"""Tuning on seeds below 1000. Every arm gets the same number of settings to try, the same
worlds to try them on, and one rule for choosing: the best mean.

    python -m kronos_lab.experiments.thick_present.tune ARM...

Prints one JSON line per arm. The winners are copied by hand into ``settings.py``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from dataclasses import asdict, replace
from statistics import mean

import torch

from . import arms
from .controls import Script
from .mechanism import Law
from .selves import Budding

BUDGET = 16  # settings per arm
SEEDS = (0, 1, 2)  # of eight worlds each

SPACE = {
    "temperature": (0.005, 0.01, 0.02, 0.04),
    "sharpness": (1.5, 2.0, 3.0, 4.0),
    "cohesion": (0.0, 0.0, 0.25, 0.5),
    "trust": (0.0, 0.0, 0.25, 0.5),
    "rate": (0.3, 0.5, 1.0),
    "awake": (0.3, 0.6, 1.0),
    "prior": (0.03, 0.08, 0.15, 0.3),
}
BUD_SPACE = {"bud": (0.15, 0.25, 0.4), "fuse": (0.04, 0.08, 0.15), "patience": (6, 12)}


def _draw(space: dict, seed: int, first: dict) -> list[dict]:
    """The same list for every arm: the inventor's setting, then random ones."""
    rng = random.Random(seed)
    drawn = [{k: rng.choice(v) for k, v in space.items()} for _ in range(BUDGET - 1)]
    return [first, *drawn]


INVENTOR = {"temperature": 0.01, "sharpness": 3.0, "cohesion": 0.0, "trust": 0.0,
            "rate": 0.5, "awake": 0.6, "prior": 0.08}


def laws() -> list[Law]:
    return [Law(**setting) for setting in _draw(SPACE, 0, INVENTOR)]


def candidates(arm: str) -> list:
    if arm.startswith("script"):
        teams, choice, compact = (1, 2), ("earliest", "nearest"), (True, False)
        scout = ("team", "spare") if arm == "script_hidden" else ("team",)
        grid = itertools.product(teams, choice, scout, compact)
        return [Script(*setting) for setting in grid]
    if arm == "budding":
        rules = [Budding(**s) for s in _draw(BUD_SPACE, 1, asdict(Budding()))]
        return list(zip(laws(), rules, strict=True))
    if arm.startswith("fixed_"):  # the count of selves is part of the setting
        most = min(4, int(arm.removeprefix("fixed_")) // 3)
        return [(1 + i % most, law) for i, law in enumerate(laws())]
    return laws()


def score(arm: str, setting, seed: int) -> float:
    crowd = arms.CROWD
    half = crowd.ticks // 2
    if arm in arms.KNOWN_BUILDS:
        world = arms.run_tissue(arms.KNOWN_BUILDS[arm], setting, arms.KNOWN, seed)
        return world.harvest().mean().item()
    if arm == "script_known":
        return arms.run_script(setting, arms.KNOWN, seed).harvest().mean().item()
    if arm == "script_hidden":
        return arms.run_script(setting, arms.HIDDEN, seed).harvest().mean().item()
    if arm == "hand":
        world = arms.run_tissue(arms.Build(), setting, arms.HIDDEN, seed)
        return world.harvest().mean().item()
    if arm in ("place", "told_by_the_living"):
        world = arms.run_place(setting, arms.PLACES, seed, oral=arm != "place")
        return world.harvest(arms.WIPE_AT).mean().item()
    if arm.startswith("fixed_"):
        spec = replace(crowd, mass=int(arm.removeprefix("fixed_")))
        world = arms.run_tissue(arms.Build(strands=setting[0]), setting[1], spec, seed)
        return world.harvest(half).mean().item()
    values = []
    for mass in arms.CROWDS:
        spec = replace(crowd, mass=mass)
        if arm == "budding":
            world, _ = arms.run_budding(*setting, spec, seed)
        else:
            world = arms.run_tissue(arms.Build(strands=2), setting, spec, seed)
        values.append(world.harvest(half).mean().item())
    return mean(values)


ALL = (*arms.KNOWN_BUILDS, "script_known", "script_hidden", "hand", "place",
       "told_by_the_living", "fixed_6", "fixed_12", "fixed_20", "two_selves", "budding")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="*", default=ALL)
    for arm in parser.parse_args().arms or ALL:
        started = time.process_time()
        with torch.no_grad():
            table = [(mean(score(arm, s, seed) for seed in SEEDS), i, s)
                     for i, s in enumerate(candidates(arm))]
        table.sort(key=lambda row: -row[0])
        print(json.dumps({
            "arm": arm, "tried": len(table), "best": round(table[0][0], 3),
            "second": round(table[1][0], 3), "worst": round(table[-1][0], 3),
            "inventor": round(next(v for v, i, _ in table if i == 0), 3),
            "setting": repr(table[0][2]), "cpu": round(time.process_time() - started),
        }), flush=True)


if __name__ == "__main__":
    main()
