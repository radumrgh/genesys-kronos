"""Looked at after the result was known. Carries no verdict.

    python -m kronos_lab.experiments.price_of_copying.afterwards   # needs the pieces of the full run

How much of the differences between arms of one valley could any forecast explain, given that
two draws of the same arm differ? How far do the frozen forecasts get, over single valleys and
over arm means? Does the rule of one world serve in the other?
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kronos_lab.core import HELD_OUT_SEED
from kronos_lab.experiments.price_of_copying import pieces
from kronos_lab.experiments.price_of_copying.arms import frozen
from kronos_lab.experiments.price_of_copying.forecast import explains, predict

ARMS = ("copiers_0", "copiers_25", "copiers_50", "copiers_75", "copiers_100", "copy_anybody",
        "random", "narrow_random", "changed", "varied_good")
DRAWS = 2000


def _within(table: np.ndarray) -> np.ndarray:
    return table - table.mean(1, keepdims=True)


def _explained(real: np.ndarray, said: np.ndarray) -> float:
    return float(1 - ((real - said) ** 2).sum() / (real**2).sum())


def look(world: str) -> dict:
    valleys = [pieces.piece(world, seed)
               for seed in range(HELD_OUT_SEED, HELD_OUT_SEED + pieces.EVERY_ARM)]
    real = _within(np.array([[v[arm]["knowledge"] for arm in ARMS] for v in valleys]))
    noise = np.mean([[np.var(v[arm]["each"], ddof=1) / len(v[arm]["each"]) for arm in ARMS]
                     for v in valleys]) * (1 - 1 / len(ARMS))
    out = {"best any forecast could do": 1 - noise / (real**2).mean(),
           "arm means": dict(zip(ARMS, real.mean(0))), "forecasts": {}}
    rng = np.random.default_rng(0)
    for source, rules in frozen()["rules"].items():
        for kind, rule in rules.items():
            if kind == "information" and world != "craft":
                continue
            said = _within(np.array([[predict(rule, explains(kind, v[arm])) for arm in ARMS]
                                     for v in valleys]))
            picks = rng.integers(0, len(real), (DRAWS, len(real)))
            again = np.quantile([_explained(real[p], said[p]) for p in picks], [0.025, 0.975])
            out["forecasts"][f"{kind}, rule from {source}"] = {
                "valleys": [_explained(real, said), *again],
                "arm means": _explained(real.mean(0), said.mean(0))}
    return out


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return round(float(value), 3)


if __name__ == "__main__":
    found = _rounded({world: look(world) for world in ("craft", "garden")})
    Path(__file__).with_name("afterwards.json").write_text(json.dumps(found, indent=1) + "\n", "utf-8")
    print(json.dumps(found, indent=1))
