"""The arms of the price of copying, one valley and one arm at a time.

An arm is a set of pots: what a village cooked, or a control. ``garden_`` marks the linear
world. All arms of a valley are made together in ``pieces`` and read from there.
"""

from __future__ import annotations

import json

from kronos_lab.experiments.price_of_copying import pieces
from kronos_lab.experiments.price_of_copying.forecast import KINDS, RECORD, SIZES, explains, predict

VILLAGES = (*pieces.SHARES, "copy_anybody")
CONTROLS = ("random", "narrow_random", "changed", "varied_good")
NULL = ("null_copiers_0", "null_copiers_100", "null_random")
GARDEN = "garden_"
ARMS = (*VILLAGES, *CONTROLS, *NULL, "told", "no_pots",
        *(GARDEN + arm for arm in (*VILLAGES, *CONTROLS, *NULL)))


def run(arm: str, seed: int, scale: str) -> dict[str, float]:
    """Everything measured, and what each frozen forecast leaves unexplained of knowledge.

    Both scales do the same work; a smoke run is only shorter in valleys.
    """
    world = "garden" if arm.startswith(GARDEN) else "craft"
    found = pieces.piece(world, seed).get(arm.removeprefix(GARDEN))
    if found is None:  # not studied in this valley, see ``pieces.EVERY_ARM``
        return {}
    out = {name: float(value) for name, value in found.items() if not isinstance(value, list)}
    for size in SIZES:
        if f"{size}coverage" not in found or f"{size}knowledge" not in found:
            continue
        for kind, rule in frozen()["rules"][world].items():
            if kind != "information" or f"{size}doubt_near" in found:
                left = found[f"{size}knowledge"] - predict(rule, explains(kind, found, size))
                out[f"{size}beyond_{kind}"] = left
        for name, value in zip(("pots", "distinct", "pits"), found[f"{size}coverage"]):
            out[f"{size}log_{name}"] = float(value)
    return out


def frozen() -> dict:
    return json.loads(RECORD.read_text("utf-8"))


__all__ = ["ARMS", "KINDS", "run"]
