"""Tuning, on seeds below 1000 only: python -m kronos_lab.experiments.mythos.tune STAGE

``telling`` tunes books and memory splits, ``village`` tunes how stories are kept, and
``worlds`` runs the tuned arms in worlds with less food on offer.
Every line printed is one setting with its mean over the tuning seeds.
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from statistics import mean

from .arms import (
    ARMS,
    Setup,
    canon_store,
    codec_for,
    rehearsed_mind,
    static_part,
    telling,
    village,
)
from .village import PLENTY, Rules

SIZES = (19, 32, 64, 96, 150, 200, 300, 450)
TELLING_SEEDS = range(3)
VILLAGE_SEEDS = range(8)


def telling_grid() -> dict[str, list[Setup]]:
    books = {
        "mythos": ("dream",), "lived_book": ("lived",), "alien_book": ("alien",),
        "random_code": ("random", "random_stable"),
    }
    grid = {
        arm: [Setup(book=b, size=n) for b in kinds for n in SIZES]
        + [Setup(book=b, size=n, rehearse=0.25) for b in kinds for n in (32, 96)]
        for arm, kinds in books.items()
    }
    kinds = [("noise", n) for n in SIZES[2:]] + [("canon", n) for n in (96, 200)]
    grid["extra_memory"] = [
        Setup(book="random", size=n, store_bits=10, store_training=kind) for kind, n in kinds
    ]
    grid["split_memory"] = [
        Setup(book="random", size=n, life_bits=life, store_bits=10 - life, store_training=kind)
        for life in (3, 4, 5, 6, 7, 8) for kind, n in kinds
    ]
    return grid


def village_grid(arm: str) -> list[Setup]:
    base = replace(ARMS[arm], source="stories") if arm in ("random_code", "lived_book") else ARMS[arm]
    if arm == "taboo":
        return [replace(base, dread=d) for d in (0, 1, 2)]
    if arm in ("random_code", "lived_book", "exact"):
        return [replace(base, refresh=nights) for nights in (0, 3, 1)]
    return [
        replace(base, refresh=nights, alike=alike)
        for nights in (0, 30, 10, 3, 1) for alike in (None, 0.95)
    ]


def changed(setup: Setup) -> str:
    default = Setup()
    return " ".join(f"{k}={v}" for k, v in vars(setup).items() if v != getattr(default, k)) or "default"


def report(arm: str, setup: Setup, results: list[dict[str, float]], keys, started: float) -> None:
    cells = " ".join(f"{k}={mean(r[k] for r in results):.3f}" for k in keys)
    print(f"{arm:<13} {changed(setup):<62} {cells} cpu={time.process_time() - started:.0f}s", flush=True)


def main(stage: str, only: list[str]) -> None:
    if stage == "telling":
        for arm, setups in telling_grid().items():
            for setup in setups if not only or arm in only else ():
                started = time.process_time()
                results = [telling(codec_for(static_part(setup), s, "full"), s, "full") for s in TELLING_SEEDS]
                report(arm, setup, results, ("exceptions_h12_k6", "accuracy_h12_k6", "exceptions_h12_k1"), started)
                for cache in (codec_for, rehearsed_mind, canon_store):
                    cache.cache_clear()
    elif stage == "village":
        for arm in only or ("mythos", "literal", "taboo", "random_code", "lived_book", "exact"):
            for setup in village_grid(arm):
                started = time.process_time()
                results = [village(setup, s, "full", PLENTY) for s in VILLAGE_SEEDS]
                report(arm, setup, results, ("log_life", "life", "poisoned"), started)
    elif stage == "worlds":
        for offers in (1, 2):
            print(f"offers per day: {offers}")
            for arm in only or ("mythos", "literal", "taboo", "plain", "exact"):
                started = time.process_time()
                rules = Rules(offers=offers)
                results = [village(ARMS[arm], s, "full", rules) for s in VILLAGE_SEEDS]
                report(arm, ARMS[arm], results, ("log_life", "life", "poisoned", "starved"), started)
    else:
        raise SystemExit(f"unknown stage {stage!r}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
