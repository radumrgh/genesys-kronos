"""Tuning, on seeds below 1000 only: python -m kronos_lab.experiments.mythos.tune STAGE

``telling`` tunes books and memory splits, ``village`` tunes how stories are kept.
Every line printed is one setting with its mean over the tuning seeds.
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from statistics import mean

from .arms import ARMS, Setup, codec_for, rehearsed_mind, run_setup, separate_store, static_part, telling

SIZES = (19, 32, 64, 96, 150, 200)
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
    grid["extra_memory"] = [
        Setup(book="random", size=n, store_bits=10, store_training=kind)
        for kind in ("noise", "canon") for n in (32, 64, 96, 150)
    ]
    grid["split_memory"] = [
        Setup(book="random", size=n, life_bits=life, store_bits=10 - life, store_training=kind)
        for life in (3, 5, 6, 7, 8) for kind in ("noise", "canon") for n in (32, 96)
    ]
    return grid


def village_grid(arm: str) -> list[Setup]:
    base = ARMS[arm]
    if arm == "taboo":
        return [replace(base, dread=d) for d in (0, 1, 2)]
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
                for cache in (codec_for, rehearsed_mind, separate_store):
                    cache.cache_clear()
    else:
        for arm in only or ("mythos", "literal", "taboo"):
            for setup in village_grid(arm):
                started = time.process_time()
                results = [run_setup(setup, s, "full", False, tell=False) for s in VILLAGE_SEEDS]
                report(arm, setup, results, ("log_life", "life", "poisoned"), started)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
