"""python -m kronos_lab.experiments.mortmain.tune [KIND/ARM ...]

Every arm gets the same budget: 16 settings on 3 seeds, then the best 3 on 4 more.
The first setting is the default. Welfare decides. All seeds are below 1000."""

from __future__ import annotations

import json
import sys

import numpy as np

from kronos_lab.experiments.mortmain.arms import GENERATIONS, TUNING, life_metrics

DRAWS, FIRST, FINALISTS, SECOND = 16, range(3), 3, range(3, 7)
MORTMAIN = {
    "rate": (0.15, 0.35, 0.7),
    "hear": (24, 48, 96, 192, 384),
    "readings": (32, 64, 256),
    "stake": (0.1, 0.25, 0.5),
    "memory": (1, 2, 4),
    "evict": (4, 16, 64),
    "by_wealth": (False, True),
    "strength": (0.01, 0.03, 0.1, 0.3, 2.3),
}
BROADCAST = {k: v for k, v in MORTMAIN.items() if k != "hear"}
SPACES = {
    "mortmain": MORTMAIN,
    "frozen_wealth": {
        **{k: v for k, v in MORTMAIN.items() if k not in ("rate", "by_wealth")},
        "stake": (0.25, 0.5, 1.0, 2.0),
        "lifespan": (8, 16, 32, 64, 128),
    },
    "no_eviction": {k: v for k, v in MORTMAIN.items() if k != "evict"},
    "no_schism": MORTMAIN,
    "broadcast": BROADCAST,
    "broadcast_deaf": {**BROADCAST, "deaf": (0.01, 0.02, 0.05, 0.1, 0.2)},
    "council": {**MORTMAIN, "council": (0.1, 0.25, 0.5, 0.8)},
    "tolerant": {**MORTMAIN, "tolerance": (0.05, 0.15, 0.3, 0.5, 0.7)},
    "evolution": {
        "taboos": (6, 12, 24, 48),
        "mutation": (0.003, 0.01, 0.03, 0.1),
        "strength": (0.03, 0.1, 0.3, 2.3),
    },
    "taboo": {
        "order": (2, 3),
        "memory": (5, 10, 20, 40),
        "doubt": (0.3, 1.0, 3.0),
        "deaf": (0.0, 0.02, 0.05, 0.1, 0.2),
        "least": (0.0, 0.2, 0.4),
        "strength": (0.03, 0.1, 0.3, 2.3),
    },
    "central": {
        "explore": ("bootstrap", "deaf", "gossip"),
        "fits": (2, 4, 8),
        "deaf": (0.02, 0.05, 0.1, 0.2),
        "hear": (48, 96, 192),
        "memory": (4, 8, 16, 32),
        "rate": (0.05, 0.15, 0.4),
        "cost": (0.3, 1.0, 2.0, 4.0),
        "prior": (0.001, 0.003, 0.01),
        "strength": (None, None, 0.1, 2.3),
    },
    "detective": {
        "fade": (0.8, 0.9, 0.95),
        "fade_safe": (0.1, 0.3, 0.5, 0.8),
        "cost": (0.1, 0.3, 0.5, 0.8),
        "temper": (0.3, 0.6, 1.0, 2.0),
        "strength": (1.0, 2.3, 4.0),
        "recent": (1, 2, 4, 8),
        "deaf": (0.0, 0.02, 0.05),
    },
    "networks": {
        "fits": (2, 4),
        "hidden": (32, 64),
        "memory": (4, 8, 16),
        "rounds": (20, 40),
        "rate": (1e-3, 3e-3, 1e-2),
        "decay": (1e-2, 0.1, 0.3),
        "head": ("sigmoid", "hazard"),
    },
}
EXTENSIONS = ("council", "tolerant")  # tuned in the world they were added for
JOBS = [f"sparse/{arm}" for arm in SPACES if arm not in EXTENSIONS] + [
    f"mixed/{arm}" for arm in ("mortmain", *EXTENSIONS, "detective", "networks")
]


def welfare(arm: str, kind: str, config: dict, seeds: range) -> list[float]:
    return [
        life_metrics(arm, kind, seed, GENERATIONS["full"], config)["welfare"]
        for seed in seeds
    ]


def tune(job: str) -> dict:
    kind, arm = job.split("/")
    rng = np.random.default_rng(0)
    trials: list[tuple[dict, list[float]]] = []
    seen = []
    while len(trials) < DRAWS:
        config = {k: v[rng.integers(len(v))] for k, v in SPACES[arm].items()}
        config = config if trials or arm in EXTENSIONS else {}
        if config not in seen:
            seen.append(config)
            trials.append((config, welfare(arm, kind, config, FIRST)))
    trials.sort(key=lambda trial: -np.mean(trial[1]))
    for config, scores in trials[:FINALISTS]:
        scores += welfare(arm, kind, config, SECOND)
    trials[:FINALISTS] = sorted(trials[:FINALISTS], key=lambda trial: -np.mean(trial[1]))
    return {
        "best": trials[0][0],
        "trials": [
            {"settings": c, "welfare": round(float(np.mean(s)), 4), "seeds": len(s)}
            for c, s in trials
        ],
    }


def main(jobs: list[str]) -> None:
    for job in jobs:
        found = json.loads(TUNING.read_text("utf-8")) if TUNING.exists() else {}
        found[job] = tune(job)
        TUNING.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
        top = found[job]["trials"]
        print(job, top[0], "first 3:", [t["welfare"] for t in top[:3]], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or JOBS)
