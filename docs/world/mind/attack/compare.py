"""python compare.py BASE RUNS... : scores and paired differences to BASE with 95% t intervals over valleys."""

import json
import sys

import numpy as np
from scipy.stats import t

runs: dict = {}
for name in sys.argv[2:]:
    for r in map(json.loads, open(name)):
        runs.setdefault((r["arm"], r["seed"]), []).append(r["food"])


def score(arm: str, seed: int) -> float:
    food, low, high = (np.mean(runs[a, seed]) for a in (arm, "random", "oracle"))
    return float((food - low) / (high - low))


base = sys.argv[1]
for arm in dict.fromkeys(a for a, _ in runs):
    seeds = [s for a, s in runs if a == arm and (base, s) in runs]
    if arm == base or len(seeds) < 2:
        continue
    d = np.array([score(arm, s) - score(base, s) for s in seeds])
    half = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    mean = np.mean([score(arm, s) for s in seeds])
    print(f"{arm:16s} {len(d)} valleys  {mean:.3f}  {d.mean():+.3f} [{d.mean() - half:+.3f}, {d.mean() + half:+.3f}]  {(d > 0).sum()}/{len(d)}")
