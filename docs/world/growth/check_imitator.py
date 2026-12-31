"""Is the imitator's fall caused by weighing pits by root size? Tuning seeds only; run after the frozen measurement.

python check_imitator.py"""
import json

import numpy as np

import minds
from frozen import arms
from judge import show
from run import run

SAME_WORLD = "N=500,feeds=6,whole_roots=True"  # the frozen design, as it was called while tuning
known = {(r["arm"], r["seed"]): r["food"] for r in map(json.loads, open("tuning.jsonl")) if r["design"] == SAME_WORLD}
for name, cls in (("weighs pits by root size", minds.Imitator), ("blind to root size", arms.Imitator)):
    minds.MINDS["checked"] = (cls, minds.MINDS["imitator"][1])
    scores = []
    for seed in range(100, 108):
        low, high = known["random", seed], known["oracle", seed]
        scores.append((run("crowded", "checked", seed)["food"] - low) / (high - low))
    print(name, show(scores), np.round(scores, 2), flush=True)
