# ruff: noqa: F403, F405
"""Extra arms for the attack on MIND.md, in the compiled engine with fast_wide.patch. python engine.py SEEDS ARMS OUT
legacy=2 reads every pot of the village, the living included, so those arms are not legal. watch.py has the legal ones."""

import json
import os
import sys

import fast
from fast import *

fitted = fast.principles


def principles(head, seed):
    """'common' is a head that knows only what treatments do on average over all valleys."""
    if head != "common":
        return fitted(head, seed)
    p = Physics(seed, CF)
    for name, value in zip(("B", "B2", "G", "H"), (B0, B1, G0, H0)):
        setattr(p, name, np.asarray(value, "f4").copy())
    p.G /= np.linalg.norm(p.G, axis=1, keepdims=True)
    return p


fast.principles = principles
STACK = dict(ORD, **SET)
ARMS_ = dict(
    watch={},
    trial_when=dict(trial=1.0, when=True),  # the perfect chooser of the ceiling study
    wide_when=dict(trial=2.0, when=True),  # the best of layer 2's own 40 candidates
    wide_when3=dict(trial=2.0, when=True, tr=3.0),
    wide_when8=dict(trial=2.0, when=True, tr=8.0),
    watch_tr0=dict(tr=0.0),
    watch_tr33=dict(tr=0.33),
    watch_tr2=dict(tr=2.0),
    legacy_cap=dict(legacy=2),
    cap_tr0=dict(legacy=2, tr=0.0),
    cap_tr33=dict(legacy=2, tr=0.33),
    cap_wide=dict(legacy=2, trial=2.0, when=True),
    cap_wide33=dict(legacy=2, trial=2.0, when=True, tr=0.33),
    common=dict(STACK, head="common"),
    common_look=dict(STACK, head="common", pit="look"),
    foreign_true=dict(STACK, head=1.0),  # the true principles of another valley
    O=STACK,
    E_pit=dict(STACK, pit="look"),
    O_judge=dict(STACK, judge=True),
)
for z in (15, 25, 33, 50, 70):
    ARMS_[f"w{z}"], ARMS_[f"c{z}"] = dict(tr=z / 100), dict(legacy=2, tr=z / 100)

if __name__ == "__main__":
    out = sys.argv[3]
    done = set()
    if os.path.exists(out):
        done = {(r["arm"], r["seed"], r["rep"]) for r in map(json.loads, open(out))}
    for seed in eval(sys.argv[1]):
        valley = Valley(seed)
        for arm in ["random", "oracle"] + sys.argv[2].split(","):
            settings_, kind = OTHER[arm] if arm in OTHER else (ARMS_[arm], 3)
            for rep in (0, 1):
                if (arm, seed, rep) not in done:
                    row = dict(arm=arm, seed=seed, rep=rep, **valley.go(settings_, rep, kind))
                    with open(out, "a") as f:
                        f.write(json.dumps(row, default=float) + "\n")
        print(seed, flush=True)
