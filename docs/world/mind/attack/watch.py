# ruff: noqa: F405, F821
"""Layer 2 of MIND.md against rivals it did not name, in the frozen prototype: the watcher, with and without the legal shelf of
the last 100 dead, with a third of the trials. python watch.py SEEDS ARMS OUT"""

import json
import os
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(here, "rank.py")).read().split("A=dict(random=")[0])  # the classes of the probe, not its loop
FEW = dict(W, eps=0.12 / 3, e0=0.5 / 3)
A = dict(
    random=(Random, {}),
    oracle=(Oracle, {}),
    watch=(Learner, W),
    watch_few=(Learner, FEW),
    watch_shelf=(WatchShelf, dict(W, last=100)),
    shelf_few=(WatchShelf, dict(FEW, last=100)),
    rank_shelf_when=(Rank, dict(W, last=100, H=20.0)),  # layer 2
    rank_few=(Rank, dict(FEW, last=100, H=20.0)),  # layer 2 at the lower rate
)
out = sys.argv[3]
done = {(r["arm"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
for seed in eval(sys.argv[1]):
    for arm in ["random", "oracle"] + sys.argv[2].split(","):
        if (arm, seed) in done:
            continue
        cls, settings_ = A[arm]
        kept = []

        def make(w, s, cls=cls, settings_=settings_, kept=kept):
            kept.append(cls(w, s, **settings_))
            return kept[0]

        start = time.process_time()
        r = run(make, seed, c=CF)
        row = dict(arm=arm, seed=seed, food=r["food"], pots=r["pots"], trials=getattr(kept[0], "cooked", 0))
        row.update(offered=getattr(kept[0], "tried", 0), cpu=round(time.process_time() - start, 1))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
    print(seed, flush=True)
