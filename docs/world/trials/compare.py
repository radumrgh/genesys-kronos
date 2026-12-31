"""Scores and paired leads over the watcher as it is: python compare.py RUNS.jsonl"""

import json
import sys
from pathlib import Path

from kronos_world.run import interval, score

food = {}
for line in Path(sys.argv[1]).read_text().splitlines():
    row = json.loads(line)
    food.setdefault(row["arm"], {})[row["seed"]] = row["food"]
ends = {seed: (food["random"][seed], food["oracle"][seed]) for seed in food["random"]}
scores = {
    arm: {seed: score(value, ends[seed]) for seed, value in runs.items()}
    for arm, runs in food.items()
}
for arm, runs in scores.items():
    lead = interval(runs[seed] - scores["x1"][seed] for seed in sorted(runs))
    print(f"{arm:7} {interval(runs.values())}  over x1 {lead}  n={lead.count}")
