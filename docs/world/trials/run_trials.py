"""Runs of the rule in README.md: python run_trials.py FIRST LAST OUT FACTOR [FACTOR ...]. Finished runs are kept."""

import json
import sys
from pathlib import Path

from kronos_world.minds import Arm
from kronos_world.rivals import WATCHING, Learner
from kronos_world.run import run

first, last, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
factors = [float(word) for word in sys.argv[4:]]
rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
done = {(row["arm"], row["seed"]) for row in rows}


def keep(name, arm, seed):
    if (name, seed) not in done:
        row = {"arm": name, "seed": seed, "food": run(arm, seed)["food"]}
        with out.open("a") as file:
            file.write(json.dumps(row) + "\n")


for seed in range(first, last + 1):
    keep("random", "random", seed)
    keep("oracle", "oracle", seed)
    for factor in factors:
        trials = {"explore": 0.12 * factor, "explore_young": 0.5 * factor}
        keep(f"x{factor:g}", Arm(f"x{factor:g}", Learner, {**WATCHING, **trials}), seed)
