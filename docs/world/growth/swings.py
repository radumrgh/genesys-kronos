"""How much the number of people swings after tick 4,000, from finished runs.   python swings.py final.jsonl"""
import json
import sys

import numpy as np

from judge import show

runs = [json.loads(line) for line in open(sys.argv[1])]
for design in dict.fromkeys(r["design"] for r in runs):
    for arm in dict.fromkeys(r["arm"] for r in runs if r["design"] == design):
        courses = [np.array(r["course"])[40:] for r in runs if (r["design"], r["arm"]) == (design, arm)]
        if len(courses) < 3:
            continue
        swing = [c.std() / c.mean() for c in courses]
        low = [c.min() / c.mean() for c in courses]
        high = [c.max() / c.mean() for c in courses]
        print(f"{design} {arm:12s} swing/mean {show(swing, 2)}  lowest/mean {show(low, 2)} worst {min(low):.2f}  highest/mean {show(high, 2)}")
