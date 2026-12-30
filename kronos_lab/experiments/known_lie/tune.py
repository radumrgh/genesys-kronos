"""python -m kronos_lab.experiments.known_lie.tune ARM RATE [HIDDEN STEPS]

One trained arm on tuning seeds 0 to 7. Every arm gets the same learning rates.
Results are added to tuning.json next to this file.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from kronos_lab.experiments.known_lie import PLANS, learn, measure
from kronos_lab.experiments.known_lie.controls import CULTURES
from kronos_lab.experiments.known_lie.world import draw, live

SEEDS = range(8)
TUNE_STREAM = 6
LOG = Path(__file__).with_name("tuning.json")


def main(arm: str, rate: str, *size: str) -> None:
    torch.set_num_threads(1)
    started = time.process_time()
    plan = replace(PLANS["full"], rate=float(rate))
    if size:
        plan = replace(plan, hidden=int(size[0]), steps=int(size[1]))
    net = learn(arm, SEEDS, plan)
    season = draw("twin", SEEDS, 256, plan.ticks, TUNE_STREAM)
    with torch.no_grad():
        r = net.synchrony()
        rows = measure(live(season, net, CULTURES[arm](r)), season)
    row: dict[str, object] = {
        name: round(sum(m[name] for m in rows) / len(rows), 4) for name in rows[0]
    }
    row["r"] = round(float(r.mean()), 3) if arm != "none" else None
    row["growth_per_seed"] = [round(m["growth"], 4) for m in rows]
    row["cpu_seconds"] = round(time.process_time() - started)
    log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else {}
    log[" ".join((arm, rate, *size))] = row
    LOG.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
    print(arm, rate, *size, row, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
