"""python -m kronos_lab.experiments.known_lie.tune RATE ...

The same budget for every trained arm: the same learning rates, the same eight
tuning seeds. Results are added to tuning.json next to this file.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from kronos_lab.experiments.known_lie import measure, schooling
from kronos_lab.experiments.known_lie.controls import CULTURES
from kronos_lab.experiments.known_lie.mechanism import train
from kronos_lab.experiments.known_lie.world import draw, live

SEEDS = range(8)
TUNE_STREAM = 6
LOG = Path(__file__).with_name("tuning.json")


def main(rates: list[float]) -> None:
    torch.set_num_threads(1)
    log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else {}
    for rate in rates:
        for arm in CULTURES:
            if f"{arm} {rate:g}" in log:
                continue
            started = time.process_time()
            plan = replace(schooling(arm, "full"), rate=rate)
            net = train("twin", SEEDS, lambda n: CULTURES[arm](n.synchrony()), plan)
            season = draw("twin", SEEDS, 256, plan.ticks, TUNE_STREAM)
            with torch.no_grad():
                rows = measure(live(season, net, CULTURES[arm](net.synchrony())), season)
            row = {k: round(sum(m[k] for m in rows) / len(rows), 4) for k in rows[0]}
            row["r"] = round(float(net.synchrony().mean()), 3)
            row["cpu_seconds"] = round(time.process_time() - started)
            log[f"{arm} {rate:g}"] = row
            print(arm, rate, row, flush=True)
            LOG.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main([float(a) for a in sys.argv[1:]])
