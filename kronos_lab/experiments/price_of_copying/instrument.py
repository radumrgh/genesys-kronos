"""Is the measuring device sound? Checks on tuning valleys, no claim rests on them.

    python -m kronos_lab.experiments.price_of_copying.instrument VALLEYS   # writes instrument.json

1. Noise: at the true principles, how far do real pots fall from what the fitter expects,
   by number of repeats? 1 is right.
2. Floor: the prototype's fitter let repeats teach only up to a cap. The same pots are
   fitted with several caps, in log food. The prototype's cap, 0.05 of the square root of
   food, is 0.1 of log food for the best pots and 0.3 for poor ones.
3. Search: a second search from other random starts on the same pots.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from kronos_lab.experiments.price_of_copying import craft, pieces, pots as sets, score
from kronos_lab.experiments.price_of_copying.fitter import Fitter, add_up
from kronos_lab.experiments.price_of_copying.rule import MAIN_POTS

RECORD = Path(__file__).parent / "instrument.json"
FLOORS = (0.0, 0.03, 0.1, 0.3)
COUNTS = ((1, 2), (2, 5), (5, 20), (20, 100), (100, 400), (400, 10**6))


def check(seed: int) -> dict:
    number = craft.valley(seed)
    rng, physics = np.random.default_rng([number, 81]), craft.physics_at(number, 0, False)
    runs = {arm: craft.live(number, pieces.LENGTH, pieces.SHARES[arm])
            for arm in ("copiers_0", "copiers_100")}
    looks = {pit: look for run in runs.values() for pit, look in run.looks.items()}
    test = score.exam(number, pieces.UNSEEN_PITS)
    out: dict = {"noise": {}, "knowledge": {}, "again": {}}
    everything = [Fitter(add_up(run.pots, looks)) for run in runs.values()]
    for low, high in COUNTS:
        squares = []
        for fitter in everything:
            centre, variance = fitter.expected(pieces.true_point(physics, fitter))
            here = (fitter.e.count >= low) & (fitter.e.count < high)
            squares += list(((fitter.e.mean - centre) ** 2 * fitter.e.count / variance)[here])
        out["noise"][f"{low}+"] = squares
    quota = sets.quotas([run.pots for run in runs.values()], MAIN_POTS)
    main = {arm: sets.matched(run.pots, quota, rng) for arm, run in runs.items()}
    main["random"] = sets.at_random(number, main["copiers_100"], rng)
    for arm, some in main.items():
        for floor in FLOORS:
            fitter = Fitter(add_up(some, looks), floor)
            fit = fitter.fit(number)
            share = score.opening(fit.numbers, fit.cloud, test)["free"]
            out["knowledge"].setdefault(arm, {})[str(floor)] = share
            if not floor:
                other = fitter.fit(number + 1)
                out["again"][arm] = {
                    "misfit": abs(fit.misfit - other.misfit),
                    "knowledge": abs(share - score.opening(other.numbers, other.cloud, test)["free"]),
                }
    return out


def main(valleys: int) -> None:
    found = [check(seed) for seed in range(valleys)]
    noise = {k: [z for one in found for z in one["noise"][k]] for k in found[0]["noise"]}
    record = {"valleys": valleys,
              "noise": {k: {"pots": len(v), "mean_square": round(float(np.mean(v)), 3)}
                        for k, v in noise.items() if v},
              "knowledge": {arm: {f: [round(one["knowledge"][arm][f], 4) for one in found]
                                  for f in map(str, FLOORS)} for arm in found[0]["knowledge"]},
              "again": {arm: {k: [round(one["again"][arm][k], 4) for one in found]
                              for k in ("misfit", "knowledge")} for arm in found[0]["again"]}}
    RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]))
